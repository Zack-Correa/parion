# Getting started

This guide takes you from installation to a served request, then adds measured evidence so Parion can decide
per task. Monetary values are integer micro-US dollars (µUSD); tariffs are µUSD per million tokens.

## 1. Install and run the offline examples

Python 3.11–3.14, no required dependencies.

```sh
python -m pip install "parion @ git+https://github.com/Zack-Correa/parion@v0.3.0rc1"
git clone https://github.com/Zack-Correa/parion && cd parion
python examples/contextual_calibration.py   # calibration and per-task decisions on synthetic evidence
python examples/generalist_acceptance.py    # a full agent session against recording clients
```

## 2. Describe your configurations

A configuration is one model revision at one native reasoning setting. Give each effort variant its own ID.
The **reference** is the configuration you would otherwise always use.

```python
from parion import InferenceConfig, ModelProfile

premium = ModelProfile(
    "opus/max", revision="claude-opus-5-5", capabilities={"tools"},
    max_input_tokens=200_000, max_output_tokens=64_000,
    input_price=5_000_000, output_price=25_000_000, cache_read_price=500_000,
    execution=InferenceConfig("messages", "claude-opus-5-5", "output_config.effort", "max"),
)
medium = ModelProfile(
    "opus/medium", revision="claude-opus-5-5", capabilities={"tools"},
    max_input_tokens=200_000, max_output_tokens=64_000,
    input_price=5_000_000, output_price=25_000_000, cache_read_price=500_000,
    execution=InferenceConfig("messages", "claude-opus-5-5", "output_config.effort", "medium"),
)
```

Use your real tariffs and the provider's hard limits. `max_input_price` covers input that can be billed above
the ordinary rate, such as cache writes.

## 3. Bind a transport

`NativeAdapter` prepares Responses or Messages requests for an async client you already configured. Disable
automatic retries in that client: every retry is a new billable attempt that Parion must reserve.

```python
from anthropic import AsyncAnthropic
from parion import Deployment, NativeAdapter, ServingReceipt

client = AsyncAnthropic(max_retries=0)
adapter = NativeAdapter(
    "messages", client.messages.create,
    receipt=lambda response, profile: ServingReceipt(response, cost_microusd=None),  # None: reconcile later
    input_bound=lambda profile, body: profile.max_input_tokens,  # or a tokenizer upper bound
    efforts={"output_config.effort": ("max", "medium")},
)
deployments = [Deployment(premium, adapter), Deployment(medium, adapter)]
```

For any other wire format, write an adapter with `prepare(profile, invocation, output_limit) -> Prepared` and
async `execute(prepared, profile, attempt_id) -> ServingReceipt`.

## 4. Serve with a budget

```python
from parion import GeneralistEngine, Preferences, Session, SessionBudgetLedger

engine = GeneralistEngine(deployments, reference="opus/max", max_output_tokens=64_000,
                          preferences=Preferences(mode="savings"))
ledger = SessionBudgetLedger("parion-budget.sqlite")
ledger.create_session("team-a/2026-12", limit_microusd=50_000_000)

choice, receipt, session = await engine.serve(
    "Fix the race in the job scheduler.", session=Session("team-a/2026-12"),
    ledger=ledger, attempt_id="job-1842/attempt-1",
)
print(choice.profile.id, choice.reason, choice.excluded)
```

Without measured evidence the engine relies on small packaged priors and host declarations, and usually keeps
the reference with a reason such as `abstained_insufficient_evidence`. That is the safe cold start. Section 5
is what unlocks savings.

## 5. Add measured evidence and calibrate

Run a sample of your own tasks on each configuration once, end to end, and record the outcome.

```python
from parion import ContextualEvidence, Invocation, Observation, PairedCase

cases = [
    PairedCase("job-1842", cluster="scheduler-service", text=task_text, outcomes={
        "opus/max":    Observation(accepted=True, cost_microusd=480_000, seconds=151.0, calls=14),
        "opus/medium": Observation(accepted=True, cost_microusd=24_000,  seconds=11.0,  calls=9),
    }),
    # ... at least four clusters (projects); more clusters give tighter bounds
]
```

Describe each task with a decision model, build the evidence and let the engine calibrate itself:

```python
from parion import DecisionFeaturizer, SystemOneClient

featurizer = DecisionFeaturizer(
    SystemOneClient(url=DECISION_URL, model=DECISION_MODEL, http=http_client, headers=auth_headers),
    provider="my-decision-model",
)
evidence = await ContextualEvidence.encode(cases, featurizer, reference="opus/max")
engine = GeneralistEngine(deployments, reference="opus/max", max_output_tokens=64_000,
                          preferences=Preferences(mode="savings"), contextual=evidence)
calibration = engine.calibrate(lambda case: case.text, decision_cost_microusd=200, decision_seconds=0.5)
print(calibration.policy, {name: s.passed for name, s in calibration.scores.items()})
```

Then serve each task, calling the decision model only when the calibrated policy needs it:

```python
features = await featurizer.features(task_text) if engine.needs_features else None
choice, receipt, session = await engine.serve(task_text, session=session, ledger=ledger,
                                              attempt_id=attempt_id, features=features)
```

[Contextual evidence](contextual-evidence.md) explains questionnaires, neighborhoods, the calibration rule and
what to send to a decision model.

## 6. Keep a workflow on one configuration

Evidence describes whole workflows, so decide once per task and keep that choice on later turns. Pass the same
`features`, carry the returned `Session`, and authorize only the chosen configuration and the reference:

```python
choice, receipt, session = await engine.serve(first_prompt, session=session, ledger=ledger,
                                              attempt_id="job-1842/t1", features=features)
for i, prompt in enumerate(follow_ups, start=2):
    _, receipt, session = await engine.serve(
        Invocation(prompt, history=history), session=session, ledger=ledger, attempt_id=f"job-1842/t{i}",
        features=features, allowed={choice.profile.id, "opus/max"},
    )
```

`Invocation.history` carries a text transcript; `Invocation.native` carries complete provider-native bodies
for rich input. Declare required capabilities such as `tools` so incompatible configurations are excluded.

## 7. Choose the trade-off

| Mode | Value of a second | Expected premium allowed | Use when |
| --- | ---: | ---: | --- |
| `savings` | 0 | 0 | Cost matters most |
| `balanced` (default) | 200 µUSD | 0 | Cost and latency both matter |
| `speed` | 1,000 µUSD | set `premium_microusd` | You will pay more per call to finish faster |

All modes apply the same quality contract: `max_net_loss` (default 0.06) and `max_individual_loss` (default
0.16) against the reference. [Decision engine](decision-engine.md) · [Serving and budget](serving-and-budget.md)

## 8. Try two live providers

`examples/generalist_live.py` serves one request through an OpenAI Responses deployment and an Anthropic
Messages deployment configured in a JSON file. It uses your normal provider credentials and can incur a charge.

```sh
python -m pip install "parion[openai] @ git+https://github.com/Zack-Correa/parion@v0.3.0rc1" anthropic
python examples/generalist_live.py --help
```
