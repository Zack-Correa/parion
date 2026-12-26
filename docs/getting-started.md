# Getting started

This guide takes you from installation to a served request on the packaged evidence, then shows how to add
your own measurements. Monetary values are integer micro-US dollars (µUSD); tariffs are µUSD per million tokens.

## 1. Install and run the offline examples

Python 3.11–3.14, no required dependencies.

```sh
python -m pip install parion
git clone https://github.com/Zack-Correa/parion && cd parion
python examples/pretrained_replay.py        # reproduce the published replay from the packaged evidence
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

## 4. Start from the packaged evidence

The library ships the measurements behind the published results: 196 agent tasks in 14 projects, each run on
Claude Opus 5.5 (max, medium), Claude Sonnet 5.5 (medium), GPT-6.2 Sol (extra-high, medium) and GPT-5.6 Luna
(low). `GeneralistEngine.pretrained` matches your deployments to those configurations by exact model, effort and
generation parameters, recomputes every cost from the measured tokens with **your** tariffs, and calibrates
locally. No measurement, no inference, well under a second.

```python
from parion import GeneralistEngine, Preferences, pack_info

print(pack_info()["configurations"])       # what is covered
engine = GeneralistEngine.pretrained(deployments, reference="opus/max", max_output_tokens=64_000,
                                     preferences=Preferences(mode="savings"))
print(engine.calibration.policy)           # "reference", "global" or a per-task neighborhood
for name, score in engine.calibration.scores.items():
    print(name, score.acceptance, score.net_upper, score.cost_per_workflow, score.passed)
```

Deployments that match no measured configuration get no packaged evidence and are excluded with
`insufficient_contextual_evidence`. The reference must match one. Repricing needs input, output and cache-read
tariffs on every matched profile.

By default only the reference and one rule for every task compete, so no decision model is needed. The packaged
vectors come from the Jev System One model, pinned at `jev-1.14.0`. If you can call it, let per-task policies
compete as well:

```python
from parion import DecisionFeaturizer, SystemOneClient

featurizer = DecisionFeaturizer(
    SystemOneClient(url="https://api.typesafe.ai/v1/systemone", model="jev-1.14.0", http=http_client,
                    headers=jev_auth_headers),
    provider="jev-1.14.0",                 # space "parion-software-task-v1@jev-1.14.0"
)
engine = GeneralistEngine.pretrained(deployments, reference="opus/max", max_output_tokens=64_000,
                                     decision_space=featurizer.space, decision_cost_microusd=35,
                                     decision_seconds=0.2)
```

### Several kinds of work

Single-turn tasks, tool-using workflows and open-ended work have their own packs. `PackRouter.pretrained` takes
the same arguments as `GeneralistEngine.pretrained` and returns a router with the same `decide` and `serve`:

```python
from parion import PackRouter, compatible_packs

print(compatible_packs(deployments, "claude-opus-5-5", experimental=True))
router = PackRouter.pretrained(deployments, reference="claude-opus-5-5", max_output_tokens=64_000)
choice = router.decide(invocation, session, budget=budget)                 # packs chosen by the call's shape
choice = router.decide(invocation, session, budget=budget, pack="single-turn-verifiable-v1")   # or named
```

Before relying on a router, look at what it will do: `router.preflight()` returns, for each kind of call, the
configuration served and the reason, and for each engine its coverage, why every other configuration is blocked
and whether it keeps the reference by construction. `GeneralistEngine.preflight()` does the same for one engine.

To choose only the reasoning effort of a model you already picked, register just that model's efforts
(`examples/effort_only.py`). [Evidence packs](evidence-packs.md) explains deciding and guard packs, `pool=True`
and what each pack covers; [portable evidence](portable-evidence.md) covers deployments reached through another
API.

## 5. Serve with a budget

```python
from parion import Session, SessionBudgetLedger

ledger = SessionBudgetLedger("parion-budget.sqlite")
ledger.create_session("team-a/2026-12", limit_microusd=50_000_000)

features = await featurizer.features(task_text) if engine.needs_features else None
choice, receipt, session = await engine.serve(
    task_text, session=Session("team-a/2026-12"), ledger=ledger, attempt_id="job-1842/attempt-1",
    features=features,
)
print(choice.profile.id, choice.reason, choice.excluded)
```

An engine without any contextual evidence relies on small packaged priors and host declarations and usually
keeps the reference with a reason such as `abstained_insufficient_evidence`. That is the safe cold start.

### Bring your own measurements

For configurations or workloads the pack does not cover, run a sample of your own tasks on each configuration
once, end to end, and record the outcome. Record tokens when you can, so the evidence can be repriced later.

```python
from parion import ContextualEvidence, Invocation, Observation, PairedCase

cases = [
    PairedCase("job-1842", cluster="scheduler-service", text=task_text, outcomes={
        "opus/max":    Observation(accepted=True, cost_microusd=480_000, seconds=151.0, calls=14),
        "opus/medium": Observation(accepted=True, cost_microusd=24_000,  seconds=11.0,  calls=9),
    }),
    # ... at least four clusters (projects); more clusters give tighter bounds
]
identities = {"opus/max": premium.execution, "opus/medium": medium.execution}   # what you measured
evidence = await ContextualEvidence.encode(cases, featurizer, reference="opus/max", identities=identities)
engine = GeneralistEngine(deployments, reference="opus/max", max_output_tokens=64_000,
                          preferences=Preferences(mode="savings"), contextual=evidence)
calibration = engine.calibrate(decision_cost_microusd=35, decision_seconds=0.2)
```

The engine refuses evidence whose measured identity differs from the registered deployment, so a model or
effort change cannot silently reuse old results. [Contextual evidence](contextual-evidence.md) explains
questionnaires, neighborhoods, the calibration rule and what to send to a decision model.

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
python -m pip install "parion[openai]" anthropic
python examples/generalist_live.py --help
```
