![Parion — Intelligence, without excess. The right model. The right effort.](docs/assets/hero.svg)

# Parion

**Evidence-driven model and reasoning-effort optimization for AI applications.**

Stop guessing which model and thinking budget to use. Parion is a local-first Python SDK that compares supported inference configurations against your application's existing reference, validator and budget — then recommends the simplest economical plan that meets the applicable quality requirements.

**Python 3.11–3.14 target · Zero mandatory runtime dependencies · Apache 2.0**

[Quickstart](#five-minute-offline-quickstart) · [Integration](#integrate-a-serving-request) · [Capabilities](#capabilities) · [Evidence and economics](PUBLICATION.md)

## See the optimization in action

![Synthetic example: 60% lower simulated serving cost with medium effort, 12/12 accepted for both medium and high; low accepts only 8/12.](docs/assets/synthetic-results.svg)

In the reproducible offline invoice fixture, medium effort costs 4 simulated micro-USD per accepted invoice versus 10 for high. Both accept all 12 invoices. Low is cheaper, but misses four and exceeds the three-percentage-point quality allowance.

**These are deterministic synthetic responses and charges, not a live-model benchmark or a promise of production savings.** The comparison excludes calibration. [Fixture and arithmetic](PUBLICATION.md).

## Optimize the configuration, not just the model

![Conceptual quality–cost comparison: a lower-cost candidate and an expensive reference both above the application quality threshold.](docs/assets/inference-frontier.svg)

A smaller model might suffice. The same model with less reasoning might suffice. Or your original configuration may remain the best choice. Parion evaluates the alternatives rather than assuming that cost, model size or native thinking effort determines quality.

[Explore the model × reasoning-effort configuration space](docs/assets/configuration-space.svg). Settings are provider-native; shared labels do not imply equivalent capabilities.

## How it works

![Five-stage pipeline: define workload, calibrate, choose a fixed configuration or retain the reference, validate the frozen plan, serve and observe.](docs/assets/optimization-flow.svg)

The supported default is a calibrated fixed configuration, not a requirement to route every prompt. Workflow overrides, KNN and adaptive recovery are experimental and require explicit opt-in. With insufficient evidence, Parion can retain an eligible reference; if no configuration satisfies hard request constraints, selection raises `PolicyUnsatisfied`.

## Five-minute offline quickstart

From the source tree, with Python 3.11 or later, install into your environment and run the synthetic invoice calibration.

```sh
python -m pip install .
python examples/optimizer_quickstart.py
```

The example quotes a 360 micro-USD ceiling, simulates 36 evaluations, saves the resulting plan, loads it in a fresh optimizer, grades one serving request and projects costs for 100 submissions. It explicitly enables **exploratory** activation so you can exercise the lifecycle on 12 cases. No credentials, model endpoint or embedding service are needed.

Two other offline examples illustrate different decisions.

```sh
python examples/cross_model.py
python examples/conservative.py
```

The cross-model example compares a compact deployment at its native default with a larger deployment at high effort, using imported synthetic pairs in report-only mode. The conservative example validates a frozen plan on fresh synthetic clusters before serving. [Cross-model selection](examples/cross_model.py) · [Conservative activation](examples/conservative.py)

## Integrate a serving request

Give the optimizer a versioned catalog, rubric and workload scope. At startup, call `ledger.create_session("invoice-service", 50_000)` to authorize a 50,000 micro-USD shared purse. Use the serving helper to reserve before dispatch. A plain `select` call supplies a recommendation and reserves zero funds.

```python
from parion import Request
from parion.serving import serve_budgeted

async def serve_invoice(optimizer, ledger, request_id, text, input_tokens, execute):
    request = Request(text, output_contract="json", input_tokens=input_tokens,
                      max_output_tokens=64)
    return await serve_budgeted(
        optimizer, request, workflow="invoice", ledger=ledger,
        session_id="invoice-service", attempt_id=request_id,
        max_cost_microusd=200, execute=execute,
    )
```

The host supplies an executor that enforces the quote, maps the selected profile to native provider fields and returns a receipt. Validate the delivered value with the application rubric and record the actual configuration, total charge and elapsed time. Run an offline host integration with `python examples/optimizer_host.py`. [Host example](examples/optimizer_host.py) · [Budget and reconciliation](docs/serving.md)

## Capabilities

| Capability | Scope |
| --- | --- |
| Fixed model and native reasoning configuration | Supported default strategy |
| Bounded calibration and compatible paired evidence import | Supported |
| Report-only, exploratory and independently validated adoption | Explicit policy modes |
| Plan persistence, revision checks and economic reports | Local SDK |
| Shared serving budget and receipt settlement | Through the ledger-backed serving helper |
| Workflow overrides, KNN, hybrid estimation and adaptive recovery policies | Experimental, explicit opt-in |

## When does calibration pay back?

![Synthetic cumulative cost comparison: break-even at 32 accepted invoices; at 100, high costs 1,000 and medium including setup costs 592 simulated micro-USD.](docs/assets/break-even.svg)

The fixture calibrates all three settings for 192 simulated micro-USD. At equal accepted output, high costs `10 × N`; medium costs `192 + 4 × N`. Break-even occurs at 32 accepted invoices; at 100, the simulated net reduction is 40.8%.

These projections assume constant acceptance rates, workload mix and unit charges, one calibration, and exclude infrastructure and future validation. Serving reports distinguish receipts from estimated counterfactual reference costs. [Economics and evidence](PUBLICATION.md).

## Quality and operational limits

Small samples can support a recommendation while leaving substantial uncertainty about quality loss. Keep related tasks together, freeze the plan and evaluate on independent holdout clusters before enabling a conservative downgrade. An exploratory decision based on observed rates has a different meaning from an independently validated plan. The host owns credentials, history, tools, side effects, hard deadlines and billing reconciliation. [Qualification and validation](docs/qualification.md) · [Experimental selection](docs/experimental.md)

[Compatibility and migration](COMPATIBILITY.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache 2.0 license](LICENSE)
