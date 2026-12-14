![Parion — Intelligence, without excess. The right model. The right effort.](docs/assets/hero.svg)

# Parion

**Evidence-driven model and reasoning-effort optimization for AI applications.**

Parion compares inference configurations against the premium setting your application normally uses. You supply available profiles, prices and a budget. The SDK selects locally. Your executor runs the selected configuration.

Python 3.11 to 3.14 target · Zero mandatory runtime dependencies · Apache 2.0

[Pretrained quickstart](docs/CONSUMER_QUICKSTART.md) · [Offline calibration example](#five-minute-offline-quickstart) · [Release review and benchmark](docs/release-review.md) · [Integration](#integrate-a-serving-request)

## What works before calibration?

| Path | What Parion can execute |
| --- | --- |
| Pretrained maintenance engine, explicit opt-in | For compatible single-turn implementation repairs and regression fixtures, select High, Medium or Low on the requested OpenAI model `gpt-5.6-luna` with a 1,600-token output limit. The bundled evidence covers Python, JavaScript, SQLite and XPath. `UtilityPreferences` supplies the risk and cost–latency contract. `serve_maintenance_response` sends the chosen effort to the host's Responses client. |
| General SDK, conservative default | Start with the eligible reference. Use your own paired evidence, rubric and independent validation to qualify another model or reasoning configuration. The SDK also supports budgeted execution, session affinity and reporting. |
| Other optional paths | A separate historical best-effort prior covers a scoped Python patch workflow. Workload-specific KNN, hybrid estimation and adaptive recovery have their own experimental adoption rules. |

The maintenance engine can choose a faster, slightly more expensive effort when its estimated benefit fits the host's preferences and premium limit. Hard request and session budgets still apply. With an unsupported workload or insufficient evidence, the optimizer can preserve the eligible reference. The packaged policy identifies the requested model by name. Transfer to a particular backend revision is uncertain. [Decision rule and evidence](docs/release-review.md) · [Best-effort prior](docs/bundled-evidence.md)

## Synthetic calibration example

![Synthetic example: 60% lower simulated serving cost with medium effort, 12/12 accepted for both medium and high; low accepts only 8/12.](docs/assets/synthetic-results.svg)

In the reproducible offline invoice fixture, medium effort costs 4 simulated micro-USD per accepted invoice versus 10 for high. Both accept all 12 invoices. Low is cheaper, but misses four and exceeds the three-percentage-point quality allowance.

The fixture supplies deterministic synthetic responses and simulated charges. It excludes calibration costs and does not measure or predict live-model savings. [Fixture and arithmetic](PUBLICATION.md).

For scoped maintenance, Parion can prepare a local calibration pair from bundled
High, Medium and Low observations. The comparison uses the application's premium
High reference, host tariffs and quality policy. [Maintenance calibration](docs/maintenance-evidence.md)

For an offline cost and quality comparison, call `optimizer.report(include_history=True)`.
A matching historical study shows observed paired losses and gains, measured latency,
and estimated cost per acceptance at your catalog prices. [Reading historical comparisons](docs/bundled-evidence.md)

## Compare models and reasoning settings

![Conceptual quality–cost comparison: a lower-cost candidate and an expensive reference both above the application quality threshold.](docs/assets/inference-frontier.svg)

Depending on the workload, you might be able to use a smaller model or reduce the reasoning effort of your current model. Sometimes the original configuration is still the best choice. Parion tests these alternatives because price, model size and native thinking effort alone cannot establish quality.

[Explore the model × reasoning-effort configuration space](docs/assets/configuration-space.svg). Settings are provider-native; shared labels do not imply equivalent capabilities.

## How local calibration works

![Five-stage pipeline: define workload, calibrate, choose a fixed configuration or retain the reference, validate the frozen plan, serve and observe.](docs/assets/optimization-flow.svg)

The host starts calibration with `optimizer.calibrate()` or imports compatible evidence. Parion then recommends a fixed configuration by default. In conservative mode, it continues to use the eligible reference until the frozen downgrade qualifies on an independent holdout. Serving a request does not start calibration. Workflow overrides, KNN and adaptive recovery require explicit experimental opt-in. If the evidence is insufficient, Parion can keep an eligible reference. If no configuration meets the hard request constraints, selection raises `PolicyUnsatisfied`.

## Five-minute offline quickstart

Install the standard Python package and initialize `InferenceOptimizer` with your reference, candidates, rubric and workload scope.

```sh
pip install parion
```

Parion includes offline measurements from 29 studies. A compatible Python patch workload can opt into a lower reasoning effort before local calibration. The default conservative policy requires local qualification. [Bundled evidence and best-effort selection](docs/bundled-evidence.md)

From a source checkout, run the synthetic example with `python examples/optimizer_quickstart.py`.

The example quotes a ceiling of 360 micro-USD and simulates 36 evaluations across 12 cases. It saves the plan and loads it into a fresh optimizer, then grades one serving request and projects costs for 100 submissions. It explicitly enables exploratory activation because this is a small fixture. You don't need credentials, a model endpoint or an embedding service.

For examples of cross-model selection and conservative activation, run:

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

async def serve_invoice(optimizer, ledger, attempt_id, text, input_tokens, execute):
    request = Request(text, output_contract="json", input_tokens=input_tokens,
                      max_output_tokens=64)
    return await serve_budgeted(
        optimizer, request, workflow="invoice", ledger=ledger,
        session_id="invoice-service", attempt_id=attempt_id,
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

The projection assumes one calibration and no change in acceptance rates, workload mix or unit charges. It excludes infrastructure and future validation. The serving report separates actual receipts from estimates of what the reference would have cost. [Economics and evidence](PUBLICATION.md).

## Quality and operational limits

A small sample can justify an exploratory recommendation without establishing how much quality you might lose. Before enabling a conservative downgrade, keep related tasks in the same cluster, freeze the plan and evaluate it on independent holdout clusters. Observed rates from exploratory calibration are not independent validation. The host owns credentials, history, tools, side effects, hard deadlines and billing reconciliation. [Qualification and validation](docs/qualification.md) · [Experimental selection](docs/experimental.md)

[Compatibility and migration](COMPATIBILITY.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache 2.0 license](LICENSE)
