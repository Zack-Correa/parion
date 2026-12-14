<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/parion-wordmark-dark.svg">
  <img src="docs/assets/parion-wordmark-light.svg" width="240" alt="Parion">
</picture>

# Parion

Parion is an inference optimization SDK for applications that usually run every request on a premium configuration. Supply your reference, available profiles, prices and budget. For supported single-turn maintenance tasks, the opt-in pretrained engine uses historical evidence to select and execute a reasoning effort from the first call. Initial calibration is optional.

Python 3.11 to 3.14 target · Zero mandatory runtime dependencies · Apache 2.0

[Pretrained quickstart](docs/CONSUMER_QUICKSTART.md) · [Offline calibration example](#five-minute-offline-quickstart) · [Release review and benchmark](docs/release-review.md) · [Integration](#integrate-a-serving-request)

## Less waiting, lower cost and comparable functional acceptance

In a five-fold grouped replay of **1,086 software maintenance tasks across 513 project and ancestry groups**, the installed SDK changed the effort on 215 calls. Compared with running every task at High, Parion saved 467 seconds of cumulative execution time and $0.158 at the illustrative tariffs. The same functional validator accepted 928 Parion results and 926 High results.

| Metric | Always High | Parion, balanced | Change vs High |
| --- | ---: | ---: | ---: |
| Total inference cost | $3.045–3.110 | $2.887–2.952 | ~5.1% lower |
| Cumulative execution time | 7,263 s | 6,795 s | 6.43% less time |
| Functional acceptance | 85.27% | 85.45% | +0.18 percentage points |
| Median latency | 5.57 s | 5.33 s | 4.33% lower |
| p95 latency | 14.81 s | 14.34 s | 3.15% lower |

Five calls had unknown charges. Both policies used High on those same calls, so their charges cancel in the paired saving. Percentages use the unrounded measurements.

![Measured replay across 1,086 tasks. Always High took 7,263 cumulative seconds and Parion took 6,795. Parion used High on 871 calls, Medium on 120 and Low on 95.](docs/assets/maintenance-replay.svg)

### About 7 minutes saved per 1,000 comparable calls

At the same workload mix and tariffs, the replay projects **7 minutes 10 seconds of cumulative time saved**, **$0.146 less spend** and **about 198 calls automatically switched from High** per 1,000 calls. Concurrent requests can overlap, so cumulative time and batch wall-clock time can differ.

Selection ran locally with zero additional classifier inference calls. The selector's measured p95 overhead was **14.5 µs**. The complete local path, including budget reservation and settlement, had a p95 of **2.57 ms** and is included in Parion's execution time.

### Why not simply use Medium?

Fixed Medium was cheaper and faster than Parion in this replay. It matched High's 926 acceptances, but it failed on **85 tasks that High passed** and gained 85 elsewhere. Parion lost **18** and gained **20** against High. That is **79% fewer individual regressions than fixed Medium**, while retaining the cost and time savings over Always High.

![Paired functional outcomes versus Always High. Fixed Medium lost 85 and gained 85, for 926 accepted. Parion lost 18 and gained 20, for 928 accepted.](docs/assets/maintenance-paired-outcomes.svg)

### Optimize for what matters to you

| Preference | How Parion values a second saved |
| --- | --- |
| `savings` | $0. Prioritize lower inference cost within the quality contract. |
| `balanced` | $0.0002. Weigh cost, time and expected quality together. |
| `speed` | $0.001. Allow a bounded price premium when a faster response is worth it. |

All three presets enforce the configured risk limits and expected premium cap. The default cap is $0.001 per call. Hard request and session budgets apply at dispatch. [Configure your preferences](docs/CONSUMER_QUICKSTART.md)

### Benchmark scope

The replay compared High, Medium and Low on the same requested model, `gpt-5.6-luna`, for single-turn repairs and regression fixtures. Each selection used a model fitted on the other four folds. The 95% group-bootstrap interval for the acceptance difference was **−0.91 to +1.38 percentage points**. These internal estimates support the observed comparison. Production results depend on workload, tariffs and deployment. [Method, comparators and limitations](docs/release-review.md)

## What works before calibration?

| Path | What Parion can execute |
| --- | --- |
| Pretrained maintenance engine, explicit opt-in | For compatible single-turn implementation repairs and regression fixtures, select High, Medium or Low on the requested OpenAI model `gpt-5.6-luna` with a 1,600-token output limit. The bundled evidence covers Python, JavaScript, SQLite and XPath. `UtilityPreferences` supplies the risk and cost–latency contract. `serve_maintenance_response` sends the chosen effort to the host's Responses client. |
| General SDK, conservative default | Start with the eligible reference. Use your own paired evidence, rubric and independent validation to qualify another model or reasoning configuration. The SDK also supports budgeted execution, session affinity and reporting. |
| Other optional paths | A separate historical best-effort prior covers a scoped Python patch workflow. Workload-specific KNN, hybrid estimation and adaptive recovery have their own experimental adoption rules. |

The maintenance engine can choose a faster, slightly more expensive effort when its estimated benefit fits the host's preferences and premium limit. Hard request and session budgets still apply. With an unsupported workload or insufficient evidence, the optimizer can preserve the eligible reference. The packaged policy identifies the requested model by name. Transfer to a particular backend revision is uncertain. [Decision rule and evidence](docs/release-review.md) · [Best-effort prior](docs/bundled-evidence.md)

For scoped maintenance, Parion can prepare a local calibration pair from bundled
High, Medium and Low observations. The comparison uses the application's premium
High reference, host tariffs and quality policy. [Maintenance calibration](docs/maintenance-evidence.md)

For an offline cost and quality comparison, call `optimizer.report(include_history=True)`.
A matching historical study shows observed paired losses and gains, measured latency,
and estimated cost per acceptance at your catalog prices. [Reading historical comparisons](docs/bundled-evidence.md)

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

The offline invoice example also illustrates when a local calibration pays back its setup cost. [Synthetic fixture and break-even calculation](PUBLICATION.md)

## Quality and operational limits

A small sample can justify an exploratory recommendation without establishing how much quality you might lose. Before enabling a conservative downgrade, keep related tasks in the same cluster, freeze the plan and evaluate it on independent holdout clusters. Observed rates from exploratory calibration are not independent validation. The host owns credentials, history, tools, side effects, hard deadlines and billing reconciliation. [Qualification and validation](docs/qualification.md) · [Experimental selection](docs/experimental.md)

[Compatibility and migration](COMPATIBILITY.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache 2.0 license](LICENSE)
