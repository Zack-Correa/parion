<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/parion-wordmark-dark.svg">
  <img alt="Parion" src="docs/assets/parion-wordmark-light.svg" width="286">
</picture>

# Intelligence, without excess.

**Evidence-driven model and reasoning-effort optimization.**

Spend less on AI inference. Stop guessing which model and reasoning effort to use.

Parion is a local-first Python SDK that compares configurations against the one your users already rely on. Bring representative tasks, a validator and a budget. The result can be a smaller model, the same model with less reasoning, or a reason to keep the reference.

CPython 3.11–3.14 target · Zero mandatory runtime dependencies · Apache 2.0

## What a cheaper accepted result looks like

In the **offline synthetic quickstart**, high and medium effort each extract all 12 invoice IDs. Medium costs 4 simulated micro-USD per accepted invoice against 10 for high. Low is cheaper still, but misses four invoices and exceeds the three-percentage-point quality allowance.

![Synthetic invoice calibration. High accepts 12 of 12 at 10 micro-USD per acceptance, medium accepts 12 of 12 at 4, and low accepts 8 of 12 at 3.](docs/assets/synthetic-results.svg)

The fixture supplies every response and charge. These figures illustrate the selection rule, exclude setup and provide no estimate of live-model performance. [Fixture and arithmetic](PUBLICATION.md)

## Why evaluate both model and effort?

An application often uses one expensive configuration across every request. A model change can affect the output contract, and a native reasoning setting can change the cost or time to a validated answer. Parion compares the combinations your host can execute against the same application validator.

![Illustrative model-by-effort matrix showing supported combinations, a candidate and a reference.](docs/assets/configuration-space.svg)

The columns illustrate one possible catalog. Register provider-supported combinations and measure them on your workload. A shared effort label carries no cross-provider quality ranking. [Cost and quality diagram](docs/assets/inference-frontier.svg) · [Configuration identity](COMPATIBILITY.md)

## How it works

![Start with a reference, candidates, validator and budget. Calibrate, choose a qualified fixed setting or retain the reference, validate a frozen plan, then serve and monitor. Paid revalidation requires authorization.](docs/assets/optimization-flow.svg)

| Typical heuristic router | Parion |
| --- | --- |
| Starts with a rule for choosing a model per request | First tests whether one fixed model and effort meets the workload target |
| Uses a predefined signal to make routing decisions | Compares candidate outcomes under the application's validator |
| Estimates the cost of a request | Accounts for setup and serving at equal accepted output |

With insufficient evidence Parion can retain an eligible reference. If the reference also violates a hard request constraint, selection raises `PolicyUnsatisfied`.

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

In the invoice fixture, measuring **all three settings** costs 192 simulated micro-USD. High and medium have the same synthetic acceptance rate, so a fixed high reference costs `10 × N` micro-USD for N accepted invoices. Medium costs `192 + 4 × N` including setup. Both total 320 at **32 accepted invoices**. At 100, the totals are 1,000 and 592.

![Synthetic equal-output projection. The 10 micro-USD reference and the 4 micro-USD alternative with 192 micro-USD setup break even at 32 accepted invoices.](docs/assets/break-even.svg)

The projection holds the fixture’s acceptance rates, workload mix and unit charges constant. It includes a single calibration and excludes infrastructure and future validation. Serving reports distinguish receipts from estimates of what an unexecuted reference would have cost. [Economics and evidence](PUBLICATION.md)

## Quality and operational limits

Small samples can support a recommendation while leaving substantial uncertainty about quality loss. Keep related tasks together, freeze the plan and evaluate on independent holdout clusters before enabling a conservative downgrade. An exploratory decision based on observed rates has a different meaning from an independently validated plan. The host owns credentials, history, tools, side effects, hard deadlines and billing reconciliation. [Qualification and validation](docs/qualification.md) · [Experimental selection](docs/experimental.md)

[Compatibility and migration](COMPATIBILITY.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Apache 2.0 license](LICENSE)
