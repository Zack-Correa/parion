# Parion

**Intelligence, without excess.**

Parion is a local-first Python SDK for model and reasoning-effort optimization. Start with the configuration your application already uses, register supported alternatives and evaluate them on representative tasks using your own validator.

Your host initiates calibration or imports compatible evidence. Parion compares cost and quality and can recommend a cheaper fixed configuration or keep the reference. In conservative mode, a downgrade requires independent holdout validation.

The standard package also offers an opt-in pretrained policy for single-turn maintenance
on the requested OpenAI model `gpt-5.6-luna`, using High, Medium or Low and a 1,600-token
output limit. It prices candidate efforts at the host's tariffs, checks paired quality
risk and can pay a bounded premium for lower latency. Its Responses adapter executes
the selected effort. The general SDK can compare other models using host evidence.
[Consumer quickstart](https://github.com/Zack-Correa/parion/blob/main/docs/CONSUMER_QUICKSTART.md) · [Supported scope and aggregate evidence](https://github.com/Zack-Correa/parion/blob/main/docs/release-review.md)

## Installation

```sh
pip install parion
```

Python 3.11 to 3.14. No mandatory third-party runtime dependencies.

## Serve within a budget

After setting up your optimizer and ledger, the serving helper selects an eligible configuration, reserves its cost bound and calls your inference executor.

```python
from parion import Request
from parion.serving import serve_budgeted

async def serve_invoice(optimizer, ledger, attempt_id, text, input_tokens, execute):
    request = Request(
        text, output_contract="json",
        input_tokens=input_tokens, max_output_tokens=64,
    )
    return await serve_budgeted(
        optimizer, request, ledger=ledger,
        session_id="invoices", attempt_id=attempt_id,
        workflow="invoice", max_cost_microusd=200,
        execute=execute,
    )
```

Create the shared budget session before serving. Your executor must enforce the quoted token and cost bounds, disable implicit retries and return an authoritative receipt (or report unknown usage). The host initiates calibration or imports evidence, validates delivered results and records observations. It also owns inference, credentials, conversations and billing.

See the [complete runnable host example](https://github.com/Zack-Correa/parion/blob/main/examples/optimizer_host.py) and the [serving guide](https://github.com/Zack-Correa/parion/blob/main/docs/serving.md) for setup and reconciliation.

## Try it offline

The source distribution includes a five-minute synthetic calibration example, documentation and tests. Run `python examples/optimizer_quickstart.py` after installing the source tree. No credentials or model endpoint are needed. The synthetic results illustrate the SDK's behavior; they do not measure live-model savings.

[GitHub repository](https://github.com/Zack-Correa/parion) · [Qualification guide](https://github.com/Zack-Correa/parion/blob/main/docs/qualification.md) · [Issues](https://github.com/Zack-Correa/parion/issues) · [Changelog](https://github.com/Zack-Correa/parion/blob/main/CHANGELOG.md)

Apache License 2.0.
