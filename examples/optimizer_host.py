"""Reserve a JSON extraction attempt with a host-owned client. Run this example offline."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

from parion import CalibrationReceipt, InferenceConfig, InferenceOptimizer, ModelProfile, Request, SessionBudgetLedger
from parion.serving import ServingReceipt, serve_budgeted


class InvoiceHost:
    def __init__(self, client, optimizer, ledger, session_id):
        self.client = client
        self.optimizer = optimizer
        self.ledger = ledger
        self.session_id = session_id

    async def complete(self, profile, text, max_output, bound, idempotency_key):
        native = profile.execution
        parameters = dict(native.generation_parameters)
        if native.effort_key is not None:
            parameters[native.effort_key] = native.effort_value
        # The adapter enforces this token envelope and quote, disables retries and
        # gets costs from terminal billing receipts. Use provider idempotency when available.
        reply = await self.client.generate(provider=native.provider, deployment=native.deployment,
                                           parameters=parameters, text=text, max_output_tokens=max_output,
                                           cost_limit_microusd=bound, idempotency_key=idempotency_key)
        try:
            value = json.loads(reply.text)
        except (ValueError, TypeError):
            value = None
        return value, reply

    async def evaluate(self, case, profile, bound, turn_id):
        started = monotonic()
        value, receipt = await self.complete(profile, self.client.fixture_text(case.case_id),
                                             64, bound, turn_id)
        return CalibrationReceipt(value, receipt.cost_microusd, 1000 * (monotonic() - started),
                                  cached_input_tokens=getattr(receipt, "cached_input_tokens", None),
                                  response_reused=getattr(receipt, "response_reused", None),
                                  effective_reasoning=getattr(receipt, "effective_reasoning", None))

    async def _dispatch(self, decision, request, attempt_id):
        value, receipt = await self.complete(decision.profile, request.prompt, request.max_output_tokens,
                                             decision.cost_bound_microusd, attempt_id)
        return ServingReceipt(value, receipt.cost_microusd, actual_config=(receipt.config_id, receipt.revision))

    async def serve(self, attempt_id, text, input_tokens, validate, max_cost):
        request = Request(text, output_contract="json", input_tokens=input_tokens, max_output_tokens=64)
        started = monotonic()
        decision, receipt = await serve_budgeted(
            self.optimizer, request, ledger=self.ledger, session_id=self.session_id, attempt_id=attempt_id,
            execute=self._dispatch, workflow="invoice", max_cost_microusd=max_cost)
        accepted = validate(receipt.value)
        self.optimizer.observe(decision, request_id=attempt_id, accepted=accepted,
                               cost_microusd=receipt.cost_microusd, actual_config=receipt.actual_config,
                               outstanding_microusd=decision.cost_bound_microusd if receipt.cost_microusd is None else 0,
                               elapsed_ms=1000 * (monotonic() - started))
        return receipt.value if accepted else None


class FixtureClient:
    """Read-only local extraction. This fixture charges one synthetic micro-USD per token."""
    async def generate(self, *, provider, deployment, parameters, text, max_output_tokens,
                       cost_limit_microusd, idempotency_key):
        value = json.dumps({"invoice_id": text.removeprefix("invoice ")})
        output_tokens = len(value.encode())
        cost = len(text.encode()) + output_tokens
        if output_tokens > max_output_tokens or cost > cost_limit_microusd:
            raise ValueError("fixture exceeds its quoted envelope")
        return SimpleNamespace(text=value, cost_microusd=cost, config_id=deployment, revision="v1")


async def main():
    reference = ModelProfile("extractor", revision="v1", execution=InferenceConfig("fixture", "extractor"),
                             capabilities={"json"}, max_input_tokens=512, max_output_tokens=64,
                             input_price=1_000_000, output_price=1_000_000)
    optimizer = InferenceOptimizer(reference=reference, rubric="invoice-v1", workload_scope="invoices-v1")
    with TemporaryDirectory() as folder:
        ledger = SessionBudgetLedger(Path(folder) / "serving.sqlite")
        ledger.create_session("invoices", 100)
        host = InvoiceHost(FixtureClient(), optimizer, ledger, "invoices")
        text = "invoice A-42"
        value = await host.serve("submission-1", text, len(text.encode()),
                                 lambda item: item == {"invoice_id": "A-42"}, max_cost=80)
        print(json.dumps(value))
        print("Serving budget in micro-USD", ledger.balance("invoices"))


if __name__ == "__main__":
    asyncio.run(main())
