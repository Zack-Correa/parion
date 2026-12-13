"""Compare three native effort settings on synthetic invoices. Entirely offline."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from parion import (
    CalibrationReceipt, InferenceConfig, InferenceOptimizer, ModelProfile,
    OptimizationPolicy, Request, SessionBudgetLedger, Workload,
)


def optimizer():
    def profile(effort):
        return ModelProfile(
            effort, "fixture-v1",
            execution=InferenceConfig("fixture", "extractor-v1", "reasoning.effort", effort),
            capabilities={"json"}, max_input_tokens=512, max_output_tokens=64,
            input_price=100_000, output_price=500_000,
        )

    return InferenceOptimizer(
        reference=profile("high"),
        candidates=[profile("medium"), profile("low")],
        rubric="exact-invoice-id-v1",
        workload_scope="synthetic-invoices-v1",
        # This small teaching fixture explicitly permits observed-rate selection.
        policy=OptimizationPolicy(
            adoption_mode="exploratory", confidence=0, max_quality_loss=.03,
            expected_submissions=100,
        ),
    )


def fixture(case_id, effort):
    charge = {"high": 10, "medium": 4, "low": 2}[effort]
    value = None if effort == "low" and int(case_id) % 3 == 0 else {"invoice_id": case_id}
    return value, charge


def accepted(case_id, value):
    return value == {"invoice_id": case_id}


async def main():
    cases = [
        Workload(str(i), "invoice", cluster_id=f"fixture-{i}", replay_safe=True)
        for i in range(12)
    ]

    async def execute(case, profile, bound, turn_id):
        value, charge = fixture(case.case_id, profile.execution.effort_value)
        assert charge <= bound
        return CalibrationReceipt(value, charge, 5)

    with TemporaryDirectory() as tmp:
        opt = optimizer()
        ledger = SessionBudgetLedger(Path(tmp) / "purse.sqlite")
        args = dict(ledger=ledger, session_id="calibration", upper_bound=lambda case, model: 10)
        quote = await opt.quote(cases, **args)
        print("Synthetic fixture. Maximum calibration exposure (micro-USD):", quote.max_exposure_microusd)
        await opt.calibrate(
            cases, **args, budget_microusd=360, execute=execute,
            validate=lambda case, value: accepted(case.case_id, value),
        )
        plan = Path(tmp) / "plan.json"
        opt.save_plan(plan)
        service = optimizer()
        service.load_plan(plan)

        # Local execution has no external charge or side effects.
        request = Request("Extract the ID from invoice 42.", output_contract="json",
                          input_tokens=20, max_output_tokens=16)
        decision = service.select(request, workflow="invoice")
        assert decision.profile.id == "medium"
        value, charge = fixture("42", decision.profile.execution.effort_value)
        service.observe(
            decision, request_id="synthetic-request-42", accepted=accepted("42", value),
            cost_microusd=charge, elapsed_ms=5,
            actual_config=(decision.profile.id, "fixture-v1"),
        )
        print(service.report(text=True, projection_submissions=100))


if __name__ == "__main__":
    asyncio.run(main())
