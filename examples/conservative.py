"""Offline conservative adoption with prespecified, disjoint synthetic families."""
import asyncio

from parion import InferenceConfig, InferenceOptimizer, ModelProfile, Outcome, Request, Workload
from parion.validation import required_independent_clusters


def profile(effort):
    return ModelProfile(effort, "1", execution=InferenceConfig(
        "synthetic", "offline", "effort", effort))


def cohort(split, size):
    return [Workload(f"{split}-{i}", "extract", cluster_id=f"family-{split}-{i}")
            for i in range(size)]


def receipts(cases):
    # Independent synthetic families for this deterministic illustration only.
    return {(case.case_id, config): Outcome(True, cost, 5)
            for case in cases for config, cost in (("high", 10), ("medium", 6))}


async def main():
    optimizer = InferenceOptimizer(reference=profile("high"), candidates=[profile("medium")],
                                   rubric="offline-grade-v1", workload_scope="synthetic-families-v1")
    n = required_independent_clusters(.05)
    train, test = cohort("calibration", n), cohort("holdout", n)
    header = optimizer.evidence_header()
    optimizer.add_evidence(train, receipts(train), header=header, source="synthetic-calibration")
    request = Request("Extract the synthetic value.")
    assert optimizer.plan["default"] == "medium"
    assert optimizer.select(request).profile.id == "high"
    optimizer.freeze_plan(test)
    result = await optimizer.validate_plan(receipts(test), header=header, source="synthetic-holdout")
    assert result["status"] == "independently_validated"
    assert optimizer.select(request).profile.id == "medium"
    print(f'{n} independent synthetic holdout families, {result["status"]}.')
    print(optimizer.report(projection_submissions=1000, text=True))


if __name__ == "__main__":
    asyncio.run(main())
