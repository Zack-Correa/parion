"""Compare two synthetic deployments from recorded pairs in report-only mode."""
from parion import (
    InferenceConfig, InferenceOptimizer, ModelProfile, OptimizationPolicy, Outcome, Request, Workload,
)


def main():
    reference = ModelProfile(
        "reference-high", revision="large-v1",
        execution=InferenceConfig("fixture", "large-v1", "reasoning.effort", "high"),
    )
    compact = ModelProfile(
        "compact-default", revision="compact-v3",
        execution=InferenceConfig("fixture", "compact-v3"),
    )
    optimizer = InferenceOptimizer(
        reference=reference, candidates=[compact], rubric="exact-label-v1",
        workload_scope="synthetic-labels-v1",
        policy=OptimizationPolicy(adoption_mode="report_only", max_quality_loss=.05),
    )

    # One independent synthetic document per cluster. Both deployments produced
    # the expected label for every document in this deliberately simple fixture.
    cases = [Workload(str(i), "label", cluster_id=f"doc-{i}") for i in range(256)]
    rows = {}
    for case in cases:
        rows[case.case_id, reference.id] = Outcome(True, 12, 8)
        rows[case.case_id, compact.id] = Outcome(True, 3, 5)
    plan = optimizer.add_evidence(cases, rows, header=optimizer.evidence_header(),
                                  source="synthetic-label-fixture-v1")
    print("Synthetic cross-model calibration recommendation:", plan["default"])
    print("Adoption mode:", optimizer.policy.adoption_mode)
    decision = optimizer.select(Request("Classify the synthetic label."), workflow="label")
    print("Serving decision:", decision.profile.id)
    assert plan["default"] == compact.id and decision.profile.id == reference.id


if __name__ == "__main__":
    main()
