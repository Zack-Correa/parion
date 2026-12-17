"""Offline walk-through: measured workflows in, a calibrated policy and per-task decisions out.

Synthetic evidence: eight projects, each with five routine and three hard tasks, measured on a premium
configuration and on a cheaper one. The cheaper one passes routine tasks only. Task features stand in for
the answers of a decision model. No network calls.
"""

from parion import (
    ContextualEvidence,
    Deployment,
    Embedding,
    GeneralistEngine,
    InferenceConfig,
    ModelProfile,
    Neighborhood,
    Observation,
    PairedCase,
    Preferences,
    Prepared,
    Session,
)

SPACE = "example-questionnaire-v1@example-provider"


class OfflineAdapter:
    def prepare(self, profile, call, limit):
        return Prepared({"model": profile.revision}, 1_800)


def evidence():
    cases, vectors = [], {}
    for project in range(8):
        for i in range(8):
            routine = i < 5
            case_id = f"p{project}-t{i}"
            jitter = 0.01 * (project + i)
            vectors[case_id] = Embedding(SPACE, (1.0, jitter) if routine else (jitter, 1.0))
            cases.append(PairedCase(case_id, f"project-{project}", None, {
                "premium": Observation(True, cost_microusd=500_000, seconds=140.0, calls=12),
                "standard": Observation(routine, cost_microusd=25_000, seconds=10.0, calls=6),
            }))
    return ContextualEvidence(cases, "premium", vectors, identities={
        "premium": InferenceConfig("messages", "large", "output_config.effort", "max"),
        "standard": InferenceConfig("messages", "large", "output_config.effort", "medium"),
    })


def main():
    premium = ModelProfile("premium", "large", max_input_tokens=200_000, max_output_tokens=64_000,
                           input_price=5_000_000, output_price=25_000_000, capabilities={"tools"},
                           execution=InferenceConfig("messages", "large", "output_config.effort", "max"))
    standard = ModelProfile("standard", "large", max_input_tokens=200_000, max_output_tokens=64_000,
                            input_price=5_000_000, output_price=25_000_000, capabilities={"tools"},
                            execution=InferenceConfig("messages", "large", "output_config.effort", "medium"))
    adapter = OfflineAdapter()
    engine = GeneralistEngine(
        [Deployment(premium, adapter), Deployment(standard, adapter)],
        reference="premium", max_output_tokens=64_000,
        preferences=Preferences(mode="savings", max_net_loss=0.05), contextual=evidence(),
    )

    calibration = engine.calibrate(
        lambda case: "Fix the failing test.",
        neighborhoods=(Neighborhood(), Neighborhood(30)),
        decision_cost_microusd=200,       # about 4,600 input tokens at US$ 0.042 per million
        decision_seconds=0.5,
    )
    print(f"Calibrated policy: {calibration.policy} (needs task features: {engine.needs_features})")
    print("policy      acceptance  net-loss bound  cost/workflow  qualifies")
    for name, score in calibration.scores.items():
        print(f"{name:<11} {score.acceptance:>9.1%}  {score.net_upper:>14.3f}  "
              f"US$ {score.cost_per_workflow / 1e6:>8.4f}  {score.passed}")

    for label, features in (("routine", (1.0, 0.0)), ("hard", (0.0, 1.0))):
        choice = engine.decide("Fix the failing test.", Session(f"demo-{label}"), budget=10**9,
                               features=Embedding(SPACE, features))
        print(f"{label} task -> {choice.profile.id} ({choice.reason})")


if __name__ == "__main__":
    main()
