"""Offline calibration planning with illustrative host rates, in micro-USD per million tokens."""
from parion import InferenceConfig, InferenceOptimizer, ModelProfile, Request


def profile(effort):
    model = "gpt-5.6-luna"
    return ModelProfile(
        effort, model, input_price=1_000_000, output_price=3_000_000,
        cache_read_price=100_000,
        execution=InferenceConfig("openai", model, "reasoning.effort", effort,
                                  generation_parameters={"max_output_tokens": 1600}),
    )


def main():
    app = InferenceOptimizer(reference=profile("high"), candidates=[profile("medium"), profile("low")],
                             rubric="local-tests-v1", workload_scope="application-repairs-v1",
                             workload_kind="maintenance_repair")
    scenario = app.calibration_comparison(cache_write_prices=1_000_000)
    for arm, row in scenario["comparisons"].items():
        print(arm, row["accepted"], "accepted;", row["losses"], "lost;", row["gains"], "gained;",
              round(row["reconstructed_per_accept_microusd"], 2), "micro-USD per acceptance")
    planned = app.prepare_calibration(cache_write_prices=1_000_000)
    if planned:
        print("Local calibration catalog:", [p.id for p in planned.catalog.models])
        print("Cold serving configuration:", planned.select(Request("repair")).profile.id)
    print("Full registered panel:", app.calibration_comparison(
        population="representative", cache_write_prices=1_000_000)["comparisons"]["high"]["missing_receipts"],
        "missing High receipts")


if __name__ == "__main__":
    main()
