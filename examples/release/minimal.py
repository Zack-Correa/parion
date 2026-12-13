"""Choose between illustrative configurations without making a network request."""
import asyncio

from parion import Catalog, InferenceConfig, Measurement, ModelProfile, Policy, Request, Router


async def main():
    profiles = []
    for effort, output_price, mean_ms in [("low", 2_000_000, 1400), ("high", 5_000_000, 950)]:
        profiles.append(ModelProfile(
            f"parser-{effort}", revision="r1", capabilities={"json"},
            execution=InferenceConfig("demo", "parser-r1", "reasoning.effort", effort),
            max_input_tokens=2048, max_output_tokens=512,
            input_price=1_000_000, output_price=output_price,
            measurements={"general": Measurement(
                "extract/v1", quality=.95, samples=40, penalized_mean_ms=mean_ms,
                penalty_deadline_ms=5000,
            )},
        ))
    router = Router(Catalog(profiles))
    request = Request("Extract the quantity.", task="general", output_contract="json",
                      input_tokens=200, expected_output_tokens=30, max_output_tokens=100)
    for objective in ("minimize_cost", "minimize_time_to_acceptance"):
        policy = Policy(objective=objective, suite="extract/v1", min_quality={"general": .9},
                        max_cost=800, require_token_bounds=True,
                        penalty_deadline_ms=5000 if objective == "minimize_time_to_acceptance" else None)
        decision = await router.select(request, policy)
        print(objective, decision.model_id, decision.revision, decision.execution.effort_value,
              f"estimated_micro_usd={decision.expected_cost}",
              f"penalized_ms={decision.estimated_validated_ms}", f"basis={decision.basis}")


if __name__ == "__main__":
    asyncio.run(main())
