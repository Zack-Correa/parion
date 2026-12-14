"""Cold-start Responses execution. Rates below are illustrative host tariffs."""
from parion import (InferenceConfig, InferenceOptimizer, ModelProfile, Request,
                    UtilityPreferences, serve_maintenance_response)


def optimizer(preference="balanced"):
    model = "gpt-5.6-luna"
    def available(effort):
        return ModelProfile(effort, model, input_price=1_000_000, cache_read_price=100_000,
                            output_price=3_000_000, max_input_tokens=32_768, max_output_tokens=1600,
                            execution=InferenceConfig("openai", model, "reasoning.effort", effort,
                                                      generation_parameters={"max_output_tokens": 1600}))
    return InferenceOptimizer(reference=available("high"), candidates=[available("medium"), available("low")],
                              rubric="functional-maintenance-v1", workload_scope="single-turn-maintenance-v1",
                              workload_kind="software_maintenance",
                              pretrained=UtilityPreferences(preference, cache_write_price=1_000_000))


async def run_ticket(app, request, *, language, client, ledger, attempt_id, charge):
    decision, receipt = await serve_maintenance_response(
        app, request, create=client.responses.create, charge=charge, ledger=ledger,
        session_id="maintenance", attempt_id=attempt_id, maintenance_language=language)
    return decision.profile.execution, receipt.value


def example_request():
    return Request("Maintenance ticket: preserve zero counts\nCurrent implementation:\n"
                   "function count(x) { return x || 1 }\nReturn the corrected JavaScript function.",
                   input_tokens=512, max_output_tokens=1600)
