"""One text request to host-authorized native endpoints. Run with --help for arguments."""

import argparse
import asyncio
import json
from pathlib import Path

from parion import (
    Deployment,
    InferenceConfig,
    ModelProfile,
    GeneralistEngine,
    NativeAdapter,
    Preferences,
    Session,
    SessionBudgetLedger,
    ServingReceipt,
)


async def run(settings, prompt, attempt_id, ledger_file):
    import anthropic
    from openai import AsyncOpenAI

    # The installed clients read the host's normal credentials. No automatic replay.
    async with AsyncOpenAI(max_retries=0) as first, anthropic.AsyncAnthropic(max_retries=0) as second:
        clients = {"responses": first.responses.create, "messages": second.messages.create}
        entries = []
        for item in settings["configurations"]:
            fields = dict(item["profile"])
            if fields.get("execution") is not None:
                fields["execution"] = InferenceConfig(**fields["execution"])
            profile = ModelProfile(**fields)
            dialect = item["dialect"]

            def receipt(response, p):
                # Generic clients do not provide a final USD charge. Keep the bound
                # for later reconciliation against a billing receipt under this attempt.
                return ServingReceipt(response, None)

            adapter = NativeAdapter(
                dialect,
                clients[dialect],
                receipt,
                lambda p, body: p.max_input_tokens,
                item["native_efforts"],
            )
            entries.append(
                Deployment(
                    profile,
                    adapter,
                    compute_role=item.get("compute_role"),
                    peer_group=item.get("peer_group"),
                )
            )
        app = GeneralistEngine(
            entries,
            reference=settings["reference"],
            preferences=Preferences(settings.get("preference", "balanced")),
            max_output_tokens=settings["output_cap"],
        )
        ledger = SessionBudgetLedger(ledger_file)
        state = Session(settings["session"])
        ledger.create_session(state.id, settings["budget_microusd"])
        choice, outcome, _ = await app.serve(prompt, session=state, ledger=ledger, attempt_id=attempt_id)
        print(choice.profile.id, choice.reason, choice.excluded)
        print(outcome.value.model_dump_json(indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--attempt", help="durable, unique ID of this authorized request")
    parser.add_argument("--ledger", type=Path, default=Path("parion-budget.sqlite"))
    args = parser.parse_args()
    if args.config is None and args.prompt is None and args.attempt is None:
        parser.print_help()
        return
    if not all((args.config, args.prompt, args.attempt)):
        parser.error("--config, --prompt and --attempt are required together")
    asyncio.run(run(json.loads(args.config.read_text()), args.prompt, args.attempt, args.ledger))


if __name__ == "__main__":
    main()
