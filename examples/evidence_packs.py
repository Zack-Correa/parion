"""Discover which packaged evidence packs cover your catalog, and route calls through them, offline.

Each pack measures one kind of work. The router calibrates every compatible pack on its own and decides each
call only with the packs that describe it (by whether it requires tools and whether it continues a
conversation); no prompt is classified. Tariffs are illustrative (micro-USD per million tokens: input, cache
read, output); replace them with yours.

    python examples/evidence_packs.py                  # stable packs
    python examples/evidence_packs.py --experimental   # experimental packs too
"""

import argparse

from parion import (Deployment, InferenceConfig, Invocation, ModelProfile, PackRouter, Preferences, Prepared,
                    Session, available_packs, compatible_packs)

# One OpenAI-compatible chat endpoint; "reasoning_effort" is the effort field the packs were measured with.
CATALOG = {
    "claude-opus-5-5": ("claude-opus-5-5", None, (5_000_000, 500_000, 25_000_000)),
    "claude-sonnet-5-5:low": ("claude-sonnet-5-5", "low", (3_000_000, 300_000, 15_000_000)),
    "claude-haiku-5-5": ("claude-haiku-5-5", None, (1_000_000, 100_000, 5_000_000)),
    "gpt-6.1-sol:low": ("gpt-6.1-sol", "low", (1_250_000, 125_000, 10_000_000)),
    "gpt-6-luna:low": ("gpt-6-luna", "low", (250_000, 25_000, 2_000_000)),
    "gemini-4-hydrogen:low": ("gemini-4-hydrogen", "low", (300_000, 30_000, 2_500_000)),
}


class Offline:
    def prepare(self, profile, call, limit):
        return Prepared({"model": profile.revision}, 2_000)


def deployments():
    out = []
    for pid, (model, effort, (inp, read, outp)) in CATALOG.items():
        profile = ModelProfile(pid, model, capabilities={"tools"}, max_input_tokens=1_000_000,
                               max_output_tokens=64_000, input_price=inp, cache_read_price=read, output_price=outp,
                               execution=InferenceConfig("chat", model, "reasoning_effort" if effort else None,
                                                         effort))
        out.append(Deployment(profile, Offline()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experimental", action="store_true", help="load the experimental packs too")
    args = parser.parse_args()
    deps = deployments()

    print("packaged packs:")
    for name, info in available_packs(experimental=True).items():
        print(f"  {name:<27} {info['status']:<13} {info['tasks']:>4} tasks, {info['projects']:>2} clusters")

    print("\ncompatible with this catalog (reference claude-opus-5-5):")
    for name, found in compatible_packs(deps, "claude-opus-5-5", experimental=args.experimental).items():
        print(f"  {name:<27} {len(found.configurations)} configurations on {found.tasks} paired tasks"
              + (f"; left out: {', '.join(found.sparse)}" if found.sparse else ""))

    router = PackRouter.pretrained(deps, reference="claude-opus-5-5", max_output_tokens=64_000,
                                   experimental=args.experimental, preferences=Preferences(mode="balanced"))
    print("\ncalibrated policies:")
    for name, calibration in router.calibrations.items():
        print(f"  {name:<27} {calibration.policy}")
    for name, why in router.skipped.items():
        print(f"  {name:<27} skipped: {why}")

    print("\ndecisions:")
    calls = {
        "single-turn request": ("Return the rows whose total exceeds 100, as JSON.", Session("one")),
        "tool-using workflow": (Invocation("Refund the damaged item.", required={"tools"}), Session("two")),
        "conversation turn": (Invocation("And for March?", history=(("user", "Totals for February?"),
                                                                    ("assistant", "4,210."))), Session("three")),
    }
    for label, (call, session) in calls.items():
        route = router.route(call, session, budget=10**12)
        packs = ", ".join(route.packs) or "none"
        print(f"  {label:<20} -> {route.profile_id:<22} ({route.reason}; packs: {packs})")


if __name__ == "__main__":
    main()
