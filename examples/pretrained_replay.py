"""Reproduce the leave-one-project-out replay from the installed package, with your own tariffs.

Uses only the packaged evidence. For each of the 14 projects, Parion calibrates on the other 13 and decides
every held-out task; each decision is scored with what that configuration really did on that task. Costs are
recomputed from measured tokens with the tariffs below (micro-USD per million tokens; edit them to yours).

    python examples/pretrained_replay.py            # one rule vs the reference (no decision model)
    python examples/pretrained_replay.py --per-task # per-task policies may compete, using packaged vectors
"""

import argparse
import math
import random

from parion import (DEFAULT_NEIGHBORHOODS, Deployment, GeneralistEngine, InferenceConfig, ModelProfile, Neighborhood, Preferences,
                    Prepared, Session, pack_info, packaged_evidence)

# Illustrative tariffs (input, cache read, output); replace with yours. Same-model effort comparisons do not
# depend on them; cross-model comparisons do.
CATALOGS = {
    "Claude Opus 5.5, max": ("opus/max", {
        "opus/max": ("claude-opus-5-5", "output_config.effort", "max", (5_000_000, 500_000, 25_000_000)),
        "opus/medium": ("claude-opus-5-5", "output_config.effort", "medium", (5_000_000, 500_000, 25_000_000)),
        "sonnet/medium": ("claude-sonnet-5-5", "output_config.effort", "medium", (3_000_000, 300_000, 15_000_000)),
    }),
    "GPT-6.2 Sol, extra-high": ("sol/xhigh", {
        "sol/xhigh": ("gpt-6.2-sol", "reasoning.effort", "xhigh", (1_250_000, 125_000, 10_000_000)),
        "sol/medium": ("gpt-6.2-sol", "reasoning.effort", "medium", (1_250_000, 125_000, 10_000_000)),
        "luna/low": ("gpt-5.6-luna", "reasoning.effort", "low", (250_000, 25_000, 2_000_000)),
    }),
}
DECISION_COST, DECISION_SECONDS = 35, 0.19  # about 820 input tokens at US$ 0.042 per million; median latency


class Offline:
    def prepare(self, profile, call, limit):
        return Prepared({"model": profile.revision}, 2_000)


def deployments(entries):
    out = []
    for pid, (model, key, effort, (inp, read, outp)) in entries.items():
        profile = ModelProfile(pid, model, capabilities={"tools"}, max_input_tokens=200_000, max_output_tokens=64_000,
                               input_price=inp, cache_read_price=read, output_price=outp,
                               execution=InferenceConfig("host", model, key, effort))
        out.append(Deployment(profile, Offline()))
    return out


def replay(reference, entries, margin, per_task):
    deps = deployments(entries)
    full = packaged_evidence(deps, reference)
    space = pack_info()["space"] if per_task else None
    rows, policies = [], {}
    for project in full.clusters:
        train = full.without_cluster(project)
        engine = GeneralistEngine(deps, reference=reference, max_output_tokens=64_000, contextual=train,
                                  preferences=Preferences(mode="savings", max_net_loss=margin))
        cal = engine.calibrate(neighborhoods=DEFAULT_NEIGHBORHOODS if space else (Neighborhood(),),
                               decision_cost_microusd=DECISION_COST if space else 0,
                               decision_seconds=DECISION_SECONDS if space else 0.0)
        policies[cal.policy] = policies.get(cal.policy, 0) + 1
        for case in (c for c in full.cases if c.cluster == project):
            features = full.vector(case.case_id) if engine.needs_features else None
            pick = engine.decide("Complete the task.", Session("replay"), budget=10**12, features=features).profile.id
            rows.append((project, case.outcomes[pick], case.outcomes[reference], engine.needs_features, pick))
    return rows, policies


def report(name, rows, policies, reference):
    n = len(rows)
    chosen = sum(o.accepted for _, o, _, _, _ in rows)
    premium = sum(r.accepted for _, _, r, _, _ in rows)
    extra = lambda used, value: value if used else 0
    cost = sum(o.cost_microusd + extra(u, DECISION_COST) for _, o, _, u, _ in rows)
    ref_cost = sum(r.cost_microusd for _, _, r, _, _ in rows)
    seconds = sum(o.seconds + extra(u, DECISION_SECONDS) for _, o, _, u, _ in rows)
    ref_seconds = sum(r.seconds for _, _, r, _, _ in rows)
    ref_calls = sum(r.calls for _, _, r, _, _ in rows)
    per_project = {}
    for project, o, r, _, _ in rows:
        per_project.setdefault(project, []).append(int(o.accepted) - int(r.accepted))
    rng, draws = random.Random(7), []
    projects = sorted(per_project)
    for _ in range(5_000):
        sample = [d for p in (rng.choice(projects) for _ in projects) for d in per_project[p]]
        draws.append(sum(sample) / len(sample))
    draws.sort()
    mix = {}
    for *_, pick in rows:
        mix[pick] = mix.get(pick, 0) + 1
    print(f"\n{name}  (reference {reference})")
    print(f"  policies over {len(projects)} folds: {policies}")
    print(f"  choices: " + ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in sorted(mix.items())))
    print(f"  accepted: {chosen}/{n} vs {premium}/{n}  difference {100 * (chosen - premium) / n:+.1f} pp "
          f"(95% CI {100 * draws[125]:+.1f} to {100 * draws[4874]:+.1f})")
    print(f"  cost vs reference: {100 * (cost / ref_cost - 1):+.0f}%   "
          f"cost per accepted workflow: {cost / max(chosen, 1) / 1e6:.4f} vs {ref_cost / max(premium, 1) / 1e6:.4f} USD")
    print(f"  provider time: {ref_seconds:,.0f} s -> {seconds:,.0f} s; "
          f"saved per 1,000 reference calls: {(ref_seconds - seconds) / ref_calls * 1000 / 60:,.1f} min")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-task", action="store_true", help="let per-task policies compete (packaged vectors)")
    parser.add_argument("--margin", type=float, default=0.06, help="max_net_loss (default 0.06)")
    args = parser.parse_args()
    print(pack_info()["description"])
    for name, (reference, entries) in CATALOGS.items():
        rows, policies = replay(reference, entries, args.margin, args.per_task)
        report(name, rows, policies, reference)


if __name__ == "__main__":
    main()
