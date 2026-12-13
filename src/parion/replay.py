"""Compare observed paired dispatches and replay host-provided conversation fixtures."""

import argparse
import asyncio
import json
import math
from collections import defaultdict
from pathlib import Path

from .diagnostics import explain
from .evidence import Pair, Profile, paired_cells
from .profiles import Catalog, integer, label, number
from .routing import Request, Router


def _summary(rows, submitted):
    known = {"estimated": 0, "observed": 0}
    unresolved = 0
    unknown = submitted - len(rows)
    unbounded = unknown > 0
    times = []
    successes = 0
    for row in rows:
        ok = row["success"]
        if type(ok) is not bool:
            raise ValueError("success must be an observed boolean")
        successes += ok
        amount = row.get("cost_microusd")
        basis = row.get("cost_basis", "estimated")
        if basis not in known:
            raise ValueError("cost basis must be estimated or observed")
        if amount is not None:
            integer(amount, "known cost")
            known[basis] += amount
        bound = row.get("unknown_cost_upper_microusd")
        if bound is not None:
            integer(bound, "outstanding upper bound")
            unresolved += bound
        if amount is None or bound:
            unknown += 1
            unbounded |= bound is None
        elapsed = row.get("duration_ms")
        if elapsed is None:
            elapsed = row.get("time_to_error_ms")
        if elapsed is not None:
            number(elapsed, "terminal time")
            times.append(elapsed)
    times.sort()
    low = sum(known.values())
    high = None if unbounded else low + unresolved
    return dict(
        submitted=submitted,
        receipts=len(rows),
        accepted=successes,
        known_microusd=known,
        unresolved=unknown,
        upper_total_microusd=high,
        per_known_acceptance_microusd=[
            low / successes,
            high / successes if high is not None else None,
        ]
        if successes and len(rows) == submitted
        else None,
        timed=len(times),
        measured_terminal_p95_ms=times[math.ceil(0.95 * len(times)) - 1]
        if times
        else None,
        all_terminal_times_known=len(times) == submitted,
    )


def compare_receipts(receipts, *, economy, premium, arms=("auto", "fixed")):
    if economy == premium or len(set(arms)) != 2:
        raise ValueError("distinct candidate and arm IDs required")
    cases = defaultdict(dict)
    for row in receipts:
        case, arm = row["case"], row["mode"]
        label(case, "case")
        if arm not in arms or arm in cases[case]:
            raise ValueError("unexpected or repeated arm for case")
        if row["model"] not in (economy, premium):
            raise ValueError("unexpected served model")
        cases[case][arm] = row
    matrix = []
    by_profile = defaultdict(list)
    for case, variants in cases.items():
        rows = list(variants.values())
        # If both arms reached the same executor, the missing alternative stays unknown.
        grades = defaultdict(set)
        for receipt in rows:
            grades[receipt["model"]].add(receipt["success"])
        outcomes = {
            model: next(iter(values)) if len(values) == 1 else None
            for model, values in grades.items()
        }
        if (
            len(
                {
                    (
                        r.get("use_case") or r.get("task") or "unknown",
                        r.get("complexity") or "unknown",
                    )
                    for r in rows
                }
            )
            > 1
        ):
            raise ValueError("inconsistent case profile across arms")
        profile = Profile(
            rows[0].get("use_case") or rows[0].get("task") or "unknown",
            rows[0].get("complexity") or "unknown",
        )
        pair = Pair(case, case, profile, outcomes.get(economy), outcomes.get(premium))
        matrix.append(pair)
        by_profile[profile].append(pair)
    return dict(
        cases=len(cases),
        paired=paired_cells(matrix),
        by_profile=[
            dict(use_case=p.use_case, complexity=p.complexity, cells=paired_cells(v))
            for p, v in by_profile.items()
        ],
        arms={
            a: _summary([v[a] for v in cases.values() if a in v], len(cases))
            for a in arms
        },
    )


_DEMO = {
    "catalog": {
        "models": [
            {"id": "small", "revision": "v1", "strengths": {"brainstorm": 1}},
            {"id": "strict", "revision": "v2", "capabilities": ["strict_json"]},
        ]
    },
    "turns": [
        {
            "request": {"prompt": "Brainstorm names."},
            "observations": [
                {
                    "receipt_id": "synthetic-opening",
                    "model": "small",
                    "revision": "v1",
                    "history": [],
                    "accepted": True,
                    "estimated_microusd": 80,
                }
            ],
        },
        {
            "request": {"prompt": "Return the choice as JSON."},
            "contract": "strict_json",
            "observations": [
                {
                    "receipt_id": "synthetic-invalid",
                    "model": "small",
                    "revision": "v1",
                    "history": ["synthetic-opening"],
                    "accepted": False,
                    "estimated_microusd": 60,
                },
                {
                    "receipt_id": "synthetic-valid",
                    "model": "strict",
                    "revision": "v2",
                    "history": ["synthetic-opening"],
                    "accepted": True,
                    "estimated_microusd": 110,
                },
            ],
        },
        {"request": {"prompt": "Continue."}, "observations": []},
    ],
}


async def replay(document):
    """Replay deterministic choices. Attribute an observation only on its recorded path."""
    router = Router(Catalog.from_json(json.dumps(document["catalog"])))
    sessions = {}
    histories = {"current": [], "candidate": []}
    output = []
    for index, turn in enumerate(document["turns"]):
        row = {}
        observations = turn.get("observations", ())
        for observation in observations:
            label(observation["receipt_id"], "unique response ID")
            if type(observation["accepted"]) is not bool:
                raise ValueError("an observation requires an acceptance grade")
        if len({o["receipt_id"] for o in observations}) != len(observations):
            raise ValueError("duplicate response ID in turn")
        for arm in histories:
            args = dict(turn["request"])
            if arm == "candidate" and turn.get("contract"):
                args["output_contract"] = turn["contract"]
            req = Request(**args)
            chosen = await router.select_turn(
                req,
                session=sessions.get(arm),
                adaptive=arm == "candidate",
                subtask=turn.get("subtask", False),
            )
            decision = chosen.decision
            model = [decision.model_id, decision.revision]
            matches = [
                o
                for o in observations
                if [o["model"], o["revision"]] == model
                and histories[arm] is not None
                and o["history"] == histories[arm]
                and o.get("arm", arm) == arm
            ]
            if len(matches) > 1:
                raise ValueError("ambiguous observation on replay path")
            row[arm] = dict(
                explanation=explain(router, req, decision),
                observation=matches[0] if matches else None,
            )
            if matches and matches[0]["accepted"]:
                histories[arm].append(matches[0]["receipt_id"])
                sessions[arm] = chosen.session
            else:
                histories[arm] = (
                    None  # Subsequent actual outcomes have no matched accepted history.
                )
        output.append(dict(turn=index + 1, **row))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--conversation", type=Path)
    source.add_argument("--receipts", type=Path)
    parser.add_argument("--economy")
    parser.add_argument("--premium")
    args = parser.parse_args(argv)
    if args.receipts:
        if not args.economy or not args.premium:
            parser.error("specify both executor IDs")
        with args.receipts.open(encoding="utf-8") as f:
            result = compare_receipts(
                (json.loads(s) for s in f if s.strip()),
                economy=args.economy,
                premium=args.premium,
            )
    else:
        data = json.loads(args.conversation.read_text()) if args.conversation else _DEMO
        result = dict(
            fixture="user" if args.conversation else "synthetic",
            turns=asyncio.run(replay(data)),
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
