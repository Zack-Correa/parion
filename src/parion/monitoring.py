"""Opt-in host utilities for shadowing, quota admission and release monitoring."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass

from .budget import SessionBudgetLedger
from .profiles import integer, label, number


class PremiumWindow:
    """Concurrency-safe non-overlapping windows. Every prefix satisfies floor(n * percent / 100)."""

    def __init__(self, path):
        self.path = str(path)
        if self.path in ("", ":memory:"):
            raise ValueError("supply a persistent SQLite path")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS quota_config (
                window TEXT PRIMARY KEY, size INTEGER NOT NULL, percent INTEGER NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS quota_requests (
                window TEXT NOT NULL, request TEXT NOT NULL, seq INTEGER NOT NULL, wants INTEGER NOT NULL,
                premium INTEGER NOT NULL, PRIMARY KEY(window,request), UNIQUE(window,seq))""")

    def admit(self, window, request_id, *, wants_premium, size, percent):
        label(window, "window")
        label(request_id, "request ID")
        integer(size, "window size")
        integer(percent, "premium percent")
        if size == 0 or percent > 100 or type(wants_premium) is not bool:
            raise ValueError("invalid quota configuration or preference")
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT OR IGNORE INTO quota_config VALUES (?,?,?)",
                (window, size, percent),
            )
            if db.execute(
                "SELECT size,percent FROM quota_config WHERE window=?", (window,)
            ).fetchone() != (size, percent):
                raise ValueError("configuration changed for existing window")
            prior = db.execute(
                "SELECT wants,premium FROM quota_requests WHERE window=? AND request=?",
                (window, request_id),
            ).fetchone()
            if prior:
                if bool(prior[0]) != wants_premium:
                    raise ValueError("conflicting quota retry")
                return bool(prior[1])
            seq = db.execute(
                "SELECT COALESCE(MAX(seq)+1,0) FROM quota_requests WHERE window=?",
                (window,),
            ).fetchone()[0]
            index = seq % size
            used = db.execute(
                "SELECT COALESCE(SUM(premium),0) FROM quota_requests WHERE window=? AND seq>=?",
                (window, seq - index),
            ).fetchone()[0]
            allowed = wants_premium and used < (index + 1) * percent // 100
            db.execute(
                "INSERT INTO quota_requests VALUES (?,?,?,?,?)",
                (window, request_id, seq, wants_premium, allowed),
            )
            return allowed


@dataclass(frozen=True)
class ShadowOutcome:
    accepted: bool
    cost_microusd: int | None
    served_revision: str


class ShadowEvaluator:
    """Evaluate an isolated, saved conversation using a side-effect-free host callback."""

    def __init__(self, path, experiment, *, budget_microusd, sample_rate=1.0):
        number(sample_rate, "sample rate", 1)
        label(experiment, "experiment")
        self.ledger = SessionBudgetLedger(path)
        self.experiment = experiment
        self.sample_rate = sample_rate
        self.ledger.create_session(experiment, budget_microusd)

    async def evaluate(self, conversation_id, transcript, run_sandboxed, *, max_cost, replay_safe=False):
        if replay_safe is not True:
            raise ValueError("shadow evaluation requires an explicitly replay-safe host callback")
        label(conversation_id, "conversation")
        integer(max_cost, "whole shadow conversation bound")
        key = (self.experiment, conversation_id)
        bucket = int.from_bytes(
            hashlib.sha256(json.dumps(key).encode()).digest(), "big"
        )
        if bucket >= int(self.sample_rate * 2**256):
            return None
        isolated_history = json.loads(json.dumps(transcript, allow_nan=False))
        self.ledger._admit(key, max_cost)
        try:
            self.ledger._publish(key, max_cost)
            self.ledger.begin_dispatch(*key)
        except BaseException:
            self.ledger.release(*key)
            raise
        # After dispatch an unknown charge remains reserved, including on cancellation.
        result = await run_sandboxed(isolated_history)
        if not isinstance(result, ShadowOutcome) or type(result.accepted) is not bool:
            raise ValueError("invalid shadow outcome")
        label(result.served_revision, "served revision")
        if result.cost_microusd is not None:
            self.ledger.settle(*key, inference_cost=result.cost_microusd)
        return result


def drift_report(events):
    """Compare settled observations in frozen and recent windows by revision and language."""
    groups = defaultdict(lambda: defaultdict(list))
    for event in events:
        if event["window"] not in ("baseline", "recent"):
            raise ValueError("expected baseline or recent window")
        groups[(event["revision"], event["language"])][event["window"]].append(event)

    def summary(rows):
        if not rows:
            return None
        out = dict(n=len(rows))
        for key in ("accepted", "abstained", "premium", "cache_hit"):
            vals = [row[key] for row in rows if row.get(key) is not None]
            if any(type(v) is not bool for v in vals):
                raise ValueError(f"{key} must be boolean")
            out[key] = dict(n=len(vals), rate=sum(vals) / len(vals) if vals else None)
        times = [r["terminal_ms"] for r in rows if r.get("terminal_ms") is not None]
        for t in times:
            number(t, "terminal latency")
        out["latency_samples"] = len(times)
        out["terminal_p95_ms"] = (
            sorted(times)[math.ceil(0.95 * len(times)) - 1] if times else None
        )
        return out

    return [
        dict(
            revision=rev,
            language=lang,
            baseline=summary(w["baseline"]),
            recent=summary(w["recent"]),
        )
        for (rev, lang), w in sorted(groups.items())
    ]
