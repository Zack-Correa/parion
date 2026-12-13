"""Opt-in registration evaluation with durable, at-most-once adapter calls."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import sqlite3
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any


def _identifier(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a nonempty string")


def _money(value: int) -> None:
    if type(value) is not int or not 0 <= value <= (2**63 - 1) // 2:
        raise ValueError("costs and budgets must fit the nonnegative 62-bit micro-USD range")


def _finite(value: float) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class EvaluationCase:
    case_id: str
    task: str
    prompt: str
    reference: str = ""
    rubric: str = ""

    def __post_init__(self):
        _identifier(self.case_id, "case ID")
        if self.task not in ("implementation", "brainstorm", "analysis", "general"):
            raise ValueError(f"unsupported case task {self.task!r}")
        _identifier(self.prompt, "prompt")
        if not isinstance(self.reference, str) or not isinstance(self.rubric, str):
            raise ValueError("reference and rubric must be strings")


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


@dataclass(frozen=True)
class EvaluationSuite:
    name: str
    revision: str
    cases: Sequence[EvaluationCase]
    grader_id: str
    grader_revision: str
    grader_settings: Mapping[str, Any] = field(default_factory=dict, kw_only=True)
    inference_settings: Mapping[str, Any] = field(default_factory=dict, kw_only=True)
    score_min: float = field(default=0., kw_only=True)
    score_max: float = field(default=1., kw_only=True)
    fingerprint: str = field(init=False)

    def __post_init__(self):
        for key in ("name", "revision", "grader_id", "grader_revision"):
            _identifier(getattr(self, key), key)
        cases = tuple(self.cases)
        if not cases or not all(isinstance(case, EvaluationCase) for case in cases):
            raise ValueError("suite requires at least one evaluation case")
        if len({case.case_id for case in cases}) != len(cases):
            raise ValueError("duplicate case ID")
        if not (_finite(self.score_min) and _finite(self.score_max)
                and self.score_min < self.score_max
                and math.isfinite(self.score_max - self.score_min)):
            raise ValueError("invalid score scale")
        object.__setattr__(self, "cases", cases)
        payload = dict(schema=1, name=self.name, revision=self.revision,
                       grader_id=self.grader_id, grader_revision=self.grader_revision,
                       cases=[asdict(case) for case in cases],
                       scale=[float(self.score_min), float(self.score_max)])
        for key in ("grader_settings", "inference_settings"):
            settings = getattr(self, key)
            if not isinstance(settings, Mapping):
                raise ValueError(f"{key} must be a JSON object")
            # Copy before fingerprinting so later caller mutations cannot change a suite.
            data = json.loads(json.dumps(dict(settings), allow_nan=False, sort_keys=True))
            payload[key] = data
            object.__setattr__(self, key, _freeze(data))
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        object.__setattr__(self, "fingerprint", hashlib.sha256(canonical.encode()).hexdigest())


@dataclass(frozen=True)
class CandidateOutput:
    text: str
    cost_microusd: int | None = None
    ttft_ms: float | None = None
    duration_ms: float | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class Grade:
    """A score on the suite scale. None records an abstention."""
    score: float | None
    cost_microusd: int | None = None


@dataclass(frozen=True)
class Measurement:
    score: float
    samples: int
    fingerprint: str
    p95_ttft_ms: float | None
    p95_duration_ms: float | None
    mean_reasoning_tokens: float | None = None


@dataclass(frozen=True)
class RegistrationReport:
    status: str
    spent_microusd: int
    reserved_microusd: int
    case_states: Mapping[str, str]
    measurements: Mapping[str, Measurement]


def _p95(values):
    if any(value is None for value in values):
        return None
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


async def _invoke(fn, *args):
    if inspect.iscoroutinefunction(fn):
        return await fn(*args)
    result = await asyncio.to_thread(fn, *args)
    return await result if inspect.isawaitable(result) else result


class Evaluator:
    """File-backed ledger shared by registrations across workers and restarts.

    Each reservation commits before invoking its adapter. A crash or cancellation
    retains the claim indefinitely because replay could charge the operator twice.
    Insufficient budget or unknown pricing is retryable on a later registration.
    Use a path on a filesystem supporting SQLite locking. The database temporarily
    stores candidate outputs until their grading step terminates.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)
        if not self.path or self.path == ":memory:":
            raise ValueError("registration requires a persistent SQLite file")
        with self._connection(write=True) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS evaluation_cases (
                    model TEXT NOT NULL, revision TEXT NOT NULL, suite TEXT NOT NULL,
                    case_id TEXT NOT NULL, task TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT 'candidate_ready',
                    spent INTEGER NOT NULL DEFAULT 0, reserved INTEGER NOT NULL DEFAULT 0,
                    output TEXT, score REAL, ttft REAL, duration REAL,
                    PRIMARY KEY (model, revision, suite, case_id)
                )
            """)

            if "reasoning_tokens" not in {r["name"] for r in db.execute("PRAGMA table_info(evaluation_cases)")}:
                db.execute("ALTER TABLE evaluation_cases ADD COLUMN reasoning_tokens INTEGER")

    @contextmanager
    def _connection(self, *, write=False):
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            if write:
                db.commit()
        finally:
            db.close()  # Rolls back any interrupted transaction.

    _key = "model=? AND revision=? AND suite=?"
    _case_key = _key + " AND case_id=?"

    def report(self, model_id: str, revision: str, suite: EvaluationSuite) -> RegistrationReport:
        """Read one atomic snapshot. Only complete task samples can be published."""
        with self._connection() as db:
            rows = db.execute(
                "SELECT case_id, task, state, spent, reserved, score, ttft, duration, reasoning_tokens "
                f"FROM evaluation_cases WHERE {self._key}",
                (model_id, revision, suite.fingerprint),
            ).fetchall()
        states = {row["case_id"]: row["state"] for row in rows}
        counts = Counter(states.values())
        measurements = {}
        terminal = {"scored", "abstained", "candidate_error", "grader_error"}
        if not rows:
            status = "unregistered"
        elif all(state in terminal for state in counts):
            status = "complete" if counts["scored"] == len(rows) else "partial"
            groups = defaultdict(list)
            for row in rows:
                groups[row["task"]].append(row)
            for task, group in groups.items():
                if all(row["state"] == "scored" for row in group):
                    measurements[task] = Measurement(
                        math.fsum(row["score"] for row in group) / len(group),
                        len(group), suite.fingerprint, _p95([row["ttft"] for row in group]),
                        _p95([row["duration"] for row in group]),
                        (sum(row["reasoning_tokens"] for row in group) / len(group)
                         if all(row["reasoning_tokens"] is not None for row in group) else None),
                    )
        elif any(state.endswith(("_price", "_budget")) for state in counts):
            status = "blocked"
        else:
            status = "pending"
        return RegistrationReport(status, sum(row["spent"] for row in rows),
                                  sum(row["reserved"] for row in rows),
                                  MappingProxyType(states), MappingProxyType(measurements))

    def _reserve(self, key, stage, bound, budget):
        ready = {stage + suffix for suffix in ("_ready", "_budget", "_price")}
        with self._connection(write=True) as db:
            row = db.execute(f"SELECT state FROM evaluation_cases WHERE {self._case_key}", key).fetchone()
            if row["state"] not in ready:
                return False
            total = sum(
                row[0] for row in db.execute(
                    f"SELECT spent+reserved FROM evaluation_cases WHERE {self._key}", key[:3]
                )
            )
            if bound is None:
                state = stage + "_price"
            elif bound > max(0, budget - total):
                state = stage + "_budget"
            else:
                state = stage + "_running"
            claimed = state.endswith("_running")
            db.execute(f"UPDATE evaluation_cases SET state=?, reserved=reserved+? WHERE {self._case_key}",
                       (state, bound if claimed else 0, *key))
            return claimed

    def _finish(self, key, state, bound, *, cost=None, output=None, score=None, ttft=None, duration=None, tokens=None):
        with self._connection(write=True) as db:
            # Release only this call's bound when its adapter reports usage.
            db.execute(f"""
                UPDATE evaluation_cases SET state=?, spent=spent+COALESCE(?,0),
                    reserved=reserved-?,
                    output=?, score=?, ttft=COALESCE(?,ttft), duration=COALESCE(?,duration),
                    reasoning_tokens=COALESCE(?,reasoning_tokens)
                WHERE {self._case_key}
            """, (state, cost, bound if cost is not None else 0, output, score, ttft, duration, tokens, *key))

    async def register(
        self, model_id: str, revision: str, suite: EvaluationSuite,
        runner: Callable, grader: Callable, *, budget_microusd: int,
        candidate_bound: int | None | Callable, grader_bound: int | None | Callable,
        replay_safe: bool = False,
    ) -> RegistrationReport:
        """Evaluate missing work. Each bound is a fixed upper cost in micro-USD,
        None for unknown, or a pure sync callable accepting its adapter's inputs.
        Omitted usage retains the declared bound as reserved. Reported spend above
        the bound is debited in full and invalidates that case.
        """
        if replay_safe is not True:
            raise ValueError("registration requires a replay-safe suite, runner and grader")
        _identifier(model_id, "model ID")
        _identifier(revision, "candidate revision")
        _money(budget_microusd)
        for bound in (candidate_bound, grader_bound):
            if bound is not None and not callable(bound):
                _money(bound)
        key = (model_id, revision, suite.fingerprint)
        with self._connection(write=True) as db:
            db.executemany(
                "INSERT INTO evaluation_cases (model,revision,suite,case_id,task)"
                " VALUES (?,?,?,?,?) ON CONFLICT(model,revision,suite,case_id) DO NOTHING",
                [(*key, case.case_id, case.task) for case in suite.cases],
            )
        for case in suite.cases:
            case_key = (*key, case.case_id)
            for stage, fn, bound in (("candidate", runner, candidate_bound),
                                     ("grader", grader, grader_bound)):
                with self._connection() as db:
                    row = db.execute(f"SELECT state,output FROM evaluation_cases WHERE {self._case_key}",
                                     case_key).fetchone()
                if row["state"] not in {stage + suffix for suffix in ("_ready", "_budget", "_price")}:
                    continue
                args = (model_id, revision, case) if stage == "candidate" else (case, row["output"])
                limit = bound(*args) if callable(bound) else bound
                if limit is not None:
                    _money(limit)
                if not self._reserve(case_key, stage, limit, budget_microusd):
                    continue
                known_cost = None
                try:
                    started = time.monotonic()
                    result = await _invoke(fn, *args)
                    expected = CandidateOutput if stage == "candidate" else Grade
                    if not isinstance(result, expected):
                        raise ValueError("invalid adapter result")
                    cost = result.cost_microusd
                    if cost is not None:
                        _money(cost)
                        known_cost = cost
                        if cost > limit:
                            raise ValueError("adapter exceeded declared bound")
                    if stage == "candidate":
                        if not isinstance(result.text, str):
                            raise ValueError("invalid candidate output")
                        if result.reasoning_tokens is not None and (
                            type(result.reasoning_tokens) is not int or result.reasoning_tokens < 0
                        ):
                            raise ValueError("invalid reported reasoning tokens")
                        duration = result.duration_ms
                        if duration is None:
                            duration = (time.monotonic() - started) * 1000
                        if not _finite(duration) or duration < 0:
                            raise ValueError("invalid duration")
                        ttft = result.ttft_ms
                        if ttft is not None and (not _finite(ttft) or not 0 <= ttft <= duration):
                            raise ValueError("invalid TTFT")
                        self._finish(case_key, "grader_ready", limit, cost=cost, output=result.text,
                                     ttft=ttft, duration=duration, tokens=result.reasoning_tokens)
                    elif result.score is None:
                        self._finish(case_key, "abstained", limit, cost=cost)
                    else:
                        if not _finite(result.score) or not suite.score_min <= result.score <= suite.score_max:
                            raise ValueError("invalid grade")
                        normalized = (result.score - suite.score_min) / (suite.score_max - suite.score_min)
                        self._finish(case_key, "scored", limit, cost=cost, score=normalized)
                except asyncio.CancelledError:
                    self._finish(case_key, stage + "_error", limit, cost=known_cost)
                    raise
                except Exception:
                    self._finish(case_key, stage + "_error", limit, cost=known_cost)
        return self.report(model_id, revision, suite)
