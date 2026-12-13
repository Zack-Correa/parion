"""Local catalog storage. Serving requests uses an in-memory Catalog snapshot."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .evaluation import EvaluationSuite, Evaluator, RegistrationReport
from .profiles import Catalog, Measurement, ModelProfile, _read_profile


@dataclass(frozen=True)
class RegistrationEvaluation:
    suite: EvaluationSuite
    runner: Callable
    grader: Callable
    budget_microusd: int
    candidate_bound: int | None | Callable
    grader_bound: int | None | Callable
    replay_safe: bool = False


def _entry(profile):
    data = {f.name: getattr(profile, f.name) for f in fields(profile) if f.init}
    # Preserve the serialized bytes of revisions created before optional prices existed.
    for name in ("max_input_price", "cache_read_price", "execution"):
        if data[name] is None:
            del data[name]
    data["capabilities"] = sorted(profile.capabilities)
    data["strengths"] = dict(profile.strengths)
    if profile.execution is not None:
        data["execution"] = asdict(profile.execution)
        if not profile.execution.generation_parameters:
            del data["execution"]["generation_parameters"]
    data["measurements"] = {k: asdict(v) for k, v in profile.measurements.items()}
    for metric in data["measurements"].values():
        if metric["mean_reasoning_tokens"] is None:
            del metric["mean_reasoning_tokens"]
        if metric["penalized_mean_ms"] is None:
            del metric["penalized_mean_ms"], metric["penalty_deadline_ms"]
    return json.dumps(data, sort_keys=True, allow_nan=False)


def _fingerprint(kind, fields):
    payload = json.dumps([2, kind, fields], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


_PRICE_FIELDS = ("input_price", "output_price", "cache_read_price", "max_input_price")


def outcome_identity(profile):
    """Fingerprint the declared deployment revision, settings, capabilities and envelopes."""
    data = json.loads(_entry(profile))
    return _fingerprint("execution", {k: v for k, v in data.items()
                        if k not in (*_PRICE_FIELDS, "description", "strengths", "measurements")})


def pricing_identity(profile):
    return _fingerprint("tariff", [getattr(profile, k) for k in _PRICE_FIELDS])


def _measurements(report, existing):
    result = {}
    for task, m in report.measurements.items():
        prior = existing.get(task)
        compatible = (prior is not None and prior.suite == m.fingerprint and prior.samples == m.samples)
        values = asdict(prior) if compatible else {}
        values.update(suite=m.fingerprint, quality=m.score, samples=m.samples)
        for name, value in (("total_ms", m.p95_duration_ms), ("first_token_ms", m.p95_ttft_ms),
                            ("mean_reasoning_tokens", getattr(m, "mean_reasoning_tokens", None)),
                            ("penalized_mean_ms", getattr(m, "penalized_mean_ms", None)),
                            ("penalty_deadline_ms", getattr(m, "penalty_deadline_ms", None))):
            if value is not None:
                values[name] = value
        result[task] = Measurement(**values)
    return result


class Registry:
    """Register immutable revisions. The newest registered revision per ID is active."""

    def __init__(self, path: str | Path, *, evaluation: RegistrationEvaluation | None = None):
        if str(path) in {"", ":memory:"}:
            raise ValueError("registry requires a local database path")
        self.path = str(path)
        self.evaluation = evaluation
        self._evaluator = Evaluator(path) if evaluation is not None else None
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS catalog_revisions (
                seq INTEGER PRIMARY KEY, id TEXT NOT NULL, revision TEXT NOT NULL,
                profile TEXT NOT NULL, suite TEXT, measured TEXT NOT NULL DEFAULT '{}',
                UNIQUE(id, revision))""")
            db.execute("""CREATE TABLE IF NOT EXISTS decommissioned_revisions (
                seq INTEGER PRIMARY KEY REFERENCES catalog_revisions(seq))""")

            db.execute("""CREATE TABLE IF NOT EXISTS revision_activations (
                event INTEGER PRIMARY KEY, model TEXT NOT NULL, latest_seq INTEGER NOT NULL,
                selected_seq INTEGER NOT NULL, qualification TEXT NOT NULL, reason TEXT NOT NULL,
                recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")

    def reactivate(self, model_id, revision, *, authorized, available, qualified_identity,
                   qualification, reason):
        """Record an explicit host-attested rollback for the current generation of the catalog."""
        if authorized is not True or available is not True or not all(
            isinstance(s, str) and s.strip() for s in (reason, qualification)
        ):
            raise ValueError("rollback requires authorization, availability, qualification and reason")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT seq,profile FROM catalog_revisions WHERE id=? AND revision=?",
                             (model_id, revision)).fetchone()
            if row is None:
                raise KeyError((model_id, revision))
            if outcome_identity(_read_profile(json.loads(row[1]))) != qualified_identity:
                raise ValueError("qualification refers to different execution settings")
            latest = db.execute("SELECT MAX(seq) FROM catalog_revisions WHERE id=?", (model_id,)).fetchone()[0]
            db.execute("DELETE FROM decommissioned_revisions WHERE seq=?", (row[0],))
            db.execute("""INSERT INTO revision_activations(model, latest_seq, selected_seq,
                          qualification, reason) VALUES(?,?,?,?,?)""",
                       (model_id, latest, row[0], qualification, reason))

    async def register(self, profile: ModelProfile) -> RegistrationReport | None:
        config = self.evaluation
        suite = config.suite.fingerprint if config else None
        raw = _entry(profile)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""INSERT INTO catalog_revisions(id, revision, profile, suite)
                          VALUES(?, ?, ?, ?) ON CONFLICT(id, revision) DO NOTHING""",
                       (profile.id, profile.revision, raw, suite))
            stored, original_suite = db.execute(
                "SELECT profile, suite FROM catalog_revisions WHERE id=? AND revision=?",
                (profile.id, profile.revision)).fetchone()
            if raw != stored:
                raise ValueError("changed profile for an existing immutable revision")
        if config is None or original_suite != suite:
            return None
        report = await self._evaluator.register(
            profile.id, profile.revision, config.suite, config.runner, config.grader,
            budget_microusd=config.budget_microusd, candidate_bound=config.candidate_bound,
            grader_bound=config.grader_bound, replay_safe=config.replay_safe)
        if report.measurements:
            measured = {task: asdict(m) for task, m in _measurements(report, profile.measurements).items()}
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("UPDATE catalog_revisions SET measured=? WHERE id=? AND revision=?",
                           (json.dumps(measured), profile.id, profile.revision))
        return report

    def decommission(self, model_id: str, revision: str) -> None:
        """Remove a revision from future snapshots, including session continuations."""
        with closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute("SELECT seq FROM catalog_revisions WHERE id=? AND revision=?",
                             (model_id, revision)).fetchone()
            if row is None:
                raise KeyError((model_id, revision))
            db.execute("INSERT OR IGNORE INTO decommissioned_revisions(seq) VALUES (?)", row)

    def catalog(self) -> Catalog:
        """Load active models and still-served revisions in one consistent snapshot."""
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""SELECT r.profile, r.measured, r.seq = COALESCE(
                (SELECT a.selected_seq FROM revision_activations a WHERE a.model=r.id
                 AND a.latest_seq=v.latest ORDER BY a.event DESC LIMIT 1), v.latest)
                FROM catalog_revisions r
                JOIN (SELECT id, MIN(seq) AS first, MAX(seq) AS latest
                      FROM catalog_revisions GROUP BY id) v ON r.id=v.id
                LEFT JOIN decommissioned_revisions d ON r.seq=d.seq
                WHERE d.seq IS NULL ORDER BY v.first, r.seq""").fetchall()
        active, retained = [], []
        for profile, measured, latest in rows:
            data = json.loads(profile)
            data["measurements"].update(json.loads(measured))
            (active if latest else retained).append(_read_profile(data))
        return Catalog(active, retained=retained)
