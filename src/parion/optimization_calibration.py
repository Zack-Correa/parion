"""Bounded, host-executed calibration with durable receipts and at-most-once claims."""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import astuple, dataclass, field, replace
from types import MappingProxyType

from .budget import BudgetBalance, SessionBudgetLedger, TurnConflict, _ledger_call
from .optimization_policy import Outcome, Workload
from .profiles import ModelProfile, integer, label, number
from .registry import _entry, outcome_identity, pricing_identity
from .routing import PolicyUnsatisfied


@dataclass(frozen=True)
class CalibrationReceipt:
    """Provider result, actual charge, and host elapsed time through execution, excluding grading."""

    value: object
    cost_microusd: int | None
    elapsed_ms: float
    reasoning_tokens: int | None = None
    cached_input_tokens: int | None = None
    response_reused: bool | None = None
    effective_reasoning: str | int | None = None


Pair = tuple[str, str]


@dataclass(frozen=True)
class CalibrationDispatch:
    """One committed provider handoff. Provider telemetry is unknown until reported."""

    sequence: int
    turn_id: str
    case_id: str
    config_id: str
    requested_reasoning_key: str | None
    requested_reasoning: str | int | None
    effective_reasoning: str | int | None
    cached_input_tokens: int | None
    response_reused: bool | None


@dataclass(frozen=True)
class CalibrationResult:
    """Observations and skips by (case ID, profile ID), plus session-wide accounting."""

    observations: Mapping[Pair, Outcome]
    skipped: Mapping[Pair, str]
    turn_ids: Mapping[Pair, str]
    balance: BudgetBalance
    order_seed: int = 0
    dispatches: tuple[CalibrationDispatch, ...] = ()

    @property
    def dispatch_order(self) -> tuple[Pair, ...]:
        return tuple((row.case_id, row.config_id) for row in self.dispatches)

    def __post_init__(self):
        for field in ("observations", "skipped", "turn_ids"):
            object.__setattr__(self, field, MappingProxyType(dict(getattr(self, field))))


@dataclass(frozen=True)
class CalibrationQuote:
    """Exposure for prospective work. An unbounded pair has unknown maximum cost."""

    missing_pairs: int
    quoted_pairs: int
    unbounded_pairs: int
    bounded_exposure_microusd: int
    max_exposure_microusd: int | None
    available_microusd: int | None
    unsafe_pairs: int = 0
    historical_comparison: dict | None = field(default=None, compare=False, hash=False, repr=False)


def _turn_id(session_id, rubric, case, profile_identity, configuration_scope) -> str:
    embedding = astuple(case.embedding) if case.embedding else None
    identity = [session_id, rubric, case.case_id, case.workflow, embedding, profile_identity, configuration_scope]
    raw = json.dumps(identity, separators=(",", ":"), allow_nan=False).encode()
    return "calibration." + hashlib.sha256(raw).hexdigest()


class _Journal:
    """Store grading results beside the accounting database, without provider content."""

    def __init__(self, ledger):
        self.ledger = ledger
        with ledger._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS calibration_grades (
                session_id TEXT NOT NULL, turn_id TEXT NOT NULL,
                status TEXT NOT NULL, accepted INTEGER, elapsed_ms REAL, reasoning_tokens INTEGER,
                PRIMARY KEY (session_id, turn_id))""")

            db.execute("""CREATE TABLE IF NOT EXISTS calibration_order (
                session_id TEXT NOT NULL, rubric TEXT NOT NULL, seed TEXT NOT NULL,
                PRIMARY KEY (session_id, rubric))""")
            db.execute("""CREATE TABLE IF NOT EXISTS calibration_dispatch (
                sequence INTEGER PRIMARY KEY, session_id TEXT NOT NULL, rubric TEXT NOT NULL,
                turn_id TEXT NOT NULL, case_id TEXT NOT NULL, config_id TEXT NOT NULL,
                tariff TEXT NOT NULL, requested_key TEXT, requested TEXT NOT NULL,
                effective TEXT, cached_input_tokens INTEGER, response_reused INTEGER,
                UNIQUE (session_id, turn_id))""")

    def register_seed(self, session, rubric, seed):
        with self.ledger._transaction() as db:
            # Bare integer seeds identify existing case-major journals. Encoding
            # the version here also makes older runners reject new schedules.
            contract = f"grid-v2:{seed}"
            db.execute("INSERT OR IGNORE INTO calibration_order VALUES (?,?,?)", (session, rubric, contract))
            prior = db.execute("SELECT seed FROM calibration_order WHERE session_id=? AND rubric=?",
                               (session, rubric)).fetchone()[0]
            if prior not in (str(seed), contract):
                raise ValueError("order seed differs from the durable calibration schedule")
            return prior == contract

    def claim(self, session, rubric, case, profile, turn, bound, tariff):
        native = profile.execution
        with self.ledger._transaction() as db:
            self.ledger._reserve(db, session, turn, bound, "dispatched")
            db.execute("""INSERT INTO calibration_dispatch
                         (session_id,rubric,turn_id,case_id,config_id,tariff,requested_key,requested)
                         VALUES (?,?,?,?,?,?,?,?)""",
                       (session, rubric, turn, case.case_id, profile.id, tariff,
                        native.effort_key if native else None,
                        json.dumps(native.effort_value if native else None)))

    def telemetry(self, session, turn, receipt):
        if receipt.cached_input_tokens is not None:
            integer(receipt.cached_input_tokens, "prompt cache read tokens")
        if receipt.response_reused is not None and type(receipt.response_reused) is not bool:
            raise ValueError("response_reused must be boolean or unknown")
        effective = receipt.effective_reasoning
        if effective is not None:
            if isinstance(effective, str):
                label(effective, "effective reasoning setting")
            else:
                integer(effective, "effective reasoning setting")
        with self.ledger._transaction() as db:
            db.execute("""UPDATE calibration_dispatch SET effective=?, cached_input_tokens=?, response_reused=?
                          WHERE session_id=? AND turn_id=?""",
                       (json.dumps(effective), receipt.cached_input_tokens, receipt.response_reused,
                        session, turn))

    def dispatches(self, session, rubric):
        with self.ledger._transaction(write=False) as db:
            rows = db.execute("""SELECT sequence,turn_id,case_id,config_id,requested_key,requested,
                                        effective,cached_input_tokens,response_reused
                                 FROM calibration_dispatch WHERE session_id=? AND rubric=?
                                 ORDER BY sequence""", (session, rubric))
            return tuple(CalibrationDispatch(seq, turn, case, config, key, json.loads(requested),
                                             json.loads(effective) if effective else None, cached,
                                             bool(reused) if reused is not None else None)
                         for seq, turn, case, config, key, requested, effective, cached, reused in rows)

    def history(self, session, turn=None):
        query = """SELECT b.turn_id, g.status, g.accepted, b.inference_cost, g.elapsed_ms,
                          g.reasoning_tokens, d.tariff
            FROM budget_turns b LEFT JOIN calibration_grades g USING (session_id, turn_id)
            LEFT JOIN calibration_dispatch d USING (session_id, turn_id)
            WHERE b.session_id=?"""
        params = (session,)
        if turn is not None:
            query += " AND b.turn_id=?"
            params += (turn,)
        with self.ledger._transaction(write=False) as db:
            return {key: (Outcome(bool(accepted), cost, elapsed, tokens)
                          if status == "graded" else status or "already_claimed", tariff)
                    for key, status, accepted, cost, elapsed, tokens, tariff in db.execute(query, params)}

    def record(self, session, turn, status, outcome=None):
        with self.ledger._transaction() as db:
            db.execute("INSERT INTO calibration_grades VALUES (?, ?, ?, ?, ?, ?)",
                       (session, turn, status, outcome.accepted if outcome else None,
                        outcome.elapsed_ms if outcome else None,
                        outcome.reasoning_tokens if outcome else None))


async def _evaluate(case, profile, bound, turn, execute, validate, ledger, session_id, journal):
    try:
        receipt = await execute(case, profile, bound, turn)
    except Exception:
        return "executor_failed"
    if not isinstance(receipt, CalibrationReceipt):
        return "invalid_receipt"

    cost = receipt.cost_microusd
    if cost is not None and (type(cost) is not int or cost < 0):
        return "invalid_receipt"
    # Record authoritative spend even if timing or grading is unusable.
    await _ledger_call(ledger.settle, session_id, turn, inference_cost=cost)
    try:
        await _ledger_call(journal.telemetry, session_id, turn, receipt)
        number(receipt.elapsed_ms, "calibration elapsed time")
        if receipt.reasoning_tokens is not None:
            integer(receipt.reasoning_tokens, "calibration reasoning tokens")
    except ValueError:
        return "invalid_receipt"
    try:
        start = time.perf_counter_ns()
        if inspect.iscoroutinefunction(validate):
            accepted = await validate(case, receipt.value)
        else:
            accepted = await asyncio.to_thread(validate, case, receipt.value)
            if inspect.isawaitable(accepted):
                accepted = await accepted
    except Exception:
        return "validator_failed"
    if type(accepted) is not bool:
        return "validator_failed"
    grading_ms = (time.perf_counter_ns() - start) / 1_000_000
    return Outcome(accepted, cost, receipt.elapsed_ms + grading_ms, receipt.reasoning_tokens)


def _restore(pair, value, observations, skipped):
    if isinstance(value, Outcome):
        observations[pair] = value
    else:
        skipped[pair] = value


async def _prepare(cases, candidates, known, ledger, session_id, rubric, upper_bound, configuration_scopes, pricing_scopes):
    label(session_id, "calibration session")
    label(rubric, "calibration rubric")
    cases, candidates = tuple(cases), tuple(candidates)
    if len({w.case_id for w in cases}) != len(cases):
        raise ValueError("duplicate calibration case ID")
    if len({p.id for p in candidates}) != len(candidates):
        raise ValueError("duplicate calibration profile ID")
    observations = dict(known)
    if not all(isinstance(row, Outcome) for row in observations.values()):
        raise ValueError("invalid imported outcome")
    identities = {p.id: outcome_identity(p) for p in candidates}
    tariffs = {p.id: pricing_identity(p) for p in candidates}
    for key, scope in (pricing_scopes or {}).items():
        label(scope, "pricing scope")
        if key not in tariffs:
            raise ValueError("pricing scope references an unknown configuration")
        tariffs[key] = hashlib.sha256(json.dumps([tariffs[key], scope]).encode()).hexdigest()
    scopes = dict(configuration_scopes or {})
    if scopes.keys() - identities.keys():
        raise ValueError("scope references an unknown configuration")
    for scope in scopes.values():
        label(scope, "configuration scope")
    turn_ids = {(w.case_id, p.id): _turn_id(session_id, rubric, w, identities[p.id], scopes.get(p.id))
                for w in cases for p in candidates}
    if observations.keys() - turn_ids.keys():
        raise ValueError("imported outcome references an unknown case or profile")
    journal = await _ledger_call(_Journal, ledger)
    history = await _ledger_call(journal.history, session_id)
    # Pre-order-journal databases used a different, non-reversible identity.
    # An unmatched historical claim can be a billed execution of any new pair.
    legacy = {key for key, (_, tariff) in history.items()
              if key.startswith("calibration.") and tariff is None}
    if legacy:
        for profile in candidates:
            entry = _entry(profile)
            old_profile = hashlib.sha256(entry.encode()).hexdigest()
            old_scope = scopes.get(profile.id)
            if old_scope == identities[profile.id]:
                # The previous optimizer facade used this canonical profile as its scope.
                compact = json.dumps(json.loads(entry), sort_keys=True, separators=(",", ":"))
                old_scope = hashlib.sha256(compact.encode()).hexdigest()
            for case in cases:
                old_turn = _turn_id(session_id, rubric, case, old_profile, old_scope)
                if old_turn in legacy:
                    turn_ids[case.case_id, profile.id] = old_turn
                    legacy.remove(old_turn)
    skipped = {}

    # Validate every outstanding quote before making the first billable call.
    pending = []
    for case in cases:
        for profile in candidates:
            pair = (case.case_id, profile.id)
            turn = turn_ids[pair]
            previous, tariff = history.get(turn, (None, None))
            if isinstance(previous, Outcome) and tariff != tariffs[profile.id]:
                previous = replace(previous, cost_microusd=None)
                if pair in observations:
                    observations[pair] = replace(observations[pair], cost_microusd=None)
            if pair in observations:
                imported = observations[pair]
                if isinstance(previous, Outcome) and (
                    replace(imported, cost_microusd=None) != replace(previous, cost_microusd=None)
                    or (imported.cost_microusd is not None and previous.cost_microusd is not None
                        and imported.cost_microusd != previous.cost_microusd)
                ):
                    raise ValueError("imported outcome conflicts with the durable calibration grade")
                if (isinstance(previous, Outcome) and imported.cost_microusd is None and
                        previous.cost_microusd is not None and
                        imported == replace(previous, cost_microusd=None)):
                    observations[pair] = previous
                continue
            if previous is not None:
                _restore(pair, previous, observations, skipped)
                continue
            if legacy:
                skipped[pair] = "legacy_claims_require_review"
                continue
            if not case.replay_safe:
                skipped[pair] = "unsafe_to_repeat"
                continue
            bound = upper_bound(case, profile)
            if bound is None:
                skipped[pair] = "unbounded"
                continue
            integer(bound, "calibration upper bound")
            pending.append((case, profile, pair, turn, bound))

    return journal, turn_ids, observations, skipped, pending, tariffs


async def quote_calibration(
    cases: Iterable[Workload],
    candidates: Iterable[ModelProfile],
    *,
    known: Mapping[Pair, Outcome],
    ledger: SessionBudgetLedger,
    session_id: str,
    rubric: str,
    upper_bound: Callable[[Workload, ModelProfile], int | None],
    configuration_scopes: Mapping[str, str] | None = None,
    pricing_scopes: Mapping[str, str] | None = None,
) -> CalibrationQuote:
    """Quote additional work after imported grades and durable claims; no provider calls.

    No session or funds are reserved. The available balance is a snapshot and may
    change before execution. An existing claim is excluded even if the worker
    never saved its grade. The session ledger retains that claim's liability.
    """
    _, _, _, skipped, pending, _ = await _prepare(
        cases, candidates, known, ledger, session_id, rubric, upper_bound, configuration_scopes, pricing_scopes)
    try:
        available = (await _ledger_call(ledger.balance, session_id)).available
    except KeyError:
        available = None
    unbounded = sum(reason == "unbounded" for reason in skipped.values())
    bounded = sum(bound for _, _, _, _, bound in pending)
    return CalibrationQuote(len(pending) + unbounded, len(pending), unbounded,
                            bounded, None if unbounded else bounded, available,
                            sum(reason == "unsafe_to_repeat" for reason in skipped.values()))


async def run_calibration(
    cases: Iterable[Workload],
    candidates: Iterable[ModelProfile],
    *,
    known: Mapping[Pair, Outcome],
    ledger: SessionBudgetLedger,
    session_id: str,
    budget_microusd: int,
    order_seed: int = 0,
    rubric: str,
    upper_bound: Callable[[Workload, ModelProfile], int | None],
    configuration_scopes: Mapping[str, str] | None = None,
    pricing_scopes: Mapping[str, str] | None = None,
    execute: Callable[[Workload, ModelProfile, int, str], Awaitable[CalibrationReceipt]],
    validate: Callable[[Workload, object], bool | Awaitable[bool]],
) -> CalibrationResult:
    """Fill missing case/configuration observations within one durable session ceiling.

    `upper_bound(case, profile)` is a local, synchronous quote in integer micro-USD.
    None skips the pair. The async host `execute(case, profile, bound, turn_id)`
    must enforce that upper bound across the complete configuration and return
    a CalibrationReceipt for the entire execution. The runner invokes execute
    once per claim. Use the turn ID (and attempt number for a recovery path)
    as a provider idempotency key where supported. `validate(case, receipt.value)` is a
    local grader returning a boolean, optionally awaitable. Observed elapsed time
    sums host-reported execution time and the measured local grading duration.

    Mark each isolated, read-only or synthetic fixture replay_safe=True. This
    authorizes replay of the whole execution and grader. For operations with
    external effects the host must first isolate them or guarantee idempotency
    and obtain explicit authorization. Unattested cases are skipped.
    Reuse the ledger file, session ID, order seed and rubric version to resume. The rubric
    namespace must identify the corpus, prompt template, and grading conditions.
    Version additional per-profile host behavior in configuration_scopes, such as
    a whole validated retry policy. Use pricing_scopes for host-specific tariffs,
    including prices for all legs of composite policies. Historical costs from
    incompatible tariffs stay in the ledger and are excluded from estimates.
    Imported observations must match the declared conditions.
    Cancellation, process death, and unknown charges retain the claim for reconciliation
    via ledger.settle. A claimed pair without a saved grade is never dispatched
    again within the session. The result contains no prompts or model responses.
    """
    integer(order_seed, "calibration order seed")
    await _ledger_call(ledger.create_session, session_id, budget_microusd)
    journal, turn_ids, observations, skipped, pending, tariffs = await _prepare(
        cases, candidates, known, ledger, session_id, rubric, upper_bound, configuration_scopes, pricing_scopes)
    grid_order = await _ledger_call(journal.register_seed, session_id, rubric, order_seed)
    # Rank each pair independently so filtering or resuming preserves relative order.
    def order(item):
        case, profile = item[:2]
        key = json.dumps([order_seed, case.case_id, profile.id], separators=(",", ":")).encode()
        return ("" if grid_order else case.case_id, hashlib.sha256(key).digest(), case.case_id, profile.id)

    for case, profile, pair, turn, bound in sorted(pending, key=order):
        try:
            await _ledger_call(journal.claim, session_id, rubric, case, profile, turn, bound, tariffs[profile.id])
        except TurnConflict:
            prior, tariff = (await _ledger_call(journal.history, session_id, turn))[turn]
            if isinstance(prior, Outcome) and tariff != tariffs[profile.id]:
                prior = replace(prior, cost_microusd=None)
            _restore(pair, prior, observations, skipped)
            continue
        except PolicyUnsatisfied:
            skipped[pair] = "budget"
            continue
        result = await _evaluate(case, profile, bound, turn, execute, validate, ledger, session_id, journal)
        if isinstance(result, Outcome):
            await _ledger_call(journal.record, session_id, turn, "graded", result)
        else:
            await _ledger_call(journal.record, session_id, turn, result)
        _restore(pair, result, observations, skipped)
    dispatches = await _ledger_call(journal.dispatches, session_id, rubric)
    return CalibrationResult(observations, skipped, turn_ids, await _ledger_call(ledger.balance, session_id),
                             order_seed, dispatches)
