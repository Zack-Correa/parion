"""Durable host-owned session budgets. All amounts are integer micro-USD."""
from __future__ import annotations

import asyncio
import inspect
import sqlite3
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

from .profiles import integer, label
from .routing import (RoutingSession, Judgment, Policy, PolicyUnsatisfied, Request,
                      Router, TurnDecision, _cost, _eligible)


@dataclass(frozen=True)
class BudgetBalance:
    limit: int
    spent: int
    reserved: int

    @property
    def available(self) -> int:
        return self.limit - self.spent - self.reserved


class TurnConflict(ValueError):
    """Turn ID already used or accounting operation incompatible with its state."""


class SessionBudgetLedger:
    """A local WAL database shared by workers on one machine.

    Keep the database and its -wal/-shm files on a filesystem with SQLite
    locking and shared memory. Network filesystems and multi-host writers
    require a different ledger. Amounts are integer micro-USD.
    """

    def __init__(self, path: str | Path, *, busy_timeout_ms: int = 5000):
        if str(path) in {"", ":memory:"}:
            raise ValueError("session budgets require a persistent database path")
        self.path = str(path)
        integer(busy_timeout_ms, "SQLite busy timeout")
        if busy_timeout_ms > 60000:
            raise ValueError("SQLite busy timeout exceeds 60 seconds")
        self.busy_timeout_ms = busy_timeout_ms
        self._initialize_wal()
        with self._transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS session_budgets (
                session_id TEXT PRIMARY KEY, ceiling INTEGER NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS budget_turns (
                session_id TEXT NOT NULL REFERENCES session_budgets(session_id),
                turn_id TEXT NOT NULL, state TEXT NOT NULL,
                routing_hold INTEGER NOT NULL, classifier_bound INTEGER, classifier_cost INTEGER,
                inference_bound INTEGER, inference_cost INTEGER,
                PRIMARY KEY (session_id, turn_id))""")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=self.busy_timeout_ms / 1000)
        db.row_factory = sqlite3.Row
        return db

    def _initialize_wal(self):
        # Two processes may both be bootstrapping a new database. SQLite can
        # return BUSY immediately for a journal-mode lock upgrade.
        deadline = time.monotonic() + self.busy_timeout_ms / 1000
        with closing(self._connect()) as db:
            while True:
                try:
                    if db.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
                        return
                    if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                        raise ValueError("the session budget ledger requires local SQLite WAL support")
                    return
                except sqlite3.OperationalError as exc:
                    if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY or time.monotonic() >= deadline:
                        raise
                    time.sleep(min(0.01, max(0, deadline - time.monotonic())))

    @contextmanager
    def _transaction(self, *, write=True):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db

    def create_session(self, session_id: str, limit_microusd: int) -> None:
        """Idempotently create a session with an immutable ceiling."""
        label(session_id, "budget session ID")
        integer(limit_microusd, "session budget")
        with self._transaction() as db:
            db.execute("INSERT OR IGNORE INTO session_budgets VALUES (?, ?)",
                       (session_id, limit_microusd))
            if self._limit(db, session_id) != limit_microusd:
                raise ValueError("session already exists with a different budget")

    @staticmethod
    def _limit(db, session_id):
        row = db.execute("SELECT ceiling FROM session_budgets WHERE session_id = ?",
                         (session_id,)).fetchone()
        if row is None:
            raise KeyError("unknown budget session")
        return row[0]

    def _balance(self, db, session_id):
        ceiling = self._limit(db, session_id)
        spent, committed = db.execute("""
            SELECT COALESCE(SUM(COALESCE(classifier_cost, 0) + COALESCE(inference_cost, 0)), 0),
                   COALESCE(SUM(MAX(routing_hold, COALESCE(classifier_cost, classifier_bound, 0)
                                                + COALESCE(inference_cost, inference_bound, 0))), 0)
              FROM budget_turns WHERE session_id = ?""", (session_id,)).fetchone()
        return BudgetBalance(ceiling, spent, committed - spent)

    def balance(self, session_id: str) -> BudgetBalance:
        with self._transaction(write=False) as db:
            return self._balance(db, session_id)

    def unresolved_turns(self, session_id: str) -> tuple[tuple[str, str], ...]:
        """List holds and unknown billable components for host reconciliation.

        A returned ID is a lookup key, never proof that the provider billed zero.
        Use release only for verified pre-dispatch abandonment and settle only
        with authoritative usage. Duplicate receipt settlement is idempotent.
        """
        with self._transaction(write=False) as db:
            self._limit(db, session_id)
            rows = db.execute("""SELECT turn_id, state FROM budget_turns
                WHERE session_id=? AND (state IN ('routing','ready')
                    OR (classifier_bound IS NOT NULL AND classifier_cost IS NULL)
                    OR (state='dispatched' AND inference_cost IS NULL))
                ORDER BY turn_id""", (session_id,))
            return tuple((r["turn_id"], r["state"]) for r in rows)

    def overages(self, session_id: str) -> tuple[tuple[str, str, int, int], ...]:
        """Return durable (attempt, component, reserved bound, actual charge) overruns."""
        with self._transaction(write=False) as db:
            self._limit(db, session_id)
            return tuple(tuple(row) for row in db.execute("""
                SELECT turn_id, 'classifier' AS component, classifier_bound, classifier_cost
                  FROM budget_turns WHERE session_id=? AND classifier_cost > classifier_bound
                UNION ALL
                SELECT turn_id, 'inference', inference_bound, inference_cost
                  FROM budget_turns WHERE session_id=? AND inference_cost > inference_bound
                ORDER BY turn_id, component""", (session_id, session_id)))

    def _spendable(self, db, session_id):
        # An exceeded quote invalidates this session's financial authorization.
        if db.execute("""SELECT 1 FROM budget_turns WHERE session_id=? AND
                         (classifier_cost > classifier_bound OR inference_cost > inference_bound)
                         LIMIT 1""", (session_id,)).fetchone():
            raise PolicyUnsatisfied("session budget frozen after a provider exceeded its bound")
        return self._balance(db, session_id).available

    def _admit(self, key, maximum):
        label(key[1], "turn ID")
        with self._transaction() as db:
            available = self._spendable(db, key[0])
            if available < 0:
                raise PolicyUnsatisfied("session budget overdrawn")
            hold = min(available, maximum)
            try:
                db.execute("""INSERT INTO budget_turns
                           (session_id, turn_id, state, routing_hold) VALUES (?, ?, 'routing', ?)""",
                           (*key, hold))
            except sqlite3.IntegrityError as err:
                raise TurnConflict("turn ID already used") from err
            return hold

    @staticmethod
    def _turn(db, key):
        row = db.execute("SELECT * FROM budget_turns WHERE session_id = ? AND turn_id = ?",
                         key).fetchone()
        if row is None:
            raise KeyError("unknown budget turn")
        return row

    def _start_classifier(self, key, bound):
        with self._transaction() as db:
            row = self._turn(db, key)
            if row["state"] != "routing" or row["classifier_bound"] is not None:
                raise TurnConflict("turn cannot start a classifier")
            self._spendable(db, key[0])
            if bound is None or bound > row["routing_hold"]:
                raise PolicyUnsatisfied("classifier exceeds reservation")
            db.execute("""UPDATE budget_turns SET classifier_bound = ?
                          WHERE session_id = ? AND turn_id = ?""", (bound, *key))

    def _publish(self, key, inference_bound):
        with self._transaction() as db:
            row = self._turn(db, key)
            if row["state"] != "routing":
                raise TurnConflict("turn no longer open for routing")
            classifier_charge = row["classifier_cost"]
            if classifier_charge is None:
                classifier_charge = row["classifier_bound"] or 0
            if inference_bound is None or classifier_charge + inference_bound > row["routing_hold"]:
                raise PolicyUnsatisfied("selected route exceeds reservation")
            db.execute("""UPDATE budget_turns SET state = 'ready', routing_hold = 0,
                          inference_bound = ? WHERE session_id = ? AND turn_id = ?""",
                       (inference_bound, *key))

    def begin_dispatch(self, session_id: str, turn_id: str) -> None:
        """Atomically claim a published decision before sending it to the provider."""
        with self._transaction() as db:
            if self._spendable(db, session_id) < 0:
                raise PolicyUnsatisfied("session budget overdrawn before dispatch")
            changed = db.execute("""UPDATE budget_turns SET state = 'dispatched'
                                 WHERE session_id = ? AND turn_id = ? AND state = 'ready'""",
                                 (session_id, turn_id)).rowcount
            if not changed:
                raise TurnConflict("turn is not ready for dispatch")

    def reserve_dispatch(self, session_id: str, turn_id: str, bound_microusd: int) -> None:
        """Claim a host-selected inference directly, reserving its full upper bound.

        The check and claim are one transaction across workers. An insufficient
        balance leaves the turn available for a future attempt. A successful
        claim can only be settled, including after a worker crashes.
        """
        with self._transaction() as db:
            self._reserve(db, session_id, turn_id, bound_microusd, "dispatched")

    def reserve(self, session_id: str, turn_id: str, bound_microusd: int) -> None:
        """Hold funds for an attempt. Only begin_dispatch makes it potentially billable."""
        with self._transaction() as db:
            self._reserve(db, session_id, turn_id, bound_microusd, "ready")

    def _reserve(self, db, session_id, turn_id, bound, state):
        label(turn_id, "turn ID")
        integer(bound, "inference bound")
        key = (session_id, turn_id)
        if db.execute("SELECT 1 FROM budget_turns WHERE session_id=? AND turn_id=?",
                      key).fetchone():
            raise TurnConflict("turn ID already used")
        if self._spendable(db, session_id) < bound:
            raise PolicyUnsatisfied("inference bound exceeds available session budget")
        db.execute("""INSERT INTO budget_turns
            (session_id, turn_id, state, routing_hold, inference_bound)
            VALUES (?, ?, ?, 0, ?)""", (*key, state, bound))

    def release(self, session_id: str, turn_id: str) -> None:
        """Abandon a turn before dispatch. Any classifier liability is preserved."""
        key = (session_id, turn_id)
        with self._transaction() as db:
            state = self._turn(db, key)["state"]
            if state == "dispatched":
                raise TurnConflict("cannot release a dispatched turn")
            db.execute("""UPDATE budget_turns SET state = 'released', routing_hold = 0,
                          inference_bound = NULL WHERE session_id = ? AND turn_id = ?""", key)

    def settle(self, session_id: str, turn_id: str, *, inference_cost: int | None = None,
               classifier_cost: int | None = None) -> None:
        """Record known actuals once per component. Unknown charges keep their bounds.

        Repeating identical reports is safe. Report actual overages to expose an overdrawn
        session if a provider exceeds its declared bound.
        """
        key = (session_id, turn_id)
        with self._transaction() as db:
            row = self._turn(db, key)
            for name, amount in (("classifier", classifier_cost), ("inference", inference_cost)):
                if amount is None:
                    continue
                integer(amount, name + " cost")
                if row[name + "_bound"] is None or (name == "inference" and row["state"] != "dispatched"):
                    raise TurnConflict("no billable " + name + " call")
                if row[name + "_cost"] not in (None, amount):
                    raise TurnConflict("conflicting " + name + " cost")
            db.execute("""UPDATE budget_turns SET classifier_cost = COALESCE(classifier_cost, ?),
                          inference_cost = COALESCE(inference_cost, ?)
                          WHERE session_id = ? AND turn_id = ?""", (classifier_cost, inference_cost, *key))


class _AffordableRouter(Router):
    """Apply the cost constraint while preserving default (non-policy) task ranking."""

    def _choose(self, models, task, req, policy, source, suggestion=None, charge=0, elapsed=0, *, pinned=None):
        affordable = tuple(m for m in models if
                           (bound := _cost(m, req.input_tokens, req.max_output_tokens, upper_bound=True)) is not None
                           and bound + charge <= policy.max_cost)
        if not affordable or (pinned is not None and pinned not in affordable):
            raise PolicyUnsatisfied(f"no affordable route for {task}")
        if suggestion not in {m.id for m in affordable}:
            suggestion = None
        return super()._choose(affordable, task, req, None, source, suggestion, pinned=pinned)


async def _ledger_call(operation, *args, on_cancel=None, **kwargs):
    """Finish an in-flight transaction before cancellation cleanup can release its hold."""
    pending = asyncio.create_task(asyncio.to_thread(operation, *args, **kwargs))
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        async def finish_transaction():
            # Run cleanup only if this caller's transaction actually succeeded.
            await pending
            if on_cancel is not None:
                await asyncio.to_thread(on_cancel)

        cleanup = asyncio.create_task(finish_transaction())
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                continue
        cleanup.result()
        raise


class BudgetedRouter:
    """Reserve classification and inference against one budget for parent and delegated turns."""

    def __init__(self, router: Router, ledger: SessionBudgetLedger):
        self.router = router
        self.ledger = ledger

    async def select_turn(self, request: Request, policy: Policy | None = None, *, session_id: str,
                          turn_id: str, session: RoutingSession | None = None,
                          subtask: bool = False, adaptive: bool = False,
                          cache_warm: bool = False) -> TurnDecision:
        """Publish a route. The host must claim dispatch, enforce bounds, and report usage."""
        key = (session_id, turn_id)
        catalog = self.router.catalog
        models = catalog.models
        judge = self.router.classifier
        pinned = session is not None and not subtask and not adaptive
        if self.router._pinned_flow is not None:
            pinned = session is not None and session.flow == self.router._pinned_flow and not subtask
        if pinned:
            revision = catalog.resolve_revision(session.model_id, session.revision)
            models = (revision,) if revision is not None else ()
        bounds = {m.id: _cost(m, request.input_tokens, request.max_output_tokens, upper_bound=True)
                  for m in models if _eligible(m, request)}
        maximum = max((b for b in bounds.values() if b is not None), default=0)
        if judge and not pinned and request.task is None:
            maximum += judge.max_cost or 0
        if policy is not None and policy.max_cost is not None:
            maximum = min(maximum, policy.max_cost)
        cap = await _ledger_call(self.ledger._admit, key, maximum,
                                 on_cancel=lambda: self.ledger.release(*key))
        try:
            tracked = None
            if judge is not None and judge.max_cost is not None:
                async def predict(excerpt, candidates):
                    await _ledger_call(self.ledger._start_classifier, key, judge.max_cost)
                    fn = judge.predict
                    if inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(getattr(fn, "__call__", None)):
                        value = await fn(excerpt, candidates)
                    else:
                        value = await asyncio.to_thread(fn, excerpt, candidates)
                        if inspect.isawaitable(value):
                            value = await value
                    if isinstance(value, Judgment) and value.cost_microusd is not None:
                        await _ledger_call(self.ledger.settle, *key, classifier_cost=value.cost_microusd)
                    return value
                tracked = replace(judge, predict=predict)
            router_type = Router if policy is not None else _AffordableRouter
            router = router_type(catalog, classifier=tracked)
            router._pinned_flow = self.router._pinned_flow
            turn = await router.select_turn(request, replace(policy or Policy(), max_cost=cap),
                                            session=session, subtask=subtask,
                                            adaptive=adaptive, cache_warm=cache_warm)
            await _ledger_call(self.ledger._publish, key, bounds[turn.decision.model_id])
            return turn
        except BaseException:
            await _ledger_call(self.ledger.release, *key)
            raise
