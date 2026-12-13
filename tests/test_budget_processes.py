"""Exercise SQLite's cross-process locking with independently opened connections."""
import multiprocessing
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from parion.budget import BudgetBalance, SessionBudgetLedger, TurnConflict
from parion.routing import PolicyUnsatisfied


def _worker(path, pipe, operation, attempt, amount):
    try:
        ledger = SessionBudgetLedger(path)
        pipe.send("ready")
        pipe.recv()
        try:
            if operation == "claim":
                ledger.reserve_dispatch("shared", attempt, amount)
            else:
                ledger.settle("shared", attempt, inference_cost=amount)
        except (TurnConflict, PolicyUnsatisfied) as exc:
            pipe.send(type(exc).__name__)
        else:
            pipe.send("ok")
    finally:
        pipe.close()


class BudgetProcessTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "budget.sqlite"
        self.ledger = SessionBudgetLedger(self.path)
        self.ledger.create_session("shared", 10)

    def race(self, jobs):
        ctx = multiprocessing.get_context("spawn")
        children, pipes = [], []
        try:
            for job in jobs:
                parent, child = ctx.Pipe()
                process = ctx.Process(target=_worker, args=(self.path, child, *job))
                process.start()
                child.close()
                children.append(process)
                pipes.append(parent)
            for pipe in pipes:
                self.assertTrue(pipe.poll(20), "worker failed to open its ledger")
                self.assertEqual(pipe.recv(), "ready")
            for pipe in pipes:
                pipe.send("start")
            for pipe in pipes:
                self.assertTrue(pipe.poll(20), "worker failed to finish accounting")
            return [pipe.recv() for pipe in pipes]
        finally:
            for pipe in pipes:
                pipe.close()
            for child in children:
                child.join(3)
                if child.is_alive():
                    child.terminate()
                    child.join()

    def test_duplicate_claims_and_concurrent_settlement(self):
        claims = self.race([("claim", "a", 9)] * 3)
        self.assertCountEqual(claims, ["ok", "TurnConflict", "TurnConflict"])
        self.assertEqual(self.ledger.balance("shared").reserved, 9)
        self.assertEqual(self.race([("settle", "a", 7)] * 2), ["ok", "ok"])
        self.assertEqual(self.race([("settle", "a", 7), ("settle", "a", 6)]), ["ok", "TurnConflict"])
        self.assertEqual(SessionBudgetLedger(self.path).balance("shared"), BudgetBalance(10, 7, 0))

    def test_distinct_claims_cannot_double_spend(self):
        self.assertCountEqual(self.race([("claim", "a", 6), ("claim", "b", 6)]),
                              ["ok", "PolicyUnsatisfied"])
        self.assertEqual(self.ledger.balance("shared").reserved, 6)

    def test_busy_writer_times_out_and_wal_reader_sees_committed_snapshot(self):
        contender = SessionBudgetLedger(self.path, busy_timeout_ms=30)
        with closing(sqlite3.connect(self.path)) as lock:
            lock.execute("BEGIN IMMEDIATE")
            self.assertEqual(contender.balance("shared"), BudgetBalance(10, 0, 0))
            with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                contender.reserve("shared", "waiting", 5)
            lock.rollback()
        contender.reserve("shared", "waiting", 5)
        self.assertEqual(contender.unresolved_turns("shared"), (("waiting", "ready"),))
        contender.release("shared", "waiting")
        self.assertEqual(contender.balance("shared").available, 10)
