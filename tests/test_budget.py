import asyncio
import tempfile
import unittest
from pathlib import Path

from parion import BudgetBalance, PolicyUnsatisfied, SessionBudgetLedger, TurnConflict
from parion.budget import _ledger_call


class LedgerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "budget.sqlite"
        self.ledger = SessionBudgetLedger(self.path)
        self.ledger.create_session("s", 1000)

    def test_sessions_are_idempotent_and_immutable(self):
        self.ledger.create_session("s", 1000)
        with self.assertRaises(ValueError):
            self.ledger.create_session("s", 2000)
        with self.assertRaises(KeyError):
            self.ledger.balance("missing")
        with self.assertRaises(ValueError):
            SessionBudgetLedger(":memory:")

    def test_reservation_settlement_and_balance(self):
        self.ledger.reserve_dispatch("s", "a1", 400)
        self.assertEqual(self.ledger.balance("s"), BudgetBalance(1000, 0, 400))
        self.assertEqual(self.ledger.unresolved_turns("s"), (("a1", "dispatched"),))
        self.ledger.settle("s", "a1", inference_cost=150)
        self.ledger.settle("s", "a1", inference_cost=150)  # identical reports are safe
        self.assertEqual(self.ledger.balance("s"), BudgetBalance(1000, 150, 0))
        self.assertEqual(self.ledger.unresolved_turns("s"), ())
        with self.assertRaises(TurnConflict):
            self.ledger.settle("s", "a1", inference_cost=151)

    def test_bounds_beyond_the_balance_and_reused_turns_are_refused(self):
        with self.assertRaises(PolicyUnsatisfied):
            self.ledger.reserve_dispatch("s", "big", 1001)
        self.ledger.reserve_dispatch("s", "a1", 10)
        with self.assertRaises(TurnConflict):
            self.ledger.reserve_dispatch("s", "a1", 10)

    def test_unknown_charge_keeps_its_bound(self):
        self.ledger.reserve_dispatch("s", "a1", 700)
        self.assertEqual(self.ledger.balance("s").available, 300)
        with self.assertRaises(PolicyUnsatisfied):
            self.ledger.reserve_dispatch("s", "a2", 301)

    def test_overrun_is_recorded_and_freezes_the_session(self):
        self.ledger.reserve_dispatch("s", "a1", 100)
        self.ledger.settle("s", "a1", inference_cost=250)
        self.assertEqual(self.ledger.overages("s"), (("a1", "inference", 100, 250),))
        with self.assertRaisesRegex(PolicyUnsatisfied, "frozen"):
            self.ledger.reserve_dispatch("s", "a2", 1)

    def test_two_phase_dispatch_and_release(self):
        self.ledger.reserve("s", "a1", 300)
        with self.assertRaises(TurnConflict):
            self.ledger.settle("s", "a1", inference_cost=10)  # not dispatched, not billable
        self.ledger.release("s", "a1")
        self.assertEqual(self.ledger.balance("s").available, 1000)
        self.ledger.reserve("s", "a2", 300)
        self.ledger.begin_dispatch("s", "a2")
        with self.assertRaises(TurnConflict):
            self.ledger.release("s", "a2")
        with self.assertRaises(TurnConflict):
            self.ledger.begin_dispatch("s", "a2")

    def test_state_survives_reopening(self):
        self.ledger.reserve_dispatch("s", "a1", 100)
        self.assertEqual(SessionBudgetLedger(self.path).balance("s").reserved, 100)


class LedgerCallTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancellation_waits_for_the_transaction_then_cleans_up(self):
        done = []

        def slow():
            import time
            time.sleep(0.05)
            done.append("committed")

        task = asyncio.create_task(_ledger_call(slow, on_cancel=lambda: done.append("cleanup")))
        await asyncio.sleep(0.01)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(done, ["committed", "cleanup"])


if __name__ == "__main__":
    unittest.main()
