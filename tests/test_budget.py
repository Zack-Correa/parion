import asyncio
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock

from parion import (BrainstormSession, Catalog, Classifier, Judgment, Measurement,
                               ModelProfile, Policy, PolicyUnsatisfied, Request, Router, Task)
from parion.budget import BudgetBalance, BudgetedRouter, SessionBudgetLedger, TurnConflict


class SessionBudgetTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "budgets.db"
        self.ledger = SessionBudgetLedger(self.path)
        self.ledger.create_session("chat", 50)
        self.writer = ModelProfile("writer", revision="v1", max_input_tokens=100, max_output_tokens=100,
                                   strengths={Task.BRAINSTORM: 1}, input_price=1_000_000,
                                   output_price=1_000_000)
        self.worker = replace(self.writer, id="worker", strengths={Task.IMPLEMENTATION: 1},
                              input_price=500_000, output_price=500_000)
        self.catalog = Catalog([self.worker, self.writer])
        self.router = BudgetedRouter(Router(self.catalog), self.ledger)
        self.request = Request("brainstorm ideas", input_tokens=20, max_output_tokens=10,
                               expected_output_tokens=1)

    async def turn(self, turn_id, *, router=None, request=None, **kwargs):
        return await (router or self.router).select_turn(request or self.request, session_id="chat",
                                                         turn_id=turn_id, **kwargs)

    def check(self, spent, reserved):
        self.assertEqual(self.ledger.balance("chat"), BudgetBalance(50, spent, reserved))

    async def test_parent_subtask_and_resume_share_durable_funds(self):
        parent = await self.turn("parent")
        self.assertEqual(parent.session, BrainstormSession("writer", "v1"))
        self.check(0, 30)
        child = await self.turn("child", request=replace(self.request, prompt="implement"),
                                session=parent.session, subtask=True)
        self.assertEqual((child.session, child.decision.model_id), (parent.session, "worker"))
        self.check(0, 45)
        with self.assertRaises(PolicyUnsatisfied):
            await self.turn("blocked", session=parent.session)
        self.ledger.begin_dispatch("chat", "parent")
        with self.assertRaises(TurnConflict):
            self.ledger.begin_dispatch("chat", "parent")
        self.ledger.settle("chat", "parent", inference_cost=12)
        self.ledger.settle("chat", "parent", inference_cost=12)
        with self.assertRaises(TurnConflict):
            self.ledger.settle("chat", "parent", inference_cost=11)
        self.ledger.release("chat", "child")
        self.ledger.release("chat", "child")
        reopened = SessionBudgetLedger(self.path)
        reopened.create_session("chat", 50)
        self.assertEqual(reopened.balance("chat"), BudgetBalance(50, 12, 0))
        with self.assertRaises(ValueError):
            reopened.create_session("chat", 51)
        for old in ("parent", "child", "blocked"):
            with self.assertRaises(TurnConflict):
                await self.turn(old, router=BudgetedRouter(Router(self.catalog), reopened))
        resumed = await self.turn("resume", session=parent.session)
        self.assertEqual(resumed.decision.model_id, "writer")
        self.check(12, 30)

    async def test_retained_revision_prices_and_policy(self):
        new = replace(self.writer, revision="v2", output_price=0, input_price=0)
        router = BudgetedRouter(Router(Catalog([new], retained=[self.writer])), self.ledger)
        state = BrainstormSession("writer", "v1")
        with self.assertRaises(PolicyUnsatisfied):
            await self.turn("a", router=router, session=state, policy=Policy(max_cost=29))
        with self.assertRaises(PolicyUnsatisfied):
            await self.turn("b", router=router, session=state, policy=Policy(max_total_ms=100))
        choice = await self.turn("c", router=router, session=state, policy=Policy(max_cost=30))
        self.assertEqual((choice.decision.revision, choice.decision.expected_cost), ("v1", 21))
        self.check(0, 30)

    async def test_classification_and_unknown_usage_can_be_reconciled(self):
        async def predict(prompt, models):
            self.check(0, 35)
            return Judgment(Task.BRAINSTORM)
        router = BudgetedRouter(Router(self.catalog, classifier=Classifier(predict, max_cost=5)), self.ledger)
        turn = await self.turn("a", router=router, request=replace(self.request, prompt="?"))
        self.assertEqual(turn.decision.classifier_reserved, 5)
        self.check(0, 35)
        with self.assertRaises(TurnConflict):
            self.ledger.settle("chat", "a", inference_cost=10)
        self.ledger.begin_dispatch("chat", "a")
        self.ledger.settle("chat", "a", classifier_cost=2)
        self.check(2, 30)
        self.ledger.settle("chat", "a", inference_cost=None)
        with self.assertRaises(TurnConflict):
            self.ledger.release("chat", "a")
        self.ledger.settle("chat", "a", inference_cost=11)
        self.check(13, 0)

    async def test_unknown_classifier_and_inference_bounds(self):
        unbounded = AsyncMock()
        router = BudgetedRouter(Router(self.catalog, classifier=Classifier(unbounded)), self.ledger)
        await self.turn("a", router=router, request=replace(self.request, prompt="?"))
        unbounded.assert_not_called()
        for partial in (replace(self.request, input_tokens=None),
                        Request("brainstorm", input_tokens=1)):
            with self.assertRaises(PolicyUnsatisfied):
                await self.turn(str(partial), request=partial)

    async def test_cancellation_preserves_classifier_only(self):
        running = asyncio.Event()
        async def predict(*_):
            running.set()
            await asyncio.Event().wait()
        router = BudgetedRouter(Router(self.catalog, classifier=Classifier(predict, max_cost=5)), self.ledger)
        pending = asyncio.create_task(self.turn("cancelled", router=router,
                                                request=replace(self.request, prompt="?")))
        await asyncio.wait_for(running.wait(), 1)
        self.check(0, 35)
        pending.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await pending
        self.check(0, 5)
        self.ledger.settle("chat", "cancelled", classifier_cost=4)
        self.check(4, 0)

    async def test_known_spend_survives_post_classification_policy_failure(self):
        metric = Measurement("suite", 1, 1, total_ms=1)
        models = [replace(self.writer, measurements={Task.BRAINSTORM: metric}),
                  replace(self.worker, measurements={Task.GENERAL: metric, Task.IMPLEMENTATION: metric})]
        async def predict(*_):
            await asyncio.sleep(.03)
            return Judgment(Task.BRAINSTORM, cost_microusd=3)
        router = BudgetedRouter(Router(Catalog(models), classifier=Classifier(
            predict, max_cost=5, estimated_ms=1)), self.ledger)
        with self.assertRaises(PolicyUnsatisfied):
            await self.turn("late", router=router, request=replace(self.request, prompt="?"),
                            policy=Policy(max_total_ms=20))
        self.check(3, 0)

    async def test_parallel_workers_cannot_reserve_same_funds(self):
        pinned = BrainstormSession("writer", "v1")
        barrier = threading.Barrier(2, timeout=5)
        def worker(turn_id):
            router = BudgetedRouter(Router(self.catalog), SessionBudgetLedger(self.path))
            barrier.wait()
            try:
                asyncio.run(self.turn(turn_id, router=router, session=pinned))
            except PolicyUnsatisfied:
                return False
            return True
        results = await asyncio.gather(*(asyncio.to_thread(worker, str(i)) for i in range(2)))
        self.assertCountEqual(results, [True, False])
        self.check(0, 30)

    async def test_overrun_records_real_charge_and_blocks_new_calls(self):
        await self.turn("a")
        self.ledger.begin_dispatch("chat", "a")
        self.ledger.settle("chat", "a", inference_cost=55)
        self.check(55, 0)
        self.assertEqual(self.ledger.balance("chat").available, -5)
        with self.assertRaises(PolicyUnsatisfied):
            await self.turn("b")

    async def test_cache_write_premium_is_reserved_but_discounted_reads_settle_at_actual_cost(self):
        profile = ModelProfile("cached", input_price=1_000_000, output_price=0, max_input_price=2_000_000,
                               max_input_tokens=25, max_output_tokens=1)
        router = Router(Catalog([profile]))
        req = Request("continue", input_tokens=20, max_output_tokens=1)
        with self.assertRaises(PolicyUnsatisfied):
            await router.select(req, Policy(max_cost=30))
        wrapped = BudgetedRouter(router, self.ledger)
        turn = await wrapped.select_turn(req, Policy(max_cost=40), session_id="chat", turn_id="cached")
        self.assertEqual(turn.decision.expected_cost, 20)
        self.check(0, 40)
        self.ledger.begin_dispatch("chat", "cached")
        self.ledger.settle("chat", "cached", inference_cost=2)
        self.check(2, 0)

    async def test_overrun_blocks_previously_selected_but_unclaimed_turn(self):
        ledger = self.ledger
        ledger.create_session("batch", 60)
        router = BudgetedRouter(Router(self.catalog), ledger)
        for turn_id in ("one", "two"):
            await router.select_turn(self.request, session_id="batch", turn_id=turn_id)
        ledger.begin_dispatch("batch", "one")
        ledger.settle("batch", "one", inference_cost=61)
        with self.assertRaises(PolicyUnsatisfied):
            ledger.begin_dispatch("batch", "two")
        ledger.release("batch", "two")
        self.assertEqual(ledger.balance("batch").reserved, 0)
