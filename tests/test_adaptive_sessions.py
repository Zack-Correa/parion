import asyncio
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import AsyncMock

from parion import (
    BrainstormSession, Catalog, Classifier, Judgment, Measurement, ModelProfile,
    NoCompatibleModel, Policy, Registry, Request, Router, Task,
)
from parion.budget import BudgetBalance, BudgetedRouter, SessionBudgetLedger


def measured(score, duration=10, suite="v1"):
    return Measurement(suite, score, samples=20, total_ms=duration)


class AdaptiveSessions(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.writer = ModelProfile(
            "writer", max_input_tokens=100, max_output_tokens=50,
            input_price=1_000_000, output_price=1_000_000,
            measurements={"brainstorm": measured(.95), "analysis": measured(.9, 20),
                          "implementation": measured(.7)},
        )
        self.worker = replace(
            self.writer, id="worker", capabilities={"strict_json"}, output_price=0,
            measurements={"analysis": measured(.95), "implementation": measured(.99)},
        )
        self.router = Router(Catalog([self.worker, self.writer]))
        self.state = BrainstormSession("writer", "1")

    async def test_minimize_cost_prices_only_attested_warm_reads(self):
        router = Router(Catalog([self.worker, replace(self.writer, cache_read_price=0)]))
        req = Request("compare", input_tokens=10, cache_read_tokens=9, max_output_tokens=3)
        decision = await router.select_turn(req, Policy(objective="minimize_cost"), adaptive=True,
                                            session=self.state, cache_warm=True)
        self.assertEqual((decision.decision.model_id, decision.decision.expected_cost), ("writer", 4))
        cold = await router.select_turn(req, Policy(objective="minimize_cost"), adaptive=True,
                                        session=self.state, cache_warm=False)
        self.assertEqual((cold.decision.model_id, cold.decision.expected_cost), ("worker", 10))

    async def test_cold_and_warm_route_the_current_task(self):
        initial = await self.router.select_turn(Request("Implement"), adaptive=True)
        self.assertEqual(initial.session, BrainstormSession("worker", "1"))
        cold = await self.router.select_turn(Request("compare"), session=self.state, adaptive=True)
        self.assertEqual((cold.decision.task, cold.session), (Task.ANALYSIS, initial.session))
        warm = await self.router.select_turn(Request("compare"), session=self.state,
                                             adaptive=True, cache_warm=True)
        self.assertEqual((warm.session, warm.decision.source, warm.decision.basis, warm.decision.quality),
                         (self.state, "local", "cache_affinity", .9))
        migration = await self.router.select_turn(Request("Implement"), session=warm.session,
                                                  adaptive=True, cache_warm=True)
        self.assertEqual((migration.decision.task, migration.session), (Task.IMPLEMENTATION, cold.session))
        child = await self.router.select_turn(Request("Implement"), session=self.state,
                                              subtask=True, adaptive=True, cache_warm=True)
        self.assertEqual((child.decision.model_id, child.session), ("worker", self.state))

    async def test_contract_precedes_topic_and_composes_with_required_capabilities(self):
        req = Request("Brainstorm", output_contract="strict_json")
        for turn in (await self.router.select(req),
                     (await self.router.select_turn(req, session=self.state, adaptive=True,
                                                    cache_warm=True)).decision):
            self.assertEqual((turn.model_id, turn.task), ("worker", Task.BRAINSTORM))
        for missing in (replace(req, output_contract="xml"), replace(req, required={"tools"})):
            with self.assertRaises(NoCompatibleModel):
                await self.router.select_turn(missing, adaptive=True, session=self.state, cache_warm=True)
        with self.assertRaises(NoCompatibleModel):
            await self.router.select_turn(req, session=self.state)
        for invalid in ("", " ", 5):
            with self.assertRaises(ValueError):
                replace(req, output_contract=invalid)

    async def test_cache_requires_comparable_measured_quality_and_exact_active_revision(self):
        request = Request("compare")
        for writer in (
            replace(self.writer, measurements={}),
            replace(self.writer, measurements={"analysis": measured(.99, suite="v2")}),
            replace(self.writer, revision="2"),
        ):
            old = [self.writer] if writer.revision != self.writer.revision else []
            router = Router(Catalog([self.worker, writer], retained=old))
            turn = await router.select_turn(request, Policy(suite="v1"), session=self.state,
                                            adaptive=True, cache_warm=True)
            self.assertEqual((turn.session, turn.decision.quality), (BrainstormSession("worker", "1"), .95))

    async def test_cache_cannot_override_token_cost_quality_or_latency_limits(self):
        req = Request("compare", input_tokens=10, max_output_tokens=5)
        for policy in (Policy(max_cost=10), Policy(suite="v1", min_quality={"analysis": .91}),
                       Policy(max_total_ms=15)):
            turn = await self.router.select_turn(req, policy, session=self.state, adaptive=True,
                                                 cache_warm=True)
            self.assertEqual(turn.decision.model_id, "worker")
        limited = replace(self.writer, context_window=14)
        router = Router(Catalog([self.worker, limited]))
        turn = await router.select_turn(req, session=self.state, adaptive=True, cache_warm=True)
        self.assertEqual(turn.decision.model_id, "worker")

    async def test_budget_keeps_classifier_charge_and_does_not_spend_cache_savings_in_advance(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = SessionBudgetLedger(Path(directory) / "ledger.sqlite")
            ledger.create_session("chat", 18)
            judge = AsyncMock(return_value=Judgment(Task.ANALYSIS, cost_microusd=4))
            router = BudgetedRouter(Router(self.router.catalog, classifier=Classifier(judge, max_cost=5)),
                                    ledger)
            turn = await router.select_turn(Request("?", input_tokens=10, max_output_tokens=5),
                                            session_id="chat", turn_id="next", session=self.state,
                                            adaptive=True, cache_warm=True)
            self.assertEqual((turn.decision.model_id, turn.decision.classifier_spent), ("worker", 4))
            judge.assert_awaited_once()
            self.assertEqual(ledger.balance("chat"), BudgetBalance(18, 4, 10))

    async def test_refresh_during_adaptive_classification_uses_one_catalog_snapshot(self):
        called, resume = asyncio.Event(), asyncio.Event()

        async def judge(*_):
            called.set()
            await resume.wait()
            return Judgment(Task.ANALYSIS)

        router = Router(self.router.catalog, classifier=Classifier(judge))
        pending = asyncio.create_task(router.select_turn(Request("?"), adaptive=True, cache_warm=True,
                                                         session=self.state))
        await asyncio.wait_for(called.wait(), 1)
        router.catalog = Catalog([replace(self.worker, revision="2")])
        resume.set()
        old = await pending
        self.assertEqual((old.session, old.decision.basis), (self.state, "cache_affinity"))
        new = await router.select_turn(Request("compare"), session=old.session, adaptive=True, cache_warm=True)
        self.assertEqual(new.session, BrainstormSession("worker", "2"))

    async def test_prefix_cost_depends_on_reusable_tokens_and_expected_output(self):
        writer = replace(self.writer, cache_read_price=0)
        router = Router(Catalog([self.worker, writer]))
        req = Request("compare", input_tokens=10, cache_read_tokens=4, max_output_tokens=5)
        # Four cached reads save 4, but five output tokens on writer cost 5 more.
        for request, expected in (
            (req, "worker"),
            (replace(req, expected_output_tokens=4), "writer"),
            (replace(req, cache_read_tokens=10), "writer"),
            (replace(req, cache_read_tokens=0, expected_output_tokens=0), "worker"),
            (replace(req, cache_read_tokens=None), "writer"),
        ):
            turn = await router.select_turn(request, session=self.state, adaptive=True, cache_warm=True)
            self.assertEqual(turn.decision.model_id, expected)
        for warm, state in ((False, self.state), (True, BrainstormSession("writer", "old"))):
            turn = await router.select_turn(replace(req, cache_read_tokens=10), adaptive=True,
                                            session=state, cache_warm=warm)
            self.assertEqual(turn.decision.model_id, "worker")
        # A missing read rate leaves only the measured quality rule.
        turn = await self.router.select_turn(req, session=self.state, adaptive=True, cache_warm=True)
        self.assertEqual(turn.decision.model_id, "writer")
        with tempfile.TemporaryDirectory() as directory:
            ledger = SessionBudgetLedger(Path(directory) / "ledger.sqlite")
            ledger.create_session("chat", 10)
            turn = await BudgetedRouter(router, ledger).select_turn(
                replace(req, cache_read_tokens=10), session=self.state, adaptive=True,
                cache_warm=True, session_id="chat", turn_id="cold-bound")
            self.assertEqual(turn.decision.model_id, "worker")
            self.assertEqual(ledger.balance("chat"), BudgetBalance(10, 0, 10))

    def test_invalid_cache_counts_and_prices(self):
        for value in (True, -1, 11, 2.5):
            with self.assertRaises(ValueError):
                Request("compare", input_tokens=10, cache_read_tokens=value)
        with self.assertRaises(ValueError):
            Request("compare", cache_read_tokens=1)
        for ordinary, cached in ((None, 1), (2, 3), (2, -1), (2, True)):
            with self.assertRaises(ValueError):
                ModelProfile("writer", input_price=ordinary, cache_read_price=cached)

    async def test_cache_read_rate_round_trips_without_changing_older_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "registry.sqlite"
            registry = Registry(path)
            await registry.register(self.writer)
            await registry.register(replace(self.writer, revision="2", cache_read_price=123))
            with closing(sqlite3.connect(path)) as db:
                original = db.execute("SELECT profile FROM catalog_revisions WHERE revision='1'").fetchone()[0]
                self.assertNotIn("cache_read_price", json.loads(original))
            await registry.register(self.writer)
            self.assertEqual(registry.catalog().models[0].cache_read_price, 123)
            with self.assertRaisesRegex(ValueError, "immutable revision"):
                await registry.register(replace(self.writer, cache_read_price=123))
