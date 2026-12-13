import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from parion import (
    Catalog,
    InferenceConfig,
    Measurement,
    ModelProfile,
    Policy,
    PolicyUnsatisfied,
    Registry,
    Request,
    Router,
    Task,
)
from parion.recovery import after_validation


class ConfigurationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = InferenceConfig("provider", "frontier", "reasoning.effort", "low")
        self.metric = Measurement(
            "accept/v1",
            0.95,
            20,
            total_ms=12,
            penalized_mean_ms=200,
            penalty_deadline_ms=1000,
        )
        self.low = ModelProfile(
            "frontier-low",
            "backend1",
            execution=self.config,
            measurements={Task.GENERAL: self.metric},
            capabilities={"json"},
            max_input_tokens=4096,
            max_output_tokens=1024,
            input_price=1_000_000,
            output_price=1_000_000,
        )
        self.high = replace(
            self.low,
            id="frontier-high",
            execution=replace(self.config, effort_value="high"),
            measurements={
                Task.GENERAL: replace(self.metric, total_ms=20, penalized_mean_ms=100)
            },
            output_price=3_000_000,
        )
        self.req = Request(
            "?", output_contract="json", input_tokens=10, max_output_tokens=100
        )
        self.policy = Policy(
            suite="accept/v1",
            objective="minimize_time_to_acceptance",
            penalty_deadline_ms=1000,
        )

    async def test_objective_controls_ranking_and_reports_native_config(self):
        router = Router(Catalog([self.low, self.high]))
        result = await router.select(self.req, self.policy)
        self.assertEqual(
            (
                result.execution.effort_value,
                result.estimated_validated_ms,
                result.p95_ms,
            ),
            ("high", 100, 20),
        )
        self.assertEqual(
            (
                await router.select(self.req, replace(self.policy, max_cost=120))
            ).model_id,
            self.low.id,
        )
        self.assertEqual(
            (await router.select(self.req, Policy(objective="minimize_cost"))).model_id,
            self.low.id,
        )
        for mismatch in [
            replace(self.policy, suite="other"),
            replace(self.policy, penalty_deadline_ms=2000),
        ]:
            with self.assertRaises(PolicyUnsatisfied):
                await router.select(self.req, mismatch)
        self.assertEqual(
            (
                await Router(Catalog([replace(self.low, measurements={})])).select(
                    self.req
                )
            ).execution,
            self.config,
        )

    async def test_strict_tokens_abstain_when_payload_is_unknown(self):
        router = Router(Catalog([self.low]))
        with self.assertRaises(PolicyUnsatisfied):
            await router.select(
                replace(self.req, input_tokens=None),
                replace(self.policy, require_token_bounds=True),
            )
        self.assertEqual(
            (
                await router.select(
                    self.req, replace(self.policy, require_token_bounds=True)
                )
            ).model_id,
            self.low.id,
        )

    async def test_registry_evidence_and_identity_are_immutable(self):
        with tempfile.TemporaryDirectory() as td:
            reg = Registry(Path(td) / "catalog.sqlite")
            for m in (self.low, self.high):
                await reg.register(m)
            catalog = reg.catalog()
            self.assertEqual(
                catalog.resolve_revision(self.low.id, self.low.revision), self.low
            )
            with self.assertRaises(ValueError):
                await reg.register(replace(self.low, execution=self.high.execution))
            reg.decommission(self.high.id, self.high.revision)
            await reg.register(self.high)
            self.assertIsNone(
                reg.catalog().resolve_revision(self.high.id, self.high.revision)
            )

    def test_bounded_evidence(self):
        with self.assertRaises(ValueError):
            replace(self.metric, penalized_mean_ms=1001)
        with self.assertRaises(ValueError):
            replace(self.policy, penalty_deadline_ms=None)
        with self.assertRaises(ValueError):
            replace(self.config, effort_value=True)


class RecoveryTests(unittest.TestCase):
    def test_host_must_authorize_effects_and_reserve_bounded_attempt(self):
        args = dict(
            accepted=False,
            attempts_left=1,
            side_effecting=False,
            same_config=False,
            remaining_ms=500,
            next_attempt_ms=400,
            available_microusd=10,
            next_bound_microusd=10,
        )
        self.assertEqual(after_validation(**args).action, "escalate")
        for override in (
            dict(side_effecting=True, repeat_authorized=True),
            dict(next_attempt_ms=None),
            dict(next_bound_microusd=None),
            dict(attempts_left=0),
            dict(remaining_ms=20),
        ):
            self.assertEqual(after_validation(**(args | override)).action, "abstain")
        self.assertEqual(
            after_validation(
                **(
                    args
                    | dict(
                        same_config=True,
                        side_effecting=True,
                        repeat_authorized=True,
                        idempotency_guaranteed=True,
                    )
                )
            ).action,
            "repair",
        )
        self.assertEqual(
            after_validation(**(args | dict(accepted=True))).action, "accept"
        )


class ComputeBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_shared_ledger_keeps_unpriced_dispatch_until_reconciled(self):
        from parion import BudgetedRouter, SessionBudgetLedger

        with tempfile.TemporaryDirectory() as td:
            ledger = SessionBudgetLedger(Path(td) / "b.sqlite")
            ledger.create_session("purse", 100)
            m = ModelProfile(
                "x",
                max_input_tokens=20,
                max_output_tokens=20,
                input_price=1_000_000,
                output_price=1_000_000,
            )
            router = BudgetedRouter(Router(Catalog([m])), ledger)
            await router.select_turn(
                Request("x", input_tokens=5, max_output_tokens=5),
                session_id="purse",
                turn_id="a",
            )
            ledger.begin_dispatch("purse", "a")
            self.assertEqual(ledger.unresolved_turns("purse"), (("a", "dispatched"),))
            ledger.settle("purse", "a")
            self.assertEqual(ledger.balance("purse").reserved, 10)
            ledger.settle("purse", "a", inference_cost=3)
            self.assertEqual(ledger.unresolved_turns("purse"), ())

    async def test_compute_uses_available_observations(self):
        m = ModelProfile(
            "small",
            measurements={
                Task.GENERAL: Measurement("work", 0.9, 3, mean_reasoning_tokens=8)
            },
        )
        p = Policy(objective="minimize_reasoning_tokens", suite="work")
        r = Router(Catalog([ModelProfile("unknown"), m]))
        self.assertEqual((await r.select(Request("?"), p)).model_id, "small")

    async def test_sqlite_lock_does_not_stall_loop_or_leak_cancelled_admission(self):
        import asyncio
        import sqlite3
        import threading
        from parion import BudgetedRouter, SessionBudgetLedger

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "contended.sqlite"
            entered = threading.Event()

            class ObservedLedger(SessionBudgetLedger):
                def _admit(self, key, maximum):
                    entered.set()
                    return super()._admit(key, maximum)

            ledger = ObservedLedger(path)
            ledger.create_session("budget", 100)
            model = ModelProfile(
                "m",
                max_input_tokens=100,
                max_output_tokens=100,
                input_price=1,
                output_price=1,
            )
            router = BudgetedRouter(Router(Catalog([model])), ledger)
            db = sqlite3.connect(path)
            try:
                db.execute("BEGIN IMMEDIATE")
                pending = asyncio.create_task(
                    router.select_turn(
                        Request("x", input_tokens=1, max_output_tokens=2),
                        session_id="budget",
                        turn_id="held",
                    )
                )
                self.assertTrue(
                    await asyncio.wait_for(asyncio.to_thread(entered.wait, 1), 2)
                )
                pending.cancel()
                await asyncio.sleep(0.01)
                db.rollback()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(pending, 2)
                self.assertEqual(ledger.unresolved_turns("budget"), ())
                self.assertEqual(ledger.balance("budget").reserved, 0)
            finally:
                db.close()
