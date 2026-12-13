import asyncio
from contextlib import closing
from dataclasses import replace
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from parion import (CalibrationReceipt, InferenceOptimizer, ModelProfile, PolicyUnsatisfied,
                    Request, SessionBudgetLedger, TurnConflict, Workload)
from parion.optimization_calibration import run_calibration
from parion.recovery import after_validation


class DispatchSafetyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "ledger.db"
        self.ledger = SessionBudgetLedger(self.path)
        self.profile = ModelProfile("fixed", input_price=1_000_000, output_price=1_000_000,
                                    max_input_tokens=100, max_output_tokens=100)
        self.optimizer = InferenceOptimizer(reference=self.profile, workload_scope="synthetic", rubric="v1")
        self.request = Request("fixture", input_tokens=2, max_output_tokens=3)

    def test_recovery_requires_explicit_safety(self):
        args = dict(accepted=False, attempts_left=1, same_config=False, remaining_ms=10,
                    next_attempt_ms=1, available_microusd=3, next_bound_microusd=1)
        self.assertEqual(after_validation(**args).reason, "unsafe_to_repeat")
        self.assertEqual(after_validation(**args, side_effecting=False).action, "escalate")
        for status in (None, True):
            for authorized, idempotent in ((False, True), (True, False), (True, True)):
                decision = after_validation(**args, side_effecting=status, repeat_authorized=authorized,
                                            idempotency_guaranteed=idempotent)
                self.assertEqual(decision.action, "escalate" if authorized and idempotent else "abstain")

    async def test_undeclared_calibration_never_dispatches(self):
        execute = AsyncMock(return_value=CalibrationReceipt("ok", 1, 1))
        result = await run_calibration([Workload("unknown", "demo")], [self.profile], known={},
                                       ledger=self.ledger, session_id="batch", budget_microusd=20,
                                       rubric="v1", upper_bound=lambda *_: 5, execute=execute,
                                       validate=lambda *_: True)
        execute.assert_not_awaited()
        self.assertEqual(result.skipped[("unknown", "fixed")], "unsafe_to_repeat")
        self.assertEqual(result.balance.spent + result.balance.reserved, 0)

    async def test_budgeted_serving_claims_before_execution_and_records_receipt(self):
        from parion.serving import ServingReceipt, serve_budgeted
        self.ledger.create_session("serve", 12)
        async def execute(decision, request, attempt_id):
            self.assertEqual(self.ledger.balance("serve").reserved, 5)
            self.assertEqual(attempt_id, "request-1")
            self.assertEqual(request, self.request)
            return ServingReceipt("ok", 8)
        args = dict(ledger=self.ledger, session_id="serve", attempt_id="request-1",
                    execute=AsyncMock(side_effect=execute))
        decision, receipt = await serve_budgeted(self.optimizer, self.request, **args)
        self.assertEqual(receipt.cost_microusd, 8)
        self.assertEqual(decision.cost_bound_microusd, 5)
        self.assertEqual(self.ledger.balance("serve").spent, 8)
        self.assertEqual(self.ledger.overages("serve"), (("request-1", "inference", 5, 8),))
        with self.assertRaises(TurnConflict):
            await serve_budgeted(self.optimizer, self.request, **args)
        with self.assertRaisesRegex(PolicyUnsatisfied, "budget"):
            await serve_budgeted(self.optimizer, replace(self.request, input_tokens=1, max_output_tokens=1),
                                 **(args | {"attempt_id": "request-2"}))
        args["execute"].assert_awaited_once()

    async def test_budgeted_serving_unknown_bound_and_cancel(self):
        from parion.serving import serve_budgeted
        self.ledger.create_session("serve", 10)
        entered = asyncio.Event()
        async def hang(*args):
            entered.set()
            await asyncio.Future()
        args = dict(ledger=self.ledger, session_id="serve", attempt_id="one", execute=hang)
        with self.assertRaises(PolicyUnsatisfied):
            await serve_budgeted(self.optimizer, replace(self.request, input_tokens=None), **args)
        self.assertFalse(entered.is_set())
        task = asyncio.create_task(serve_budgeted(self.optimizer, self.request, **args))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        reopened = SessionBudgetLedger(self.path)
        self.assertEqual(reopened.unresolved_turns("serve"), (("one", "dispatched"),))
        self.assertEqual(reopened.balance("serve").reserved, 5)
        with self.assertRaises(TurnConflict):
            reopened.release("serve", "one")
        reopened.settle("serve", "one", inference_cost=2)
        self.assertEqual(reopened.balance("serve").available, 8)

    def test_local_ledger_uses_wal(self):
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("PRAGMA journal_mode").fetchone()[0], "wal")

    async def test_custom_registration_and_shadow_callbacks_require_attestation(self):
        from parion.evaluation import EvaluationCase, EvaluationSuite, Evaluator
        from parion.monitoring import ShadowEvaluator
        run = AsyncMock()
        suite = EvaluationSuite("custom", "v1", [EvaluationCase("a", "general", "fixture")], "g", "v1")
        with self.assertRaisesRegex(ValueError, "replay"):
            await Evaluator(self.path).register("m", "v1", suite, run, run, budget_microusd=10,
                                                candidate_bound=1, grader_bound=1)
        run.assert_not_awaited()
        shadow = ShadowEvaluator(self.path, "shadow", budget_microusd=10)
        with self.assertRaisesRegex(ValueError, "replay"):
            await shadow.evaluate("a", [{"user": "fixture"}], run, max_cost=1)
        run.assert_not_awaited()

    async def test_cancel_during_predispatch_reservation_releases_only_own_hold(self):
        from parion import serve_budgeted
        reserved, finish = threading.Event(), threading.Event()
        class BlockingLedger(SessionBudgetLedger):
            def reserve(self, *args):
                super().reserve(*args)
                reserved.set()
                finish.wait(3)

        ledger = BlockingLedger(self.path)
        ledger.create_session("serve", 10)
        execute = AsyncMock()
        task = asyncio.create_task(serve_budgeted(self.optimizer, self.request, ledger=ledger,
                                                  session_id="serve", attempt_id="before", execute=execute))
        self.assertTrue(await asyncio.to_thread(reserved.wait, 2))
        self.assertEqual(ledger.unresolved_turns("serve"), (("before", "ready"),))
        task.cancel()
        finish.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        execute.assert_not_awaited()
        self.assertEqual(ledger.unresolved_turns("serve"), ())
        self.assertEqual(ledger.balance("serve").available, 10)

    async def test_composite_authorizes_and_reserves_whole_path_once(self):
        from parion import OptimizationPolicy, Outcome, ServingReceipt, serve_budgeted
        path = replace(self.profile, id="verified")
        optimizer = InferenceOptimizer(
            reference=self.profile, candidates=[path], recovery_paths=[path.id], workload_scope="synthetic",
            rubric="v1", policy=OptimizationPolicy(adoption_mode="exploratory", allow_experimental=True,
                                                    min_cases=1, confidence=0))
        case = Workload("fixture", "demo")
        optimizer.add_evidence([case], {(case.case_id, self.profile.id): Outcome(True, 8, 2),
                                        (case.case_id, path.id): Outcome(True, 4, 2)},
                               header=optimizer.evidence_header(), source="synthetic whole policy")
        self.ledger.create_session("composite", 15)
        subattempts = []
        async def execute(decision, request, attempt_id):
            self.assertEqual(decision.profile.id, "verified")
            self.assertEqual(self.ledger.balance("composite").reserved, 12)
            subattempts.append((attempt_id, 1))
            advice, retry = optimizer.recovery(decision, request, accepted=False, attempts_left=1,
                                               remaining_ms=10, next_attempt_ms=1, available_microusd=8,
                                               side_effecting=False)
            self.assertEqual((advice.action, retry.profile.id), ("escalate", self.profile.id))
            subattempts.append((attempt_id, 2))
            return ServingReceipt("complete", 3 + 4)

        args = dict(ledger=self.ledger, session_id="composite", attempt_id="path-1", execute=execute)
        for constraints in ({}, {"side_effecting": False},
                            {"side_effecting": False, "whole_path_bound": lambda *_: 12, "max_cost_microusd": 10},
                            {"side_effecting": True, "repeat_authorized": True, "whole_path_bound": lambda *_: 12}):
            with self.assertRaises(PolicyUnsatisfied):
                await serve_budgeted(optimizer, self.request, **args, **constraints)
        self.assertFalse(subattempts)
        self.assertEqual(self.ledger.balance("composite").available, 15)
        decision, receipt = await serve_budgeted(optimizer, self.request, **args, side_effecting=False,
                                                 whole_path_bound=lambda recommendation, _: recommendation.cost_bound_microusd + 2)
        self.assertEqual((decision.cost_bound_microusd, receipt.cost_microusd), (12, 7))
        self.assertEqual(subattempts, [("path-1", 1), ("path-1", 2)])
        self.assertEqual(self.ledger.balance("composite").available, 8)
        self.assertEqual(self.ledger.unresolved_turns("composite"), ())

    async def test_cancellation_at_transaction_boundaries(self):
        from parion import ServingReceipt, serve_budgeted
        for method, after_commit, expected_spend in (
            ("reserve", False, 0), ("reserve", True, 0),
            ("begin_dispatch", False, 0), ("begin_dispatch", True, 0),
            ("settle", False, 2), ("settle", True, 2),
        ):
            with self.subTest(method=method, after_commit=after_commit):
                purse = f"{method}-{after_commit}"
                self.ledger.create_session(purse, 10)
                entered, finish = threading.Event(), threading.Event()
                ledger = SessionBudgetLedger(self.path)
                original = getattr(ledger, method)

                def blocked(*args, **kwargs):
                    if after_commit:
                        original(*args, **kwargs)
                    entered.set()
                    if not finish.wait(5):
                        raise TimeoutError("test transaction was not resumed")
                    if not after_commit:
                        original(*args, **kwargs)

                setattr(ledger, method, blocked)
                execute = AsyncMock(return_value=ServingReceipt("ok", 2))
                args = dict(session_id=purse, attempt_id="one", execute=execute)
                task = asyncio.create_task(serve_budgeted(self.optimizer, self.request,
                                                          ledger=ledger, **args))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                    if method != "reserve" or after_commit:
                        with self.assertRaises(TurnConflict):
                            await serve_budgeted(self.optimizer, self.request, ledger=self.ledger, **args)
                    task.cancel()
                    await asyncio.sleep(0)
                    task.cancel()
                finally:
                    finish.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertEqual(execute.call_count, int(method == "settle"))
                self.assertEqual(self.ledger.unresolved_turns(purse), ())
                self.assertEqual(self.ledger.balance(purse).spent, expected_spend)
                with self.assertRaises(TurnConflict):
                    await serve_budgeted(self.optimizer, self.request, ledger=self.ledger, **args)

    async def test_cancelled_losing_claim_cannot_clear_another_dispatch(self):
        from parion import serve_budgeted
        entered, finish = threading.Event(), threading.Event()
        other = SessionBudgetLedger(self.path)

        class PausedClaim(SessionBudgetLedger):
            def begin_dispatch(self, *key):
                entered.set()
                if not finish.wait(5):
                    raise TimeoutError("test claim was not resumed")
                super().begin_dispatch(*key)

        ledger = PausedClaim(self.path)
        ledger.create_session("shared", 10)
        execute = AsyncMock()
        task = asyncio.create_task(serve_budgeted(self.optimizer, self.request, ledger=ledger,
                                                  session_id="shared", attempt_id="one", execute=execute))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 3))
            other.begin_dispatch("shared", "one")
            task.cancel()
        finally:
            finish.set()
        with self.assertRaises(TurnConflict):
            await task
        execute.assert_not_called()
        self.assertEqual(other.unresolved_turns("shared"), (("one", "dispatched"),))
        self.assertEqual(other.balance("shared").reserved, 5)
