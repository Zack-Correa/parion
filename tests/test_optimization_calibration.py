import asyncio
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, patch

from parion.budget import BudgetBalance, SessionBudgetLedger, TurnConflict
from parion.flows import Embedding
from parion.optimization_calibration import CalibrationReceipt, quote_calibration, run_calibration
from parion.optimization_policy import OptimizationPolicy, Outcome, Workload
from parion.optimizer import InferenceOptimizer
from parion.routing import PolicyUnsatisfied, Request
from parion.profiles import InferenceConfig, ModelProfile


class CalibrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "budget.db"
        self.ledger = SessionBudgetLedger(self.path)
        self.case = Workload("c1", "draft", replay_safe=True)
        self.profile = ModelProfile("writer", revision="v1")
        self.options = dict(known={}, ledger=self.ledger, session_id="trial", budget_microusd=20,
                            rubric="draft-v1", upper_bound=lambda c, p: 10,
                            execute=AsyncMock(return_value=CalibrationReceipt("ok", 4, 11, 7)),
                            validate=lambda c, value: value == "ok")

    async def run_batch(self, cases=None, candidates=None, **changes):
        return await run_calibration(cases or [self.case], candidates or [self.profile],
                                     **(self.options | changes))

    async def test_import_skip_and_durable_grade_with_new_ledger(self):
        case2 = Workload("c2", "draft", replay_safe=True)
        known = {("c2", "writer"): Outcome(False, 3, 1)}
        result = await self.run_batch([self.case, case2], known=known)
        saved = result.observations[("c1", "writer")]
        self.assertGreaterEqual(saved.elapsed_ms, 11)
        self.assertEqual(result.observations, known | {("c1", "writer"): Outcome(True, 4, saved.elapsed_ms, 7)})
        self.assertEqual(result.balance, BudgetBalance(20, 4, 0))
        self.assertFalse(result.skipped)
        self.options["execute"].assert_awaited_once_with(self.case, self.profile, 10,
                                                         result.turn_ids[("c1", "writer")])
        with self.assertRaises(TypeError):
            result.observations[("c1", "writer")] = None
        known.clear()
        self.assertIn(("c2", "writer"), result.observations)
        resumed = await self.run_batch(ledger=SessionBudgetLedger(self.path),
                                       upper_bound=lambda *_: self.fail("requoted saved grade"))
        self.assertEqual(resumed.observations[("c1", "writer")], saved)
        self.options["execute"].assert_awaited_once()

    async def test_no_dispatch_without_valid_budget_and_bounds(self):
        for invalid in (None, -1, True, float("inf")):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    await self.run_batch(budget_microusd=invalid)
        result = await self.run_batch(upper_bound=lambda *_: None)
        self.assertEqual(result.skipped, {("c1", "writer"): "unbounded"})
        case2 = Workload("c2", "draft", replay_safe=True)
        with self.assertRaises(ValueError):
            await self.run_batch([self.case, case2], upper_bound=lambda c, _: 0 if c == self.case else -1)
        result = await self.run_batch(upper_bound=lambda *_: 21)
        self.assertEqual(result.skipped, {("c1", "writer"): "budget"})
        self.assertEqual(result.balance, BudgetBalance(20, 0, 0))
        self.options["execute"].assert_not_awaited()

    async def test_provider_failures_hold_funds_known_usage_survives_invalid_grade(self):
        failed = await self.run_batch(execute=AsyncMock(side_effect=RuntimeError("transport loss")))
        self.assertEqual(failed.skipped, {("c1", "writer"): "executor_failed"})
        self.assertEqual(failed.balance, BudgetBalance(20, 0, 10))
        resumed = await self.run_batch(ledger=SessionBudgetLedger(self.path))
        self.assertEqual(resumed.skipped, failed.skipped)
        self.options["execute"].assert_not_awaited()
        failed = await self.run_batch(rubric="draft-v2", validate=AsyncMock(side_effect=LookupError()))
        self.assertEqual(failed.skipped, {("c1", "writer"): "validator_failed"})
        self.assertEqual(failed.balance, BudgetBalance(20, 4, 10))

    async def test_unknown_receipts_can_be_reconciled_on_restart(self):
        outcome = AsyncMock(return_value=CalibrationReceipt("ok", None, 15))
        first = await self.run_batch(execute=outcome)
        self.assertEqual(first.balance, BudgetBalance(20, 0, 10))
        self.assertIsNone(first.observations[("c1", "writer")].cost_microusd)
        self.ledger.settle("trial", first.turn_ids[("c1", "writer")], inference_cost=2)
        resumed = await self.run_batch(known=first.observations)
        self.assertEqual(resumed.balance, BudgetBalance(20, 2, 0))
        self.assertEqual(resumed.observations[("c1", "writer")],
                         replace(first.observations[("c1", "writer")], cost_microusd=2))

    async def test_at_most_once_concurrent_workers_and_cancelled_dispatch(self):
        entered = asyncio.Event()
        async def execute(*args):
            entered.set()
            await asyncio.Event().wait()
        task = asyncio.create_task(self.run_batch(execute=execute, upper_bound=lambda *_: 15))
        await asyncio.wait_for(entered.wait(), 2)
        concurrent = await self.run_batch(candidates=[self.profile, replace(self.profile, id="other")],
                                          ledger=SessionBudgetLedger(self.path))
        self.assertEqual(concurrent.skipped, {("c1", "writer"): "already_claimed", ("c1", "other"): "budget"})
        self.assertEqual(concurrent.balance, BudgetBalance(20, 0, 15))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        resumed = await self.run_batch(ledger=SessionBudgetLedger(self.path))
        self.assertEqual(resumed.skipped, {("c1", "writer"): "already_claimed"})
        self.assertEqual(resumed.balance, concurrent.balance)
        self.options["execute"].assert_not_awaited()

    async def test_turn_identity_covers_workload_rubric_revision_and_native_effort(self):
        native = InferenceConfig("p", "d", "effort", "low")
        profile = replace(self.profile, execution=native)
        turns = set()
        for case, candidate, rubric in (
            (self.case, profile, "r"),
            (replace(self.case, workflow="other"), profile, "r"),
            (replace(self.case, embedding=Embedding("encoder", (1., 0.))), profile, "r"),
            (self.case, replace(profile, revision="v2"), "r"),
            (self.case, replace(profile, execution=replace(native, effort_value="high")), "r"),
            (self.case, profile, "other"),
        ):
            result = await self.run_batch([case], [candidate], rubric=rubric, budget_microusd=100)
            turns.add(result.turn_ids[("c1", "writer")])
        self.assertEqual(len(turns), 6)
        self.assertEqual(self.options["execute"].await_count, 6)


    async def test_preflight_prices_only_missing_rows_and_does_not_create_a_session(self):
        pair = ("c1", "writer")
        case2 = Workload("new", "draft", replay_safe=True)
        other = replace(self.profile, id="other")
        options = {k: self.options[k] for k in ("ledger", "session_id", "rubric")}
        async def quote():
            return await quote_calibration([self.case, case2], [self.profile, other],
                                           known={pair: Outcome(True, 2, 3)},
                                           upper_bound=lambda c, p: None if p == other else 7,
                                           **options)
        first = await quote()
        self.assertEqual((first.missing_pairs, first.quoted_pairs, first.unbounded_pairs), (3, 1, 2))
        self.assertIsNone(first.available_microusd)
        self.assertIsNone(first.max_exposure_microusd)
        self.assertEqual(first.bounded_exposure_microusd, 7)
        with self.assertRaises(KeyError):
            self.ledger.balance("trial")
        await self.run_batch(cases=[case2], execute=AsyncMock(side_effect=OSError()))
        resumed = await quote()
        self.assertEqual((resumed.missing_pairs, resumed.bounded_exposure_microusd), (2, 0))
        self.assertEqual(resumed.available_microusd, 10)
        self.options["execute"].assert_not_awaited()

    async def test_elapsed_includes_local_validator_and_overage_blocks_following_pair(self):
        ticks = [1_000_000, 9_000_000]
        with patch("parion.optimization_calibration.time.perf_counter_ns", side_effect=ticks):
            result = await self.run_batch([self.case, Workload("c2", "draft", replay_safe=True)],
                                          execute=AsyncMock(return_value=CalibrationReceipt("ok", 21, 12)))
        first, = result.dispatch_order
        self.assertEqual(result.observations, {first: Outcome(True, 21, 20)})
        remaining, = {("c1", "writer"), ("c2", "writer")} - {first}
        self.assertEqual(result.skipped, {remaining: "budget"})
        self.assertEqual(result.balance, BudgetBalance(20, 21, 0))

    async def test_facade_embedding_resume_incremental_batch_and_local_query(self):
        embedded = replace(self.case, embedding=Embedding("encoder", (1, 2, 17)))
        options = dict(reference=self.profile, rubric="draft-v1", workload_scope="draft-batch",
                       policy=OptimizationPolicy(confidence=0, min_cases=1))
        active = InferenceOptimizer(**options)
        kwargs = {k: self.options[k] for k in ("execute", "validate", "upper_bound", "ledger",
                                               "session_id", "budget_microusd")}
        await active.calibrate([embedded], **kwargs)
        plan = self.path.with_name("saved.json")
        active.save_plan(plan)
        resumed = InferenceOptimizer(**options)
        resumed.load_plan(plan)
        await resumed.calibrate([embedded], **kwargs)
        selected = resumed.select(Request("draft"), workflow="draft", embedding=embedded.embedding)
        self.assertEqual(selected.profile.id, self.profile.id)
        self.options["execute"].assert_awaited_once()
        await resumed.calibrate([replace(embedded, case_id="c2")], **kwargs)
        self.assertEqual(self.options["execute"].await_count, 2)

    async def test_parallel_distinct_and_duplicate_dispatch_claims_are_atomic(self):
        ledger2 = SessionBudgetLedger(self.path)
        for duplicate in (False, True):
            session_id = str(duplicate)
            self.ledger.create_session(session_id, 10)
            async def claim(ledger, turn):
                try:
                    await asyncio.to_thread(ledger.reserve_dispatch, session_id, turn, 10)
                except (TurnConflict, PolicyUnsatisfied):
                    return False
                return True
            result = await asyncio.gather(claim(self.ledger, "1"), claim(ledger2, "1" if duplicate else "2"))
            self.assertCountEqual(result, [True, False])
            self.assertEqual(ledger2.balance(session_id), BudgetBalance(10, 0, 10))

    async def test_changing_one_host_policy_keeps_other_grades(self):
        profiles = [self.profile, replace(self.profile, id="retry")]
        first = await self.run_batch(candidates=profiles, configuration_scopes={"retry": "policy-v1"})
        second = await self.run_batch(candidates=profiles, configuration_scopes={"retry": "policy-v2"})
        self.assertEqual(first.turn_ids[("c1", "writer")], second.turn_ids[("c1", "writer")])
        self.assertNotEqual(first.turn_ids[("c1", "retry")], second.turn_ids[("c1", "retry")])
        self.assertEqual(self.options["execute"].await_count, 3)

    async def test_schedule_and_provider_telemetry_survive_interruption(self):
        configs = [replace(self.profile, id=effort, execution=InferenceConfig("fixture", "d", "effort", effort))
                   for effort in ("high", "medium", "low")]
        cases = [replace(self.case, case_id=str(i)) for i in range(7)]
        seen = []
        async def execute(case, profile, bound, turn):
            seen.append((case.case_id, profile.id))
            if len(seen) == 4:
                raise asyncio.CancelledError
            return CalibrationReceipt("ok", 1, 3, cached_input_tokens=2, response_reused=False,
                                      effective_reasoning="provider-default")

        async def batch(session, seed, execute, reverse=False):
            return await self.run_batch(cases[::-1] if reverse else cases,
                                        configs[::-1] if reverse else configs,
                                        session_id=session, order_seed=seed, budget_microusd=220,
                                        ledger=SessionBudgetLedger(self.path), execute=execute)

        with self.assertRaises(asyncio.CancelledError):
            await batch("first", 17, execute)
        result = await batch("first", 17, execute, reverse=True)
        self.assertEqual(result.order_seed, 17)
        self.assertEqual(list(result.dispatch_order), seen)
        self.assertEqual(len(set(seen)), 21)
        self.assertGreater(len({case for case, _ in seen[:3]}), 1)
        self.assertGreater(len({row[1] for row in seen[::3]}), 1)
        self.assertEqual(result.balance.reserved, 10)
        for i, event in enumerate(result.dispatches):
            self.assertEqual((event.requested_reasoning_key, event.requested_reasoning), ("effort", event.config_id))
            if i == 3:
                self.assertIsNone(event.effective_reasoning)
                self.assertIsNone(event.cached_input_tokens)
                self.assertIsNone(event.response_reused)
            else:
                self.assertEqual((event.effective_reasoning, event.cached_input_tokens, event.response_reused),
                                 ("provider-default", 2, False))
        callback = AsyncMock(return_value=CalibrationReceipt("ok", 1, 3))
        with self.assertRaisesRegex(ValueError, "seed"):
            await batch("first", 99, callback)
        callback.assert_not_awaited()
        independent = await batch("fresh", 17, callback)
        self.assertEqual(independent.dispatch_order, result.dispatch_order)
        changed = await batch("alternative", 18, callback)
        self.assertNotEqual(changed.dispatch_order, result.dispatch_order)

    async def test_tariff_and_description_changes_never_repeat_an_execution(self):
        first = await self.run_batch()
        renamed = await self.run_batch(candidates=[replace(self.profile, description="new description")])
        self.assertEqual(renamed.observations, first.observations)
        repriced = await self.run_batch(candidates=[replace(self.profile, output_price=200)])
        self.assertEqual(repriced.turn_ids, first.turn_ids)
        self.assertIsNone(repriced.observations[("c1", "writer")].cost_microusd)
        self.assertEqual(repriced.balance, first.balance)
        self.options["execute"].assert_awaited_once()

    async def test_legacy_unidentified_liabilities_require_host_review(self):
        self.ledger.create_session("trial", 20)
        self.ledger.reserve_dispatch("trial", "calibration.obsolete-identifier", 9)
        result = await self.run_batch()
        self.assertEqual(result.skipped, {("c1", "writer"): "legacy_claims_require_review"})
        self.assertEqual(result.balance, BudgetBalance(20, 0, 9))
        self.options["execute"].assert_not_awaited()

    async def test_composite_reference_tariff_changed_masks_path_cost(self):
        ref = replace(self.profile, input_price=600)
        path = replace(self.profile, id="verified", input_price=100)
        def optimizer(reference):
            return InferenceOptimizer(
                reference=reference, candidates=[path], recovery_paths=[path.id], workload_scope="work",
                rubric="validator", policy=OptimizationPolicy(allow_experimental=True))
        args = {k: self.options[k] for k in ("execute", "validate", "upper_bound", "ledger",
                                               "session_id", "budget_microusd")}
        first = await optimizer(ref).calibrate([self.case], **args)
        newer = await optimizer(replace(ref, input_price=999)).calibrate([self.case], **args)
        self.assertEqual(newer.turn_ids, first.turn_ids)
        self.assertIsNone(newer.observations[("c1", "verified")].cost_microusd)
        self.assertEqual(newer.balance.spent, 8)
        self.assertEqual(self.options["execute"].await_count, 2)

    async def test_identifiable_legacy_grade_is_restored_without_rebilling(self):
        import hashlib
        from parion.optimization_calibration import _turn_id
        from parion.registry import _entry
        old_id = _turn_id("trial", "draft-v1", self.case, hashlib.sha256(_entry(self.profile).encode()).hexdigest(), None)
        self.ledger.create_session("trial", 20)
        self.ledger.reserve_dispatch("trial", old_id, 9)
        self.ledger.settle("trial", old_id, inference_cost=4)
        with self.ledger._transaction() as db:
            db.execute("""CREATE TABLE calibration_grades (session_id TEXT, turn_id TEXT, status TEXT,
                       accepted INTEGER, elapsed_ms REAL, reasoning_tokens INTEGER, PRIMARY KEY(session_id,turn_id))""")
            db.execute("INSERT INTO calibration_grades VALUES (?,?, 'graded',1,3,2)", ("trial", old_id))
        result = await self.run_batch()
        self.assertEqual(result.turn_ids[("c1", "writer")], old_id)
        self.assertEqual(result.observations[("c1", "writer")], Outcome(True, None, 3, 2))
        self.assertEqual(result.balance.spent, 4)
        self.options["execute"].assert_not_awaited()

    async def test_resume_case_major_journal_keeps_its_order_and_grades(self):
        import sqlite3
        from contextlib import closing
        # The previous release stored the decimal seed in a three-column table.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE calibration_order (
                session_id TEXT, rubric TEXT, seed TEXT, PRIMARY KEY(session_id, rubric))""")
            db.execute("INSERT INTO calibration_order VALUES ('trial','draft-v1','0')")
        cases = [replace(self.case, case_id=key) for key in ("a", "b", "c")]
        first = await self.run_batch(cases[:1])
        resumed = await self.run_batch(cases[::-1])
        self.assertEqual(resumed.dispatch_order, (("a", "writer"), ("b", "writer"), ("c", "writer")))
        self.assertEqual(first.observations[("a", "writer")], resumed.observations[("a", "writer")])
        self.assertEqual(self.options["execute"].await_count, 3)
