import asyncio
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from parion.evaluation import CandidateOutput, EvaluationCase, EvaluationSuite, Evaluator, Grade


class RegistrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name, "evaluations.sqlite")
        self.store = Evaluator(self.path)
        self.one = EvaluationCase("a", "implementation", "Return 1", reference="1")
        self.two = EvaluationCase("b", "implementation", "Return 2", reference="2")
        self.suite = self.make_suite([self.one, self.two])
        self.calls = Counter()

    def make_suite(self, cases, **kwargs):
        return EvaluationSuite("unit", "v1", cases, "exact", "v1", **kwargs)

    def run_candidate(self, model, revision, case):
        self.calls[model, revision, case.case_id] += 1
        return CandidateOutput(case.reference, 3, 2., 4.)

    def grade(self, case, text):
        self.calls["grade", case.case_id] += 1
        return Grade(float(text == case.reference), 2)

    async def register(self, *, store=None, model="m", revision="v1", suite=None, **kwargs):
        args = dict(runner=self.run_candidate, grader=self.grade, budget_microusd=100,
                    candidate_bound=5, grader_bound=4, replay_safe=True)
        args.update(kwargs)
        return await (store or self.store).register(model, revision, suite or self.suite, **args)

    async def test_reuses_cases_after_restart_and_isolates_model_revision(self):
        self.assertEqual(self.store.report("m", "v1", self.suite).status, "unregistered")
        result = await self.register()
        self.assertEqual((result.status, result.spent_microusd, result.reserved_microusd),
                         ("complete", 10, 0))
        measurement = result.measurements["implementation"]
        self.assertEqual((measurement.score, measurement.samples, measurement.fingerprint,
                          measurement.p95_ttft_ms, measurement.p95_duration_ms),
                         (1., 2, self.suite.fingerprint, 2., 4.))
        original = self.calls.copy()
        self.assertEqual(await self.register(store=Evaluator(self.path), budget_microusd=0), result)
        self.assertEqual(original, self.calls)
        await self.register(revision="v2")
        await self.register(model="other")
        self.assertEqual(sum(self.calls.values()), 12)

    async def test_candidates_release_unused_reserve_and_verify_bound_before_every_call(self):
        suite = self.make_suite([self.one])
        bound_inputs = []

        def estimated(*args):
            bound_inputs.append(args)
            return 5

        first = await self.register(suite=suite, candidate_bound=estimated, grader_bound=estimated,
                                    budget_microusd=7)
        self.assertEqual(first.case_states["a"], "grader_budget")
        self.assertEqual((first.spent_microusd, first.reserved_microusd), (3, 0))
        self.assertEqual(bound_inputs, [("m", "v1", self.one), (self.one, "1")])
        result = await self.register(suite=suite, store=Evaluator(self.path), budget_microusd=7)
        self.assertEqual(result.status, "complete")
        self.assertEqual(sum(self.calls.values()), 2)

    async def test_unknown_price_and_insufficient_budget_skip_calls(self):
        disabled = await self.register(candidate_bound=None)
        self.assertEqual(set(disabled.case_states.values()), {"candidate_price"})
        result = await self.register(budget_microusd=4)
        self.assertEqual((result.status, set(result.case_states.values())), ("blocked", {"candidate_budget"}))
        self.assertFalse(self.calls)
        waiting = await self.register(grader_bound=None)
        self.assertEqual(set(waiting.case_states.values()), {"grader_price"})
        self.assertFalse(waiting.measurements)
        result = await self.register()
        self.assertEqual((result.status, sum(self.calls.values())), ("complete", 4))

    async def test_two_workers_see_same_reservations_and_publish_atomically(self):
        # The second worker can finish another case. No measurement may escape
        # until the first worker finishes its claim, even across task boundaries.
        entered, release = asyncio.Event(), asyncio.Event()
        second_case = EvaluationCase("b", "analysis", "Count 2", reference="2")
        suite = self.make_suite([self.one, second_case])

        async def wait_candidate(model, revision, case):
            if case.case_id == "a":
                entered.set()
                await release.wait()
            return self.run_candidate(model, revision, case)

        worker = asyncio.create_task(self.register(suite=suite, runner=wait_candidate))
        await asyncio.wait_for(entered.wait(), 1)
        second = await self.register(store=Evaluator(self.path), suite=suite, runner=wait_candidate)
        self.assertEqual((second.status, second.spent_microusd, second.reserved_microusd),
                         ("pending", 5, 5))
        self.assertFalse(second.measurements)
        self.assertEqual(second.case_states["a"], "candidate_running")
        self.assertEqual(second.case_states["b"], "scored")
        release.set()
        first = await asyncio.wait_for(worker, 1)
        self.assertEqual(set(first.measurements), {"implementation", "analysis"})
        self.assertEqual((sum(self.calls.values()), first.spent_microusd), (4, 10))

    async def test_cancelled_grader_preserves_claim_and_charge_across_restart(self):
        entered = asyncio.Event()
        suite = self.make_suite([self.one])

        async def cancel_grader(case, text):
            entered.set()
            await asyncio.Future()

        worker = asyncio.create_task(self.register(suite=suite, grader=cancel_grader))
        await asyncio.wait_for(entered.wait(), 1)
        worker.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await worker
        result = await self.register(suite=suite, store=Evaluator(self.path))
        self.assertEqual((result.case_states["a"], result.spent_microusd, result.reserved_microusd),
                         ("grader_error", 3, 4))
        self.assertFalse(result.measurements)
        self.assertEqual(sum(self.calls.values()), 1)

    async def test_grader_error_retains_unknown_spend_but_abstention_settles_usage(self):
        def fail(case, text):
            if case == self.one:
                raise RuntimeError("transport error")
            return Grade(None, 1)

        result = await self.register(grader=fail)
        self.assertEqual(result.case_states, {"a": "grader_error", "b": "abstained"})
        self.assertEqual((result.status, result.spent_microusd, result.reserved_microusd),
                         ("partial", 7, 4))
        self.assertFalse(result.measurements)
        self.assertEqual(await self.register(), result)

    async def test_zero_is_a_score_and_task_with_missing_case_is_withheld(self):
        tasks = [self.one, self.two, EvaluationCase("c", "analysis", "Count.")]
        result = await self.register(suite=self.make_suite(tasks), grader=lambda c, t: Grade(
            None if c == self.two else 0
        ))
        self.assertEqual(set(result.measurements), {"analysis"})
        self.assertEqual(result.measurements["analysis"].score, 0)

    async def test_scale_and_nearest_rank_latency(self):
        suite = self.make_suite([self.one, self.two], score_min=1, score_max=5)
        runner = lambda m, v, c: CandidateOutput("response", 0, None, 100 if c == self.two else 2)
        result = await self.register(suite=suite, runner=runner, grader=lambda c, t: Grade(2),
                                     budget_microusd=0, candidate_bound=0, grader_bound=0)
        measured = result.measurements["implementation"]
        self.assertEqual((measured.score, measured.p95_ttft_ms, measured.p95_duration_ms),
                         (.25, None, 100))

    async def test_missing_candidate_and_grader_usage_reserve_each_full_bound(self):
        def generate(model, revision, case):
            self.calls["generate", case.case_id] += 1
            return CandidateOutput("response")

        def grade(case, text):
            self.calls["grade", case.case_id] += 1
            return Grade(1)

        result = await self.register(runner=generate, grader=grade, budget_microusd=10,
                                     candidate_bound=5, grader_bound=5)
        self.assertEqual(result.case_states, {"a": "scored", "b": "candidate_budget"})
        self.assertEqual((result.spent_microusd, result.reserved_microusd), (0, 10))
        self.assertEqual(self.calls, {("generate", "a"): 1, ("grade", "a"): 1})
        self.assertEqual(await self.register(store=Evaluator(self.path), runner=generate,
                                             grader=grade, budget_microusd=10), result)
        self.assertEqual(sum(self.calls.values()), 2)

    async def test_candidate_uncertainty_survives_blocked_and_running_grader(self):
        suite = self.make_suite([self.one])
        first = await self.register(suite=suite, runner=lambda *args: CandidateOutput("1"),
                                    budget_microusd=5)
        self.assertEqual((first.case_states["a"], first.spent_microusd, first.reserved_microusd),
                         ("grader_budget", 0, 5))
        store = Evaluator(self.path)
        entered, release = asyncio.Event(), asyncio.Event()

        async def grade(case, text):
            entered.set()
            await release.wait()
            return Grade(1, 2)

        worker = asyncio.create_task(self.register(store=store, suite=suite, grader=grade,
                                                   budget_microusd=9))
        await asyncio.wait_for(entered.wait(), 1)
        in_flight = await self.register(store=Evaluator(self.path), suite=suite)
        self.assertEqual((in_flight.case_states["a"], in_flight.reserved_microusd),
                         ("grader_running", 9))
        release.set()
        final = await worker
        self.assertEqual((final.status, final.spent_microusd, final.reserved_microusd),
                         ("complete", 2, 5))
        self.assertEqual(Evaluator(self.path).report("m", "v1", suite), final)

    async def test_missing_free_usage_costs_zero(self):
        result = await self.register(runner=lambda *args: CandidateOutput("1"),
                                     grader=lambda *args: Grade(1), budget_microusd=0,
                                     candidate_bound=0, grader_bound=0)
        self.assertEqual((result.status, result.spent_microusd, result.reserved_microusd),
                         ("complete", 0, 0))

    async def test_grader_overrun_is_debited_before_next_candidate(self):
        result = await self.register(budget_microusd=10, grader=lambda *args: Grade(1, 15))
        self.assertEqual(result.case_states, {"a": "grader_error", "b": "candidate_budget"})
        self.assertEqual((result.spent_microusd, result.reserved_microusd), (18, 0))
        self.assertEqual(self.calls, {("m", "v1", "a"): 1})

    async def test_bound_violation_records_reported_spend(self):
        result = await self.register(runner=lambda *args: CandidateOutput("1", 8),
                                     budget_microusd=10, candidate_bound=5)
        self.assertEqual((result.spent_microusd, result.reserved_microusd), (8, 0))
        self.assertEqual(result.case_states, {"a": "candidate_error", "b": "candidate_budget"})
        self.assertFalse(result.measurements)
        self.assertFalse(self.calls)

    async def test_malformed_grades_preserve_known_cost(self):
        result = await self.register(grader=lambda c, t: Grade(float("nan"), 2))
        self.assertEqual(set(result.case_states.values()), {"grader_error"})
        self.assertEqual((result.spent_microusd, result.reserved_microusd), (10, 0))
        self.assertFalse(result.measurements)

    async def test_settings_and_case_contents_change_fingerprint(self):
        settings = {"temperature": 0, "options": ["a"]}
        suite = self.make_suite([self.one], grader_settings=settings)
        settings["options"].append("b")
        identical = self.make_suite([self.one], grader_settings={"options": ["a"], "temperature": 0})
        self.assertEqual(suite.fingerprint, identical.fingerprint)
        self.assertEqual(suite.grader_settings["options"], ("a",))
        for changed in (
            self.make_suite([self.one], grader_settings=settings),
            self.make_suite([self.one], inference_settings={"temperature": 0}),
            self.make_suite([self.two]),
            EvaluationSuite("unit", "v1", [self.one], "exact", "v2"),
        ):
            self.assertNotEqual(suite.fingerprint, changed.fingerprint)
        await self.register(suite=suite)
        await self.register(suite=self.make_suite([self.one], grader_settings=settings))
        self.assertEqual(sum(self.calls.values()), 4)

    async def test_invalid_bound_is_rejected_before_adapter_call(self):
        for bad in (-1, 0.5, True, lambda *args: -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                await self.register(candidate_bound=bad)
        self.assertFalse(self.calls)
