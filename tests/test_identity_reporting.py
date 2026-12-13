from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from parion import InferenceOptimizer, ModelProfile, OptimizationPolicy, Outcome, Workload
from parion.optimization_report import economics
from parion.registry import outcome_identity, pricing_identity


class CompatibilityTests(unittest.TestCase):
    def test_presentation_changes_preserve_plan_while_tariffs_only_reuse_quality(self):
        profile = ModelProfile("r", input_price=100)
        def optimizer(p):
            return InferenceOptimizer(reference=p, rubric="v", workload_scope="history=empty",
                                      policy=OptimizationPolicy())
        opt = optimizer(profile)
        w = Workload("one", "flow")
        opt.add_evidence([w], {("one","r"):Outcome(True, 17, 23)},
                         header=opt.evidence_header(), source="versioned suite")
        with TemporaryDirectory() as d:
            path = Path(d)/"plan"
            opt.save_plan(path)
            renamed = optimizer(replace(profile,description="different display text"))
            renamed.load_plan(path)
            changed = replace(profile,input_price=200)
            self.assertEqual(outcome_identity(changed),outcome_identity(profile))
            self.assertNotEqual(pricing_identity(changed),pricing_identity(profile))
            current = optimizer(changed)
            with self.assertRaises(ValueError):
                current.load_plan(path)
            current.import_evidence(opt.export_evidence(),source="old prices")
            data = current.export_evidence()["outcomes"]["one"]["r"]
            self.assertTrue(data["accepted"])
            self.assertEqual(data["elapsed_ms"],23)
            self.assertIsNone(data["cost_microusd"])

    def test_latency_percentiles_preserve_denominator_and_saturated_penalty(self):
        cases = {str(i):Workload(str(i),"x") for i in range(10)}
        rows = {c:{"r":Outcome(int(c)<8, 10, 5)} for c in cases}
        result = economics("r",cases,rows,dict.fromkeys(cases,"r"),[],{},100,penalty_ms=50)
        latency = result["paired_calibration"]["reference"]["latency"]
        self.assertEqual((latency["accepted_n"],latency["submitted_n"]),(8,10))
        self.assertEqual((latency["penalized_median_ms"],latency["penalized_p95_ms"]),(5,50))
        self.assertEqual(latency["accepted_p95_ms"],5)
        self.assertEqual(latency["deadline_completion_rate"],.8)
        self.assertTrue(latency["penalty_saturated"])

    def test_penalized_percentile_attribution(self):
        from parion.optimization_report import _latencies
        for samples, penalty, expected, attribution in [
            ([(False, 10)], 50, 50, "failure_at_penalty"),
            ([(True, 5), (False, 60)], 50, 60, "failure_above_penalty"),
            ([(True, 80), (False, 60)], 50, 80, "accepted"),
            ([(True, 50), (False, 10)], 50, 50, "mixed_tie"),
            ([(True, 60), (False, 60)], 50, 60, "mixed_tie"),
            ([(True, 5)], 50, 5, "accepted"),
            ([], 50, None, "unavailable"),
            ([(False, 10)], None, None, "unavailable"),
        ]:
            with self.subTest(samples=samples, penalty=penalty):
                rows = [Outcome(ok, 1, elapsed) for ok, elapsed in samples]
                data = _latencies(rows, penalty)
                self.assertEqual((data["penalized_p95_ms"], data["p95_attribution"]), (expected, attribution))
                self.assertEqual(data["penalty_saturated"], attribution == "failure_at_penalty")
                self.assertEqual(data["submitted_n"], len(samples))
                self.assertEqual(data["accepted_n"], sum(ok for ok, _ in samples))
