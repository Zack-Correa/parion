from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from parion import (
    InferenceConfig, InferenceOptimizer, ModelProfile, OptimizationPolicy,
    Outcome, PolicyUnsatisfied, Request, Workload,
)


def profile(key, **kwargs):
    return ModelProfile(key, "v1", execution=InferenceConfig("fixture", "host", "effort", key),
                        capabilities={"json"}, max_input_tokens=200, max_output_tokens=50,
                        input_price=1_000_000, output_price=1_000_000, **kwargs)


class OptimizerTest(unittest.TestCase):
    def setUp(self):
        self.ref = profile("high")
        self.low = profile("low")
        self.kw = dict(reference=self.ref, candidates=[self.low], rubric="validator-v1",
                       workload_scope="extract-v1", policy=OptimizationPolicy(adoption_mode="exploratory", confidence=0, min_cases=3))
        self.cases = [Workload(str(i), "extract") for i in range(8)]
        self.rows = {(c.case_id, k): Outcome(True, cost, 15) for c in self.cases
                     for k, cost in [("high", 12), ("low", 4)]}

    def fitted(self, **overrides):
        obj = InferenceOptimizer(**(self.kw | overrides))
        obj.add_evidence(self.cases, self.rows, header=obj.evidence_header(), source="fixture-v1")
        return obj

    def test_saved_plan_in_fresh_host_keeps_economics_and_served_identity(self):
        opt = self.fitted()
        decision = opt.select(Request("extract", output_contract="json"), workflow="extract")
        self.assertEqual(decision.profile.id, "low")
        opt.observe(decision, request_id="call", accepted=True, cost_microusd=4, elapsed_ms=10)
        with TemporaryDirectory() as d:
            path = Path(d) / "p.json"
            opt.save_plan(path)
            other = InferenceOptimizer(**self.kw)
            other.load_plan(path)
            self.assertEqual(other.report(), opt.report())
            report = other.report(projection_submissions=50)
            self.assertEqual(report["serving"]["estimated_savings_range_microusd"], [8, 8])
            self.assertEqual(report["projected_net_savings_microusd"], [400, 400])
            for changed in (dict(rubric="v2"), dict(workload_scope="other"),
                            dict(candidates=[replace(self.low, revision="v2")]),
                            dict(candidates=[replace(self.low, execution=InferenceConfig(
                                "fixture", "host", "effort", "low", generation_parameters={"temperature": .8}))])):
                new = InferenceOptimizer(**(self.kw | changed))
                with self.assertRaises(ValueError):
                    new.load_plan(path)
                self.assertEqual(new.select(Request("")).profile.id, "high")

    def test_observations_never_become_pairs_and_unknown_charges_can_settle(self):
        opt = self.fitted()
        dec = opt.select(Request(""), workflow="extract")
        args = dict(request_id="1", elapsed_ms=30, accepted=False, failure_category="invalid",
                    usage={"cache_read_tokens": 8})
        opt.observe(dec, **args, cost_microusd=None, outstanding_microusd=22)
        self.assertEqual(opt.report()["serving"]["upper_microusd"], 22)
        opt.observe(dec, **args, cost_microusd=8)
        opt.observe(dec, **args, cost_microusd=8)
        self.assertEqual(opt.report()["serving"]["known_microusd"], 8)
        self.assertEqual(opt.report()["serving"]["usage_meters"]["cache_read_tokens"], {"reported": 1, "sum": 8})
        self.assertEqual(opt.plan["alternatives"]["low"]["samples"], 8)
        self.assertIsNone(opt.report()["serving"]["cost_per_accept_range_microusd"])
        opt.observe(dec, request_id="2", accepted=True, actual_config=("low","v2"),
                    cost_microusd=3, elapsed_ms=10)
        self.assertEqual(opt.select(Request("")).profile.id, "high")
        self.assertIn("served_identity_changed", opt.report()["revalidate"])

    def test_import_partial_evidence_and_identity_rejection_is_atomic(self):
        src = self.fitted()
        dst = InferenceOptimizer(**self.kw)
        pack = src.export_evidence()
        del pack["outcomes"]["3"]["low"]
        dst.import_evidence(pack, source="approved offline pack")
        self.assertEqual(dst.plan["default"], "high")
        before = dst.export_evidence()
        pack["header"]["configurations"]["low"] = "changed"
        with self.assertRaises(ValueError):
            dst.import_evidence(pack, source="stale")
        self.assertEqual(dst.export_evidence(), before)

    def test_conservative_session_caps_and_output_contract(self):
        obj = self.fitted(policy=OptimizationPolicy(min_cases=3, confidence=.95))
        self.assertEqual(obj.plan["default"], "high")
        with self.assertRaises(PolicyUnsatisfied):
            obj.select(Request("x", output_contract="audio"))
        with self.assertRaises(PolicyUnsatisfied):
            obj.select(Request(""), session=("low","v1"))
        obj = self.fitted()
        self.assertEqual(obj.select(Request(""), session=("high", "v1")).profile.id, "high")
        with self.assertRaises(PolicyUnsatisfied):
            obj.select(Request("x", input_tokens=20, max_output_tokens=5), max_cost_microusd=24)
        with self.assertRaises(PolicyUnsatisfied):
            self.fitted(policy=OptimizationPolicy(max_latency_ms=10)).select(Request(""))

    def test_verified_whole_path_is_selected_on_evidence_and_recovery_checks_resources(self):
        path = replace(self.low, id="verified")
        obj = InferenceOptimizer(**(self.kw | dict(candidates=[self.low, path], recovery_paths=["verified"],
                                                       policy=replace(self.kw["policy"], allow_experimental=True))))
        rows = {k: replace(v, accepted=k[1] == "high") for k,v in self.rows.items()}
        rows.update({(c.case_id,"verified"): Outcome(True,6,20) for c in self.cases})
        obj.add_evidence(self.cases, rows, header=obj.evidence_header(), source="whole-path")
        req = Request("",input_tokens=20,max_output_tokens=10)
        dec = obj.select(req)
        self.assertEqual(dec.profile.id,"verified")
        self.assertEqual(dec.cost_bound_microusd,60)
        opts = dict(side_effecting=False,accepted=False,attempts_left=1,remaining_ms=50,next_attempt_ms=10,
                    available_microusd=30)
        self.assertEqual(obj.recovery(dec,req,**opts)[1].profile.id,"high")
        for extra in ({"available_microusd":29},{"remaining_ms":9},{"side_effecting":True}):
            self.assertIsNone(obj.recovery(dec,req,**(opts | extra))[1])
        self.assertEqual(obj.select(req,max_cost_microusd=35).profile.id, "high")
