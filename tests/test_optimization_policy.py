import json
import unittest
from dataclasses import replace

from parion.flows import Embedding
from parion.optimization_policy import (
    OptimizationPolicy, Outcome, Workload, fit, local_choice,
)


def corpus():
    cases = {}
    results = {}
    for i in range(8):
        c = str(i)
        easy = i < 4
        cases[c] = Workload(c, "lookup" if easy else "analysis",
                            Embedding("encoder/1", [1, 0] if easy else [0, 1]), cluster_id=c)
        results[c] = {
            "large": Outcome(True, 100, 200, 30),
            "medium": Outcome(True, 60, 120, 15),
            "small": Outcome(easy, 10, 40, 2),
        }
    return cases, results


REF = "large"
CANDIDATES = ("small", "medium")
EXPLORE = OptimizationPolicy(adoption_mode="exploratory", allow_experimental=True, confidence=0, min_cases=3, max_quality_loss=0)


class OptimizationPolicyTests(unittest.TestCase):
    def test_fixed_and_reference_win_without_a_benefit_from_routing(self):
        cases, results = corpus()
        single = {k: replace(v, workflow="main") for k, v in cases.items()}
        plan = fit(REF, CANDIDATES, EXPLORE, single, results)
        self.assertEqual((plan["strategy"], plan["default"]), ("fixed", "medium"))
        self.assertEqual(plan["alternatives"]["small"]["upper_quality_loss"], 0.5)
        self.assertEqual(plan["alternatives"]["small"]["reason"], "quality_loss")
        for r in results.values():
            r["medium"] = r[REF]
        tied = fit(REF, CANDIDATES, EXPLORE, single, results)
        self.assertEqual((tied["strategy"], tied["default"]), ("reference", REF))

    def test_uncertainty_can_retain_reference_and_remains_serializable(self):
        cases, results = corpus()
        plan = fit(REF, CANDIDATES, replace(EXPLORE, confidence=0.95), cases, results)
        self.assertEqual(plan["strategy"], "reference")
        self.assertGreater(plan["alternatives"]["medium"]["upper_quality_loss"], 0)
        self.assertEqual(plan["alternatives"][REF]["upper_quality_loss"], 0)
        self.assertEqual(plan, json.loads(json.dumps(plan, allow_nan=False)))
        self.assertEqual(fit(REF, (), EXPLORE, {}, {})["strategy"], "reference")

    def test_workflow_specific_reduction_and_fixed_only_control(self):
        cases, results = corpus()
        plan = fit(REF, CANDIDATES, EXPLORE, cases, results)
        self.assertEqual(plan["strategy"], "workflow")
        self.assertEqual(plan["workflows"], {"lookup": "small"})
        self.assertEqual(plan["default"], "medium")
        self.assertEqual(plan["strategy_metrics"]["workflow"]["objective_value"], 35)
        self.assertEqual(local_choice(plan, REF, EXPLORE, cases, results,
                                      "unseen", None)[0], "medium")
        fixed = fit(REF, CANDIDATES, replace(EXPLORE, fixed_only=True), cases, results)
        self.assertEqual((fixed["strategy"], fixed["default"]), ("fixed", "medium"))

    def test_missing_cases_and_telemetry_cannot_win_on_easy_subset(self):
        cases, results = corpus()
        for i in range(4, 8):
            del results[str(i)]["small"]
        results["3"]["medium"] = replace(results["3"]["medium"], reasoning_tokens=None)
        policy = replace(EXPLORE, objective="reasoning_tokens", fixed_only=True)
        plan = fit(REF, CANDIDATES, policy, cases, results)
        self.assertEqual(plan["strategy"], "reference")
        self.assertEqual(plan["alternatives"]["small"]["reason"], "incomplete_pairs")
        self.assertEqual(plan["alternatives"]["medium"]["reason"], "unknown_objective")
        self.assertIsNone(plan["alternatives"]["medium"]["mean_reasoning_tokens"])
        results["3"]["medium"] = replace(results["3"]["medium"], reasoning_tokens=0)
        self.assertEqual(fit(REF, CANDIDATES, policy, cases, results)["default"], "medium")
        del results["7"][REF]
        self.assertEqual(fit(REF, CANDIDATES, policy, cases, results)["strategy"], "reference")

    def test_conflicting_workflows_can_each_use_a_different_candidate(self):
        cases, results = corpus()
        for c, r in results.items():
            r["medium"] = replace(r["medium"], accepted=cases[c].workflow == "analysis")
        plan = fit(REF, CANDIDATES, EXPLORE, cases, results)
        self.assertEqual(plan["default"], REF)
        self.assertEqual(plan["workflows"], {"analysis": "medium", "lookup": "small"})
        self.assertEqual(plan["strategy_metrics"]["workflow"]["acceptance_rate"], 1)

    def test_latency_uses_validation_penalty_and_envelope_uses_raw_tail(self):
        cases, results = corpus()
        for r in results.values():
            r["small"] = Outcome(False, 10, 1, 1)
        policy = replace(EXPLORE, objective="latency", max_quality_loss=1, fixed_only=True)
        for penalty in (None, 500):
            plan = fit(REF, CANDIDATES, replace(policy, failure_penalty_ms=penalty), cases, results)
            self.assertEqual(plan["default"], "medium")
            self.assertEqual(plan["alternatives"]["small"]["mean_validated_ms"], penalty)
        # One large observation is the nearest-rank p95 for eight submissions.
        results["0"]["medium"] = replace(results["0"]["medium"], elapsed_ms=999)
        envelope = replace(EXPLORE, objective="envelope", max_latency_ms=250, fixed_only=True)
        plan = fit(REF, CANDIDATES, envelope, cases, results)
        self.assertEqual(plan["default"], REF)
        self.assertEqual(plan["alternatives"]["medium"]["reason"], "latency_ceiling")

    def test_local_backend_requires_improvement_and_falls_back_on_unknown_queries(self):
        cases, results = corpus()
        cases = {c: replace(w, workflow="shared") for c, w in cases.items()}
        policy = replace(EXPLORE, neighbors=3)
        plan = fit(REF, CANDIDATES, policy, cases, results)
        self.assertEqual(plan["strategy"], "knn")
        for query, expected in ((cases["0"].embedding, "small"), (cases["7"].embedding, "medium"),
                                (None, REF), (Embedding("other", [1, 0]), REF)):
            self.assertEqual(local_choice(plan, REF, policy, cases, results, "shared", query)[0],
                             expected)
        with self.assertRaises(ValueError):
            local_choice(plan, REF, policy, cases, results, "shared", Embedding("encoder/1", [1]))
        unique = {c: replace(w, embedding=Embedding("isolated-" + c, [1])) for c, w in cases.items()}
        self.assertEqual(fit(REF, CANDIDATES, policy, unique, results)["strategy"], "fixed")

    def test_minimum_gain_prefers_fixed_and_neighborhood_overhead_can_erase_savings(self):
        cases, results = corpus()
        for r in results.values():
            r["small"] = replace(r["small"], cost_microusd=59)
        plan = fit(REF, CANDIDATES, EXPLORE, cases, results)
        self.assertEqual(plan["strategy"], "fixed")
        plan = fit(REF, CANDIDATES, replace(EXPLORE, min_relative_gain=0), cases, results)
        self.assertEqual(plan["strategy"], "workflow")

        cases, results = corpus()
        cases = {c: replace(w, workflow="shared") for c, w in cases.items()}
        for options in ({"knn_overhead_microusd": 26},
                        {"knn_overhead_ms": 150, "max_latency_ms": 200}):
            policy = replace(EXPLORE, neighbors=3, **options)
            plan = fit(REF, CANDIDATES, policy, cases, results)
            self.assertEqual(plan["strategy"], "fixed")
            self.assertIn("exploratory", plan["strategy_metrics"]["knn"]["evaluation"])

    def test_global_gain_cannot_hide_harm_on_a_supported_workflow(self):
        cases, results = corpus()
        # The cheap configuration fails on three of eight cases, all in one workflow.
        results["7"]["small"] = replace(results["7"]["small"], accepted=True)
        policy = replace(EXPLORE, max_quality_loss=0.4)
        plan = fit(REF, ("small",), policy, cases, results)
        metric = plan["alternatives"]["small"]
        self.assertEqual(metric["reason"], "workflow_quality_loss")
        self.assertEqual(metric["unsafe_workflows"], ["analysis"])
        self.assertEqual(plan["default"], REF)
        self.assertEqual(plan["workflows"], {"lookup": "small"})
        self.assertEqual(local_choice(plan, REF, policy, cases, results, "analysis", None)[0], REF)
        fixed = fit(REF, ("small",), replace(policy, fixed_only=True), cases, results)
        self.assertEqual(fixed["default"], REF)

    def test_serialized_embedding_round_trip_is_exact(self):
        v = Embedding("encoder", [1, 2, 17])
        serialized = json.loads(json.dumps(v.values))
        self.assertEqual(Embedding(v.space, serialized), v)

    def test_policy_and_input_validation(self):
        for options in ({"confidence": 1}, {"min_cases": False}, {"failure_penalty_ms": float("inf")},
                        {"objective": "envelope"}, {"neighbors": -1}, {"max_quality_loss": 1.1}):
            with self.assertRaises(ValueError):
                OptimizationPolicy(**options)
        with self.assertRaises(ValueError):
            Outcome(True, -1, 1)
        cases, rows = corpus()
        with self.assertRaises(ValueError):
            fit(REF, CANDIDATES, EXPLORE, {}, rows)
        cases["0"] = replace(cases["0"], embedding=Embedding("encoder/1", [1]))
        with self.assertRaises(ValueError):
            fit(REF, CANDIDATES, EXPLORE, cases, rows)


class OptimizationEconomicsTests(unittest.TestCase):
    def report(self, cases, rows, selections, *, served=(), accounts=None, volume=10, overhead=(0, 0)):
        from parion.optimization_report import economics, format_report
        plan = fit(REF, CANDIDATES, EXPLORE, cases, rows)
        result = economics(REF, cases, rows, selections, served, accounts or {}, volume,
                           contextual_overhead=overhead)
        content = format_report(dict(plan=plan, reference=REF, qualification="exploratory",
                                     revalidate=[], **result))
        return result, content

    def test_projection_includes_contextual_cost_and_time_on_every_submission(self):
        cases, rows = corpus()
        result, content = self.report(cases, rows, dict.fromkeys(cases, "medium"),
                                      accounts={"run": {"spent": 120, "reserved": 30}},
                                      overhead=(10, 5))
        paired = result["paired_calibration"]
        self.assertEqual(paired["selected_minus_reference"]["cost_per_accept_microusd"], -30)
        self.assertEqual(paired["selected_minus_reference"]["mean_elapsed_ms"], -75)
        self.assertEqual(result["projected_net_savings_microusd"], [150, 180])
        self.assertEqual(result["break_even_submissions"], [4, 5])
        self.assertIn("upper loss", content)
        self.assertIn("retrieval overhead", content)
        self.assertIn("8/8 workloads", content)

    def test_counterfactual_is_workflow_matched_and_keeps_open_receipt_bounds(self):
        from parion.optimization_report import ServingObservation
        cases, rows = corpus()
        chosen = dict.fromkeys(cases, "medium")
        served = [ServingObservation("q", "lookup", "medium", "v", False, None, 4, 60)]
        accounts = {"run": {"spent": 10, "reserved": 5}}
        result, content = self.report(cases, rows, chosen, served=served, accounts=accounts)
        serving = result["serving"]
        self.assertEqual(serving["estimated_reference_microusd"], 100)
        self.assertEqual(serving["estimated_savings_range_microusd"], [40, 100])
        self.assertEqual(serving["estimated_net_savings_range_microusd"], [25, 90])
        self.assertIn("zero accepted requests", content)
        # A partial-workflow reference mean cannot fill missing observations.
        del rows["3"][REF]
        result, content = self.report(cases, rows, chosen, served=served)
        self.assertIsNone(result["serving"]["estimated_reference_microusd"])
        self.assertEqual(result["projection_status"], "incomplete_workload_coverage")
        self.assertIn("some workloads lack a paired outcome", content)

    def test_projection_treats_zero_accepted_missing_cost_and_nonpositive_gain_separately(self):
        cases, rows = corpus()
        chosen = dict.fromkeys(cases, "medium")
        for r in rows.values():
            r["medium"] = replace(r["medium"], accepted=False)
        result, content = self.report(cases, rows, chosen)
        self.assertIsNone(result["projected_net_savings_microusd"])
        self.assertIn("zero workloads", content)
        self.assertIn("historical acquisition costs", content)
        for r in rows.values():
            r["medium"] = replace(r["medium"], accepted=True, cost_microusd=None)
        result, _ = self.report(cases, rows, chosen)
        self.assertEqual(result["projection_status"], "missing_calibration_charges")
        for r in rows.values():
            r["medium"] = replace(r["medium"], cost_microusd=110)
        result, _ = self.report(cases, rows, chosen)
        self.assertEqual(result["projection_status"], "no_positive_unit_savings")
        self.assertEqual(result["projected_net_savings_microusd"], [-100, -100])
        self.assertIsNone(result["break_even_submissions"])
