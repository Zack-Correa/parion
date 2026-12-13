from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from parion import (Embedding, FlowCase, FlowPolicy, InferenceOptimizer, ModelProfile,
                    OptimizationPolicy, Outcome, PolicyUnsatisfied, Request, Workload)
from parion.optimization_policy import fit
from parion.validation import required_independent_clusters


def cohort(split, n=80):
    return [Workload(f"{split}-{i}", "extract", cluster_id=f"family-{split}-{i}") for i in range(n)]


def observed(cases, *, reference_cost=100, candidate_cost=50):
    return {(c.case_id, key): Outcome(True, cost, 10)
            for c in cases for key, cost in (("reference", reference_cost), ("economy", candidate_cost))}


def new_optimizer(**options):
    return InferenceOptimizer(reference=ModelProfile("reference", "r1"),
                              candidates=[ModelProfile("economy", "r1")],
                              rubric="synthetic-v1", workload_scope="fixtures-v1",
                              policy=OptimizationPolicy(**options))


def calibrated(cases=None, **options):
    optimizer = new_optimizer(**options)
    cases = cohort("train") if cases is None else cases
    optimizer.add_evidence(cases, observed(cases), header=optimizer.evidence_header(), source="train")
    return optimizer


class HoldoutTests(unittest.IsolatedAsyncioTestCase):
    async def test_conservative_freeze_then_evaluate_uses_new_pairs_and_does_not_refit(self):
        opt = calibrated()
        self.assertEqual(opt.plan["default"], "economy")
        self.assertEqual(opt.plan["quality_comparisons"], 1)
        self.assertFalse(opt.plan["activated"])
        self.assertEqual(opt.select(Request("x")).profile.id, "reference")
        test = cohort("test")
        before = opt.export_evidence()
        frozen = opt.freeze_plan(test)
        self.assertEqual(set(frozen["selections"].values()), {"economy"})
        frozen["criteria"]["max_quality_loss"] = 1
        result = await opt.validate_plan(observed(test, candidate_cost=60), header=opt.evidence_header(),
                                         source="offline-holdout")
        self.assertEqual(result["status"], "independently_validated")
        self.assertEqual(result["aggregate"]["selected"]["losses"], 0)
        self.assertEqual(result["aggregate"]["selected"]["independent_clusters"], 80)
        self.assertAlmostEqual(result["aggregate"]["selected"]["upper_quality_loss"],
                               1 - .025**(1/80))
        self.assertEqual(opt.export_evidence(), before)
        self.assertEqual(opt.select(Request("x")).profile.id, "economy")
        report = opt.report(projection_submissions=10)
        self.assertEqual(report["headline_basis"], "holdout")
        self.assertEqual(report["projected_net_savings_microusd"], [400, 400])
        self.assertEqual(report["paired_calibration"]["selected"]["cost_per_accept_microusd"], 50)
        self.assertEqual(report["paired_holdout"]["selected"]["cost_per_accept_microusd"], 60)

    async def test_overlap_and_reinspection_rejected_before_and_after_refit(self):
        opt = calibrated(max_validation_looks=2)
        train = cohort("train")
        with self.assertRaisesRegex(ValueError, "overlap"):
            opt.freeze_plan([replace(train[0], cluster_id="unrelated")])
        with self.assertRaisesRegex(ValueError, "overlap"):
            opt.freeze_plan([replace(train[0], case_id="new")])
        test = cohort("holdout")
        opt.freeze_plan(test)
        with self.assertRaisesRegex(ValueError, "holdout"):
            opt.add_evidence([replace(test[0], case_id="other-case")], {},
                             header=opt.evidence_header(), source="leak")
        rows = observed(test)
        for c in test[:30]:
            rows[c.case_id, "economy"] = Outcome(False, 50, 9)
        result = await opt.validate_plan(rows, header=opt.evidence_header(), source="holdout")
        self.assertEqual((result["status"], result["reason"]), ("not_qualified", "quality_loss"))
        self.assertEqual(opt.select(Request("x")).profile.id, "reference")
        with self.assertRaises(ValueError):
            await opt.validate_plan(observed(test), header=opt.evidence_header(), source="retry")
        new = cohort("train-more", 1)
        opt.add_evidence(new, observed(new), header=opt.evidence_header(), source="new-calibration")
        self.assertEqual(opt.plan["validation"]["status"], "incompatible")
        with self.assertRaisesRegex(ValueError, "holdout"):
            opt.freeze_plan([replace(test[0], case_id="renamed")])
        fresh = cohort("fresh", 100)
        opt.freeze_plan(fresh)
        result = await opt.validate_plan(observed(fresh), header=opt.evidence_header(), source="second-study")
        self.assertEqual(result["status"], "independently_validated")

    async def test_unplanned_next_look_cannot_reactivate_conservative_downgrade(self):
        opt = calibrated()
        test = cohort("first")
        opt.freeze_plan(test)
        await opt.validate_plan(observed(test), header=opt.evidence_header(), source="first")
        extra = cohort("train-extra", 1)
        opt.add_evidence(extra, observed(extra), header=opt.evidence_header(), source="changed")
        fresh = cohort("second")
        opt.freeze_plan(fresh)
        result = await opt.validate_plan(observed(fresh), header=opt.evidence_header(), source="second")
        self.assertEqual(result["reason"], "prespecified_validation_looks_exhausted")
        self.assertEqual(result["status"], "exploratory")
        self.assertFalse(opt.plan["activated"])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "snapshot.json"
            opt.save_plan(path)
            self.assertEqual(new_optimizer().load_plan(path), opt.plan)

    async def test_cluster_pseudoreplication_and_missing_metadata_cannot_validate(self):
        opt = calibrated()
        test = [replace(c, cluster_id="one") for c in cohort("test")]
        opt.freeze_plan(test)
        result = await opt.validate_plan(observed(test), header=opt.evidence_header(), source="replicates")
        self.assertEqual(result["reason"], "insufficient_clusters")
        self.assertEqual(result["aggregate"]["selected"]["independent_clusters"], 1)
        opt = calibrated()
        test = [replace(c, cluster_id=None) for c in cohort("unknown")]
        opt.freeze_plan(test)
        result = await opt.validate_plan(observed(test), header=opt.evidence_header(), source="unknown")
        self.assertEqual((result["status"], result["reason"]), ("incomplete", "cluster_independence_unknown"))
        self.assertFalse(opt.plan["activated"])

    async def test_modes_and_zero_confidence_are_explicit(self):
        for mode, pre, post in (("conservative", False, False), ("report_only", False, False),
                                ("exploratory", True, True)):
            opt = calibrated(adoption_mode=mode, confidence=0)
            self.assertEqual(opt.plan["activated"], pre)
            if not pre:
                with self.assertRaises(PolicyUnsatisfied):
                    opt.select(Request("x"), session=("economy", "r1"))
            test = cohort("test")
            opt.freeze_plan(test)
            result = await opt.validate_plan(observed(test), header=opt.evidence_header(), source="fixture")
            self.assertEqual(result["status"], "exploratory")
            self.assertEqual(opt.plan["activated"], post)
        opt = calibrated(adoption_mode="report_only")
        test = cohort("test")
        opt.freeze_plan(test)
        result = await opt.validate_plan(observed(test), header=opt.evidence_header(), source="fixture")
        self.assertEqual(result["status"], "independently_validated")
        self.assertEqual(opt.select(Request("x")).profile.id, "reference")

    async def test_holdout_coverage_headers_and_economic_gate(self):
        cases = cohort("test")
        for scenario in ("partial", "unpriced", "minimum_gain", "wrong_header"):
            opt = calibrated()
            opt.freeze_plan(cases)
            header = opt.evidence_header()
            rows = observed(cases, candidate_cost=99 if scenario == "minimum_gain" else 50)
            if scenario == "partial":
                del rows[cases[0].case_id, "reference"]
            elif scenario == "unpriced":
                rows[cases[0].case_id, "economy"] = Outcome(True, None, 10)
            elif scenario == "wrong_header":
                header["rubric"] = "different"
            result = await opt.validate_plan(rows, header=header, source="fixture")
            expected = {"partial": "incomplete", "wrong_header": "incompatible"}.get(scenario, "not_qualified")
            self.assertEqual(result["status"], expected, scenario)
            self.assertFalse(opt.plan["activated"])

    async def test_manifest_reloaded_and_decisions_rechecked_at_both_stages(self):
        opt = calibrated()
        test = [replace(c, embedding=Embedding("fixture", [1, 1])) for c in cohort("test")]
        opt.freeze_plan(test)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            opt.save_plan(path)
            resumed = new_optimizer()
            resumed.load_plan(path)
            await resumed.validate_plan(observed(test), header=resumed.evidence_header(), source="holdout")
            resumed.save_plan(path)
            loaded = new_optimizer()
            self.assertEqual(loaded.load_plan(path), resumed.plan)
            with self.assertRaises(ValueError):
                loaded.add_evidence([replace(test[0], case_id="copy")], {},
                                    header=loaded.evidence_header(), source="leak")
            payload = json.loads(path.read_text())
            payload["validation_study"]["receipt"]["outcomes"]["test-0"]["economy"]["accepted"] = False
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "validation"):
                new_optimizer().load_plan(path)

    async def test_served_mismatch_revokes_validation(self):
        opt = calibrated()
        cases = cohort("test")
        opt.freeze_plan(cases)
        await opt.validate_plan(observed(cases), header=opt.evidence_header(), source="fixture")
        chosen = opt.select(Request("x"))
        opt.observe(chosen, request_id="drift", accepted=True, cost_microusd=3, elapsed_ms=10,
                    actual_config=("economy", "new"))
        self.assertEqual(opt.plan["validation"]["status"], "incompatible")
        self.assertEqual(opt.select(Request("x")).profile.id, "reference")
        with self.assertRaisesRegex(ValueError, "identities"):
            opt.freeze_plan(cohort("another"))

    async def test_frozen_knn_and_out_of_distribution_behavior_remain_exploratory(self):
        opt = InferenceOptimizer(reference=ModelProfile("high", "1"),
                                 candidates=[ModelProfile("mid", "1"), ModelProfile("low", "1")],
                                 rubric="grade", workload_scope="fixture",
                                 policy=OptimizationPolicy(allow_experimental=True, neighbors=48,
                                                           max_quality_loss=.2))
        train = [replace(c, embedding=Embedding("encoder-v1", (1, 0) if i % 2 else (0, 1)))
                 for i,c in enumerate(cohort("train", 120))]
        rows = {(c.case_id, k): Outcome(k != "low" or c.embedding.values == (1, 0), cost, 5)
                for c in train for k,cost in (("high", 100), ("mid", 60), ("low", 10))}
        opt.add_evidence(train, rows, header=opt.evidence_header(), source="synthetic")
        self.assertEqual(opt.plan["strategy"], "knn")
        test = [replace(c, embedding=train[i].embedding) for i,c in enumerate(cohort("test"))]
        test[0] = replace(test[0], workflow="unknown")
        test[1] = replace(test[1], embedding=Embedding("another-space", (1, 0)))
        frozen = opt.freeze_plan(test)
        self.assertEqual([frozen["selections"][c.case_id] for c in test[:4]], ["high", "high", "mid", "low"])
        rows = {(c.case_id, key): Outcome(True, {"high": 100, "mid": 60, "low": 10}[key], 5)
                for c in test for key in {"high", frozen["selections"][c.case_id]}}
        result = await opt.validate_plan(rows, header=opt.evidence_header(), source="synthetic-holdout")
        self.assertEqual(result["status"], "exploratory")
        self.assertFalse(opt.plan["activated"])

    async def test_workflow_guarantee_needs_independent_local_support(self):
        cases = [replace(c, workflow="a" if i < 120 else "b") for i,c in enumerate(cohort("train", 240))]
        opt = calibrated(cases, require_workflow_quality=True)
        test = [replace(c, workflow="a" if i else "b") for i,c in enumerate(cohort("test"))]
        opt.freeze_plan(test)
        result = await opt.validate_plan(observed(test), header=opt.evidence_header(), source="fixture")
        self.assertEqual(result["quality_comparisons"], 3)
        self.assertFalse(result["workflow_metrics"]["b"]["selected"]["eligible"])
        self.assertFalse(opt.plan["activated"])
        richer = [replace(c, workflow="a" if i < 120 else "b") for i,c in enumerate(cohort("test", 240))]
        opt = calibrated(cases, require_workflow_quality=True)
        opt.freeze_plan(richer)
        await opt.validate_plan(observed(richer), header=opt.evidence_header(), source="fixture")
        self.assertEqual(opt.select(Request("x"), workflow="a").profile.id, "economy")
        self.assertEqual(opt.select(Request("x"), workflow="unseen").profile.id, "reference")


class QualificationTests(unittest.TestCase):
    def test_zero_discordance_estimator_and_boundary(self):
        for margin, confidence, m, expected in ((.05, .95, 1, 72), (.05, .95, 4, 99),
                                                (.1, .95, 1, 36), (.1, .95, 4, 49)):
            n = required_independent_clusters(margin, confidence, m)
            self.assertEqual(n, expected)
            alpha = (1-confidence)/(2*m)
            self.assertLessEqual(1 - alpha**(1/n), margin)
            self.assertGreater(1 - alpha**(1/(n-1)), margin)
        self.assertIsNone(required_independent_clusters(0))

    def test_all_repeated_cases_in_family_contribute_one_worst_paired_outcome(self):
        cases = {c.case_id: c for c in cohort("cluster", 20)}
        rows = {k: {"reference": Outcome(True, 100, 1), "economy": Outcome(True, 50, 1)} for k in cases}
        for i in range(200):
            c = Workload(f"replicate-{i}", "extract", cluster_id="family-cluster-0")
            cases[c.case_id] = c
            rows[c.case_id] = {"reference": Outcome(i == 0, 100, 1), "economy": Outcome(i != 0, 50, 1)}
        policy = OptimizationPolicy(max_quality_loss=.5)
        result = fit("reference", ("economy",), policy, cases, rows)
        m = result["alternatives"]["economy"]
        self.assertEqual((m["samples"], m["independent_clusters"]), (220, 20))
        self.assertEqual((m["clusters_with_any_loss"], m["clusters_with_all_gains"]), (1, 0))
        self.assertGreater(m["upper_quality_loss"], .05)
        self.assertLess(m["quality_loss"], 0)

    def test_fixed_downgrade_pays_back_setup_and_requires_savings_per_accept(self):
        cases = cohort("econ", 10)
        rows = observed(cases)
        for extra, expected in ((dict(setup_microusd=1000), "reference"),
                                (dict(setup_microusd=1000, expected_submissions=10), "reference"),
                                (dict(setup_microusd=1000, expected_submissions=100), "economy"),
                                (dict(extra_per_submission_microusd=49), "reference")):
            opt = new_optimizer(confidence=0, **extra)
            opt.add_evidence(cases, rows, header=opt.evidence_header(), source="fixture")
            self.assertEqual(opt.plan["default"], expected)
        for c in cases[:6]:
            rows[c.case_id, "economy"] = Outcome(False, 50, 10)
        for objective in ("cost", "cost_per_accept"):
            opt = new_optimizer(objective=objective, confidence=0, max_quality_loss=1)
            opt.add_evidence(cases, rows, header=opt.evidence_header(), source="fixture")
            self.assertEqual(opt.plan["default"], "reference")
            self.assertEqual(opt.plan["alternatives"]["economy"]["amortized_cost_per_accept_microusd"], 125)

    def test_flow_exact_admission_uses_independent_families_and_simultaneous_bounds(self):
        a, b = ("economy", "1"), ("ref", "1")
        rows = [FlowCase(str(i), {a: True, b: True}, cluster_id=f"family-{i}") for i in range(80)]
        policy = FlowPolicy("single", tuple(rows), min_quality=.8, reference=b, max_quality_loss=.1)
        m = policy.assess(a)
        self.assertEqual(m.independent_clusters, 80)
        self.assertAlmostEqual(m.lower_quality, (.05/3)**(1/80))
        self.assertAlmostEqual(m.upper_quality_loss, 1 - (.05/6)**(1/80))
        self.assertTrue(m.eligible)
        for group in ("same-family", None):
            m = replace(policy, cases=tuple(replace(c, cluster_id=group) for c in rows)).assess(a)
            self.assertFalse(m.eligible)
            self.assertEqual(m.reason, "insufficient_clusters")

    def test_disabled_experimental_strategies_do_not_add_comparisons(self):
        cases = {c.case_id: c for c in cohort("train")}
        rows = {c: {"reference": Outcome(True, 100, 5), "economy": Outcome(True, 50, 5)} for c in cases}
        policy = OptimizationPolicy(neighbors=3)
        fixed = fit("reference", ("economy",), policy, cases, rows)
        self.assertEqual(fixed["quality_comparisons"], 1)
        self.assertEqual(set(fixed["strategy_metrics"]), {"fixed"})
        with self.assertRaisesRegex(ValueError, "experimental"):
            InferenceOptimizer(reference=ModelProfile("a", "r1"), candidates=[ModelProfile("b", "r1")],
                               rubric="grade", workload_scope="scope", recovery_paths=["b"])
