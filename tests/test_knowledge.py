"""Contracts for an installed empirical prior, including its authority boundaries."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from parion import (InferenceConfig, InferenceOptimizer, ModelProfile, OptimizationPolicy,
                    Outcome, PolicyUnsatisfied, Request, Task, Workload)
from parion.knowledge import historical_observations, historical_studies


def profiles(model="gpt-5.6-sol", provider="personal-codex"):
    return [ModelProfile(e, model, execution=InferenceConfig(provider, model, "model_reasoning_effort", e),
                         input_price=100, output_price=300, cache_read_price=10,
                         max_input_tokens=500, max_output_tokens=500, context_window=600)
            for e in ("high", "low")]


def setup(mode="best_effort", *, catalog=None, policy=None, **kwargs):
    high, low = catalog or profiles()
    args = dict(rubric="own-tests", workload_scope="application-v3", workload_kind="python_patch",
                reference=high, candidates=[low], policy=OptimizationPolicy(adoption_mode=mode, **(policy or {})))
    return InferenceOptimizer(**(args | kwargs))


class HistoricalKnowledgeTests(unittest.TestCase):
    def test_normal_selection_and_local_provenance(self):
        opt = setup()
        decision = opt.select(Request("patch", task=Task.IMPLEMENTATION))
        self.assertEqual(decision.profile.id, "low")
        self.assertEqual(decision.reason, "historical_prior:python-patches:unverified_locally")
        prior = opt.bundled_evidence["empirical_prior"]
        self.assertEqual((prior["cases"], prior["losses"], prior["gains"]), (6, 0, 0))
        self.assertEqual(prior["applicability"], "host_declared_workload_similarity")
        self.assertFalse(prior["revision_attested"])
        self.assertFalse(opt.plan["activated"])
        self.assertFalse(opt.export_evidence()["outcomes"])
        for mode in ("conservative", "exploratory", "report_only"):
            self.assertEqual(setup(mode).select(Request("code")).profile.id, "high")

    def test_partial_match_negative_results_and_unknown_prices(self):
        high, low = profiles()
        for opt in [setup(workload_kind=None), setup(workload_kind="translation"),
                    setup(use_bundled_evidence=False), setup(catalog=profiles("gpt-5.6-luna")),
                    setup(catalog=profiles(provider="other")),
                    setup(catalog=(high, replace(low, revision="immutable-other"))),
                    setup(catalog=(high, replace(low, execution=replace(low.execution, generation_parameters={"top_p": 1})))),
                    setup(candidates=[low, replace(low, id="duplicate")]),
                    setup(catalog=(high, replace(low, output_price=None))),
                    setup(policy={"min_cases": 7}), setup(policy={"min_relative_gain": .99}),
                    setup(policy={"require_workflow_quality": True}),
                    setup(workload_kind="exact_json", catalog=profiles(provider="codex-chatgpt"))]:
            with self.subTest(prior=opt.bundled_evidence["empirical_prior"]):
                self.assertEqual(opt.select(Request("work")).profile.id, "high")
        self.assertEqual(setup(catalog=profiles("gpt-5.6-luna")).bundled_evidence["empirical_prior"]["reason"],
                         "observed_quality_loss")

    def test_runtime_constraints_are_final(self):
        high, low = profiles()
        opt = setup(catalog=(replace(high, capabilities={"json"}), low))
        for request in (Request("r", output_contract="json"), Request("r", required={"json"}),
                        Request("r", input_tokens=30, cache_read_tokens=20), Request("r", task=Task.BRAINSTORM)):
            self.assertEqual(opt.select(request).profile.id, "high")
        warm = Request("r", input_tokens=30, cache_read_tokens=20)
        self.assertEqual(opt.select(warm, session=("low",low.revision)).profile.id, "low")
        self.assertEqual(opt.select(warm, session=("high",high.revision)).profile.id, "high")
        for request, kw in [(Request("r", input_tokens=499, max_output_tokens=400), {}),
                            (Request("r", input_tokens=500, max_output_tokens=50), {"max_cost_microusd": 0}),
                            (Request("r"), {"max_cost_microusd": 1})]:
            with self.assertRaises(PolicyUnsatisfied):
                opt.select(request, **kw)
        with self.assertRaises(PolicyUnsatisfied):
            setup(policy={"max_latency_ms": 10}).select(Request("r"))

    def test_fresh_local_results_and_failures_supersede_prior(self):
        opt = setup()
        request = Request("patch")
        decision = opt.select(request)
        opt.observe(decision, request_id="one", accepted=False, elapsed_ms=100, cost_microusd=None)
        self.assertEqual(opt.select(request).profile.id, "high")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"plan.json"
            opt.save_plan(path, include_serving=False)
            fresh = setup()
            fresh.load_plan(path)
            self.assertEqual(fresh.select(request).profile.id, "high")
            with self.assertRaises(ValueError):
                setup(workload_kind="exact_json").load_plan(path)
        opt = setup()
        opt.add_evidence([Workload("a","application")], {("a","high"):Outcome(True, 1, 1)},
                         header=opt.evidence_header(), source="local")
        self.assertEqual(opt.select(request).profile.id, "high")
        self.assertEqual(len(opt.export_evidence()["outcomes"]), 1)

    def test_archive_units_linkage_missing_values_and_opt_out(self):
        archive = historical_observations()
        examples = archive["classifier_examples"]
        self.assertEqual(sum(x["split"] == "validation" for x in examples), 24)
        self.assertEqual(len(examples), 104)
        rows = archive["events"]
        self.assertEqual(len({r["id"] for r in rows}), 5582)
        self.assertEqual(sum(r["unit"]=="individual" for r in rows), 4244)
        self.assertEqual(len({(r["study"],r["case"],r["split"],r["arm"]) for r in archive["outcomes"]}), 2287)
        paths = {r["path"] for r in archive["outcomes"] if "path" in r}
        for row in rows:
            self.assertNotIn("usd", row)
            if row["unit"] == "path_pointer":
                self.assertIn(row["path"], paths)
                self.assertNotIn("accepted",row)
                self.assertNotIn("input",row)
        ids = {"study", "role", "unit", "split", "tier", "complexity", "effort"}
        for data in (rows, archive["outcomes"]):
            for row in data:
                for name in ("id", "case", "arm", "path", "variant", "family", "stimulus"):
                    if name in row:
                        self.assertRegex(row[name], r"^[0-9a-f]{24}$")
                for name, value in row.items():
                    if name not in ids | {"id", "case", "arm", "path", "variant", "family", "stimulus"}:
                        self.assertIn(type(value), (int, float, bool))
        compute_cases = {r["path"]:r["case"] for r in archive["outcomes"] if r["study"]=="compute-paths"}
        self.assertEqual(len(set(compute_cases.values())), 8)
        self.assertTrue(all(compute_cases[r["path"]] == r["case"] for r in rows if r["study"]=="compute-paths"))
        finals = [r for r in rows if r["study"]=="graded-programming"]
        self.assertEqual(sum(not r["receipt"] for r in finals), 7)
        self.assertTrue(all("output" not in r for r in finals if not r["receipt"]))
        self.assertEqual(len(historical_studies()), 29)
        self.assertEqual(sum(v["paired_comparisons"] for v in historical_studies().values()), 12129)
        with patch("parion.knowledge._index", side_effect=AssertionError("unexpected read")):
            self.assertEqual(setup(use_bundled_evidence=False).select(Request("work")).profile.id, "high")
        with patch("parion.knowledge._index", side_effect=ValueError("damaged")):
            self.assertEqual(setup().select(Request("work")).profile.id, "high")
