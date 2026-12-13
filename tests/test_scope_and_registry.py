"""Serving gates at the boundary between a fitted plan and an individual request."""
import tempfile
from contextlib import closing
import unittest
from dataclasses import replace
from pathlib import Path

from parion import (CandidateOutput, EvaluationCase, EvaluationSuite, Grade, InferenceOptimizer,
                    Measurement, ModelProfile, OptimizationPolicy, PolicyUnsatisfied, Registry,
                    RegistrationEvaluation, Request, Task)


class ScopeTest(unittest.TestCase):
    def setUp(self):
        p = ModelProfile("reference", capabilities={"json"}, input_price=1, output_price=1,
                         max_input_tokens=100, max_output_tokens=20)
        policy = OptimizationPolicy(confidence=0, min_cases=2, max_latency_ms=50,
                                    adoption_mode="exploratory", allow_experimental=True)
        self.opt = InferenceOptimizer(reference=p, candidates=[replace(p, id="cheap"),
                                     replace(p, id="local", capabilities=set(), max_input_tokens=2,
                                             input_price=2_000_000)],
                                      rubric="r", workload_scope="w", policy=policy)
        metric = dict(samples=10, eligible=True, p95_latency_ms=5)
        self.opt._fit.update(strategy="workflow", default="cheap", workflows={"override":"local"},
                             alternatives={k:metric.copy() for k in ("reference","cheap","local")},
                             workflow_alternatives={
                                 "known":{"reference":metric,"cheap":dict(metric,p95_latency_ms=90)},
                                 "missing":{"reference":metric},
                                 "override":{"local":metric,"cheap":dict(metric,eligible=False),"reference":metric}})
    def test_known_workflows_use_local_latency_without_override(self):
        self.assertEqual(self.opt.select(Request(""),workflow="known").profile.id,"reference")
    def test_missing_local_measurement_cannot_inherit_global_latency(self):
        self.assertEqual(self.opt.select(Request(""),workflow="missing").profile.id,"reference")
    def test_override_contract_failure_does_not_bypass_local_quality(self):
        self.assertEqual(self.opt.select(Request("",output_contract="json"),workflow="override").profile.id,
                         "reference")
    def test_override_eligible_and_unseen_workflow_uses_aggregate_without_local_guarantee(self):
        self.assertEqual(self.opt.select(Request(""),workflow="override").profile.id,"local")
        self.assertEqual(self.opt.select(Request(""),workflow="unseen").profile.id,"cheap")
    def test_token_cost_and_revision_fallback_each_check_scope(self):
        for request, cap in [(Request("", input_tokens=3, max_output_tokens=1), None),
                             (Request("", input_tokens=2, max_output_tokens=1), 1)]:
            decision = self.opt.select(request, workflow="override", max_cost_microusd=cap)
            self.assertEqual(decision.profile.id, "reference")
        self.opt._invalid.add("local")
        self.assertEqual(self.opt.select(Request(""), workflow="override").profile.id, "reference")

    def test_invalid_reference_and_contract_failure_abstain(self):
        self.opt._invalid.add("reference")
        with self.assertRaises(PolicyUnsatisfied):
            self.opt.select(Request("",output_contract="json"),workflow="override")


class RegistryTest(unittest.IsolatedAsyncioTestCase):
    async def test_registration_preserves_fields_from_same_measurement_cohort(self):
        suite = EvaluationSuite("smoke","1",[EvaluationCase("a","general","prompt")],"grader","1")
        profile = ModelProfile("m",measurements={Task.GENERAL:Measurement(suite.fingerprint,1,1,
                               mean_reasoning_tokens=17,penalized_mean_ms=8,penalty_deadline_ms=100)})
        with tempfile.TemporaryDirectory() as d:
            reg=Registry(Path(d)/"reg",evaluation=RegistrationEvaluation(
                suite,lambda *_:CandidateOutput("ok", 0, 1, 6),lambda *_:Grade(1,0),0,0,0,replay_safe=True))
            await reg.register(profile)
            out=reg.catalog().models[0].measurements[Task.GENERAL]
            self.assertEqual((out.suite,out.samples,out.quality,out.total_ms,out.first_token_ms,
                              out.mean_reasoning_tokens,out.penalized_mean_ms,out.penalty_deadline_ms),
                             (suite.fingerprint,1,1,6,1,17,8,100))

    async def test_explicit_audited_rollback_is_revision_bound(self):
        from parion.registry import outcome_identity
        import sqlite3
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"catalog"
            reg = Registry(path)
            old = ModelProfile("m", "one")
            newer = replace(old, revision="two")
            await reg.register(old)
            await reg.register(newer)
            reg.decommission("m","two")
            self.assertFalse(reg.catalog().models)
            args=dict(authorized=True,available=True,qualification="isolated-check-v2",reason="incident-2",
                      qualified_identity=outcome_identity(newer))
            with self.assertRaises(ValueError):
                reg.reactivate("m","one",**args)
            args["qualified_identity"]=outcome_identity(old)
            reg.reactivate("m","one",**args)
            self.assertEqual(Registry(path).catalog().models[0].revision,"one")
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("select reason from revision_activations").fetchone()[0],"incident-2")
            await reg.register(replace(old,revision="three"))
            self.assertEqual(reg.catalog().models[0].revision,"three")
