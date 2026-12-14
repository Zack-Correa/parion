import asyncio
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from parion import InferenceConfig, InferenceOptimizer, ModelProfile, OptimizationPolicy, Outcome, Request, Workload
from parion.budget import SessionBudgetLedger
from parion.maintenance import maintenance_evidence


def effort(arm):
    name = "gpt-5.6-luna"
    return ModelProfile(arm, name, input_price=1_000_000, output_price=3_000_000, cache_read_price=100_000,
                        execution=InferenceConfig("openai", name, "reasoning.effort", arm,
                                                  generation_parameters={"max_output_tokens":1600}))


def optimizer(*, mode="conservative", margin=.05, **options):
    args = dict(reference=effort("high"), candidates=[effort("medium"),effort("low")], rubric="tests-v1",
                workload_scope="app-v1", workload_kind="software_maintenance",
                policy=OptimizationPolicy(adoption_mode=mode,max_quality_loss=margin,objective="cost_per_accept"))
    return InferenceOptimizer(**(args | options))


class MaintenanceEvidenceTests(unittest.TestCase):
    def test_native_partitions_quality_and_deduplication(self):
        data = maintenance_evidence()
        self.assertEqual(len(data["panels"]),23)
        self.assertEqual(sum(s["registered"] for s in data["partitions"].values()),1096)
        self.assertEqual(sum(s["complete"] for s in data["partitions"].values()),1091)
        for name, expected in (("high",(460,0,0)),("medium",(459,42,41)),("low",(457,52,49)),
                               ("registered_knn",(465,4,9)),("secondary_risk_policy",(463,6,9))):
            row=data["panels"]["development"][name]
            self.assertEqual((row["accepted"],row["losses"],row["gains"]),expected)
            self.assertEqual((row["n"],row["families"]),(536,250))
        self.assertIsNone(data["method"]["immutable_revision"])
        self.assertFalse(data["qualification"]["execution_approved"])
        data["panels"].clear()
        self.assertIn("development",maintenance_evidence()["panels"])

    def test_customer_tariffs_paired_baseline_and_incomplete_receipts(self):
        opt=optimizer()
        app=opt.calibration_comparison(cache_write_prices={"high":2_000_000,"medium":1_000_000,"low":0})
        high=app["comparisons"]["high"]
        tokens=maintenance_evidence()["panels"]["development"]["high"]["metered_tokens"]["high"]
        ordinary, read, write, output, reasoning=tokens
        self.assertGreater(reasoning,0)
        self.assertEqual(high["reconstructed_total_microusd"],ordinary+read*.1+write*2+output*3)
        self.assertEqual(high["reconstructed_per_accept_microusd"],high["reconstructed_total_microusd"]/460)
        self.assertEqual(high["relative_saving_vs_high"],0)
        held=opt.calibration_comparison(cache_write_prices=0,population="representative")
        self.assertIsNone(held["calibration_pair"])
        self.assertEqual(held["comparisons"]["high"]["missing_receipts"],2)
        self.assertIsNone(held["comparisons"]["high"]["upper_microusd"])
        self.assertIsNone(held["comparisons"]["low"]["relative_saving_vs_high"])
        self.assertIsNotNone(held["comparisons"]["low"]["reconstructed_per_accept_microusd"])
        self.assertIsNone(opt.calibration_comparison()["comparisons"]["high"]["reconstructed_total_microusd"])

    def test_planning_uses_known_workload_and_gross_losses_remain_visible(self):
        for mode in ("report_only","exploratory","best_effort","conservative"):
            strict=optimizer(mode=mode)
            self.assertIsNone(strict.prepare_calibration(cache_write_prices=1_000_000))
            app=optimizer(mode=mode,workload_kind="maintenance_repair")
            preview=app.calibration_comparison(cache_write_prices=1_000_000)
            self.assertEqual(preview["calibration_pair"],("high","low"))
            self.assertEqual(preview["comparisons"]["low"]["losses"],19)
            local=app.prepare_calibration(cache_write_prices=1_000_000)
            self.assertEqual([m.id for m in local.catalog.models],["high","low"])
            self.assertEqual(local.policy,app.policy)
            for opt in (app,local):
                self.assertEqual(opt.select(Request("request")).profile.id,"high")
                self.assertFalse(opt.plan["activated"])
                self.assertEqual(opt.export_evidence()["outcomes"],{})
            expensive_low = replace(effort("low"), output_price=100_000_000)
            priced = optimizer(workload_kind="maintenance_repair", candidates=[effort("medium"),expensive_low])
            self.assertEqual(priced.calibration_comparison()["calibration_pair"], ("high","medium"))
        for kind in ("maintenance_repair","regression_fixture"):
            result=optimizer(workload_kind=kind).calibration_comparison()
            self.assertEqual(result["population"],kind)
            self.assertLess(result["comparisons"]["high"]["submitted"],536)

    def test_identity_ambiguity_opt_out_and_local_precedence(self):
        app=optimizer(workload_kind="maintenance_repair")
        high,medium,low=app.catalog.models
        for ref in (replace(high,revision="other"), replace(high,execution=replace(high.execution,provider="other")), replace(high,execution=replace(high.execution,deployment="other")),
                    replace(high,execution=replace(high.execution,effort_key="other")),
                    replace(high,execution=replace(high.execution,generation_parameters={"max_output_tokens":512}))):
            self.assertEqual(optimizer(reference=ref).calibration_comparison()["comparisons"],{})
        for candidate in (replace(medium,revision="other"),replace(medium,execution=replace(medium.execution,provider="other"))):
            self.assertNotIn("medium",optimizer(candidates=[candidate]).calibration_comparison()["profiles"])
        self.assertNotIn("medium",optimizer(candidates=[medium,replace(medium,id="duplicate")]).calibration_comparison()["profiles"])
        with patch("parion.maintenance._resource",side_effect=AssertionError("unexpected read")):
            self.assertEqual(optimizer(use_bundled_evidence=False).calibration_comparison()["reason"],"opt_out")
            self.assertEqual(optimizer(workload_kind="unknown").calibration_comparison()["reason"],"workload_not_declared")
            self.assertEqual(app.select(Request("request")).profile.id,"high")
        with patch("parion.maintenance._resource",side_effect=ValueError("corrupt")):
            self.assertIsNone(app.prepare_calibration())
        app.add_evidence([Workload("x","repair")],{("x","high"):Outcome(True,1,1)},
                         header=app.evidence_header(),source="fixture")
        self.assertIsNone(app.prepare_calibration(cache_write_prices=1_000_000))
        with self.assertRaises(ValueError):
            app.calibration_comparison(cache_write_prices=True)

    def test_quote_changes_only_for_explicitly_prepared_catalog(self):
        async def quote(app,ledger):
            return await app.quote([Workload("x","repair",replay_safe=True)],ledger=ledger,
                                   session_id="demo",upper_bound=lambda *_:8,cache_write_prices=1_000_000)
        with tempfile.TemporaryDirectory() as tmp:
            ledger=SessionBudgetLedger(Path(tmp)/"ledger.sqlite")
            app=optimizer(workload_kind="maintenance_repair")
            original=asyncio.run(quote(app,ledger))
            limited=asyncio.run(quote(app.prepare_calibration(cache_write_prices=1_000_000),ledger))
            self.assertEqual(original.historical_comparison["calibration_pair"],("high","low"))
            self.assertEqual((original.missing_pairs,original.max_exposure_microusd),(3,24))
            self.assertEqual((limited.missing_pairs,limited.max_exposure_microusd),(2,16))
            self.assertEqual(app.report(include_history=True)["history"]["maintenance"]["population"],"maintenance_repair")
            self.assertIn("fixed High",app.report(text=True,include_history=True))

