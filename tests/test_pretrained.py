from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from parion import (InferenceConfig, InferenceOptimizer, ModelProfile, OptimizationPolicy, PolicyUnsatisfied,
                    Request, SessionBudgetLedger, TurnConflict, UtilityPreferences, serve_maintenance_response)
from parion.utility import _choose


def profile(arm):
    model = "gpt-5.6-luna"
    return ModelProfile(arm, model, max_input_tokens=32000, max_output_tokens=1600, input_price=1000000,
                        output_price=3000000, cache_read_price=100000,
                        execution=InferenceConfig("openai", model, "reasoning.effort", arm,
                                                  generation_parameters={"max_output_tokens":1600}))


def app(**kwargs):
    return InferenceOptimizer(reference=profile("high"), candidates=[profile("medium"),profile("low")],
                              workload_kind="software_maintenance", rubric="test-v1", workload_scope="test-scope",
                              **kwargs)


class UtilityTests(unittest.IsolatedAsyncioTestCase):
    request = Request("Maintenance ticket: unique ids\nCurrent implementation:\nreturn [id, id]",
                      input_tokens=999, max_output_tokens=1600)
    prefs = UtilityPreferences(cache_write_price=1000000, max_extra_microusd=1000)

    def test_paid_speed_and_preference(self):
        rows = {a:dict(ok=.9,loss_upper=0,gross_upper=0,seconds=s,penalized_seconds=s,
                       mean_tokens=[c,0,0,0]) for a,s,c in (("high",10,1000),("medium",2,2000))}
        profiles = {a:profile(a) for a in rows}
        self.assertEqual(_choose(rows, profiles, UtilityPreferences())[0], "high")
        for mode,winner in (("balanced","medium"),("speed","medium"),("savings","high")):
            self.assertEqual(_choose(rows,profiles,replace(self.prefs,preference=mode))[0],winner)
        for constraint in ({"max_extra_microusd":999}, {"time_value_microusd_per_second":100}):
            self.assertEqual(_choose(rows,profiles,replace(self.prefs,**constraint))[0],"high")
        rows["medium"]["gross_upper"] = .07
        self.assertEqual(_choose(rows,profiles,self.prefs)[0],"high")

    def test_default_and_scope(self):
        select = lambda opt, req, **kw: opt.select(req, maintenance_language="JavaScript",**kw).profile.id
        opt = app(pretrained=self.prefs)
        self.assertEqual(select(opt,self.request),"medium")
        explicit = replace(self.request, prompt=self.request.prompt+"\nReturn the corrected JavaScript function.")
        self.assertEqual(opt.select(explicit).profile.id,"medium")
        self.assertEqual(select(app(),self.request),"high")
        self.assertEqual(select(app(pretrained=self.prefs,use_bundled_evidence=False),self.request),"high")
        self.assertEqual(select(app(pretrained=UtilityPreferences()),self.request),"high")
        for req in (replace(self.request,prompt="draft email"),replace(self.request,max_output_tokens=20),
                    replace(self.request,cache_read_tokens=1)):
            self.assertEqual(select(opt,req),"high")
        self.assertEqual(opt.select(self.request,maintenance_language="Rust").profile.id,"high")
        self.assertEqual(select(opt,self.request,session=("high","gpt-5.6-luna")),"high")
        with self.assertRaises(PolicyUnsatisfied):
            select(opt,self.request,max_cost_microusd=0)
        with self.assertRaises(ValueError):
            app(pretrained=self.prefs, policy=OptimizationPolicy(adoption_mode="report_only"))
        with patch("parion.utility._resource", side_effect=ValueError("checksum")):
            self.assertEqual(select(opt,self.request),"high")

    def test_snapshot_scope(self):
        opt = app(pretrained=self.prefs)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"plan.json"
            opt.save_plan(path)
            app(pretrained=self.prefs).load_plan(path)
            with self.assertRaises(ValueError):
                app(pretrained=replace(self.prefs,max_extra_microusd=0)).load_plan(path)

    async def test_native_budgeted_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = SessionBudgetLedger(Path(tmp)/"ledger")
            ledger.create_session("work",10000)
            response = SimpleNamespace(model="gpt-5.6-luna",reasoning=SimpleNamespace(effort="medium"))
            create = AsyncMock(return_value=response)
            options = dict(ledger=ledger, session_id="work", attempt_id="one", create=create,
                           charge=lambda obj,profile:555, maintenance_language="JavaScript")
            opt = app(pretrained=self.prefs)
            decision,receipt = await serve_maintenance_response(opt,self.request,**options)
            self.assertEqual((decision.profile.id,receipt.cost_microusd,receipt.actual_config),
                             ("medium",555,("medium","gpt-5.6-luna")))
            self.assertIs(receipt.value,response)
            create.assert_awaited_once_with(model=response.model,reasoning={"effort":"medium"},
                                            input=self.request.prompt,max_output_tokens=1600)
            with self.assertRaises(TurnConflict):
                await serve_maintenance_response(opt,self.request,**options)
            self.assertEqual(create.await_count,1)
