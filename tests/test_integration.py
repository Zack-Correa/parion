import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from parion import (
    CandidateOutput, Catalog, Classifier, EvaluationCase, EvaluationSuite, Grade, Judgment,
    Measurement, ModelProfile, NoCompatibleModel, Policy, PolicyUnsatisfied, RegistrationEvaluation,
    Registry, Request, Router, Task,
)
from parion.adapters import ChatEndpoint


class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_registration_drives_future_local_decisions(self):
        suite = EvaluationSuite("extract", "1", [EvaluationCase("case", "analysis", "Count",
                                                                 reference="2")], "exact", "1")
        calls = []
        def generate(model, revision, case):
            calls.append((model, revision))
            return CandidateOutput("2" if model == "second" else "1")
        def grade(case, output):
            return Grade(float(output == case.reference))
        config = RegistrationEvaluation(suite, generate, grade, 0, 0, 0, replay_safe=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "catalog.db"
            reg = Registry(path, evaluation=config)
            await reg.register(ModelProfile("first"))
            await reg.register(ModelProfile("second"))
            await reg.register(ModelProfile("second"))
            restarted = Registry(path)
            decision = await Router(restarted.catalog()).select(Request("Compare resultados"))
            self.assertEqual((decision.model_id, decision.basis), ("second", "measured"))
            await reg.register(ModelProfile("first", "2"))
            await reg.register(ModelProfile("first"))  # Old completion cannot reactivate revision 1.
            self.assertEqual(reg.catalog().models[0].revision, "2")
            self.assertEqual(calls, [("first", "1"), ("second", "1"), ("first", "2")])
            self.assertEqual(decision.quality, 1)
            with self.assertRaises(ValueError):
                await reg.register(ModelProfile("second", description="changed"))

    async def test_routing_during_registration(self):
        started, release = asyncio.Event(), asyncio.Event()
        async def generate(*args):
            started.set()
            await release.wait()
            return CandidateOutput("x")
        suite = EvaluationSuite("s", "1", [EvaluationCase("q", "brainstorm", "test")], "g", "1")
        with tempfile.TemporaryDirectory() as folder:
            reg = Registry(Path(folder)/"r.db", evaluation=RegistrationEvaluation(
                suite, generate, lambda *_: Grade(.5), 0, 0, 0, replay_safe=True))
            job = asyncio.create_task(reg.register(ModelProfile("p")))
            await asyncio.wait_for(started.wait(), 1)
            catalog = reg.catalog()
            self.assertFalse(catalog.models[0].measurements)
            self.assertEqual((await Router(catalog).select(Request("ideias"))).model_id, "p")
            release.set()
            await job
            self.assertTrue(reg.catalog().models[0].measurements)

    async def test_optional_chat_adapter(self):
        async def fake(body):
            self.assertEqual(body["model"], "judge")
            data = json.loads(body["messages"][1]["content"])
            result = {"score":.75} if "rubric" in data else {"task":"analysis","model_id":"a"}
            return {"choices":[{"message":{"content":json.dumps(result)}}],
                    "usage":{"prompt_tokens":10,"completion_tokens":2}}
        endpoint = ChatEndpoint("http://localhost/chat", "judge", max_input_tokens=100,
                                input_price=1_000_000, output_price=2_000_000, transport=fake)
        self.assertEqual(endpoint.cost_bound, 356)
        result = await endpoint.grade(EvaluationCase("q","analysis","Evaluate"), "answer")
        self.assertEqual(result, Grade(.75, 14))
        self.assertEqual(await endpoint.classify("x", (ModelProfile("a"),)), Judgment("analysis","a",14))
        with self.assertRaises(ValueError):
            ChatEndpoint("http://localhost", "auto")

    async def test_policy_cannot_be_overridden_by_judge(self):
        def m(name, cls, price):
            return ModelProfile(name, max_input_tokens=8, max_output_tokens=8,
                                input_price=price, output_price=price, measurements={
                                    "brainstorm": Measurement("s",1,2,cls),
                                    "implementation": Measurement("s",1,2,50-cls)})
        judge = AsyncMock(return_value=Judgment("brainstorm","expensive"))
        catalog = Catalog([m("a",5,0), m("b",40,0), m("expensive",1,20_000_000)])
        router = Router(catalog,classifier=Classifier(judge, max_cost=2))
        req = Request("unknown",input_tokens=1,max_output_tokens=1)
        choice = await router.select(req, Policy(max_cost=5))
        self.assertEqual((choice.model_id, choice.source, choice.expected_cost), ("a","classifier",2))
        judge.assert_awaited_once()
        await Router(catalog,classifier=Classifier(judge)).select(req, Policy(max_cost=5))
        self.assertEqual(judge.await_count, 1)

    async def test_fallback_deadline_and_cancel(self):
        started = asyncio.Event()
        async def predict(*args):
            started.set()
            await asyncio.sleep(999)
        router = Router(Catalog([ModelProfile("a"), ModelProfile("b", strengths={"analysis":1})]),
                        classifier=Classifier(predict))
        task = asyncio.create_task(router.select(Request("x")))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

    async def test_judge_skipped_when_route_identical(self):
        judge = AsyncMock()
        router = Router(Catalog([ModelProfile("a"), ModelProfile("b")]), classifier=Classifier(judge))
        await router.select(Request("mixed"))
        with self.assertRaises(NoCompatibleModel):
            await router.select(Request("mixed",required={"tools"}))
        judge.assert_not_awaited()

    async def test_incomparable_quality_and_missing_bounds(self):
        catalog = Catalog([ModelProfile("a",measurements={"analysis":Measurement("old",.5,5)}),
                           ModelProfile("b",measurements={"analysis":Measurement("new",1,5)})])
        router = Router(catalog)
        self.assertEqual((await router.select(Request("Compare"))).basis,"catalog_order")
        for policy in [Policy(max_cost=0), Policy(max_total_ms=10),
                       Policy(suite="old",min_quality={"analysis":.8})]:
            with self.assertRaises(PolicyUnsatisfied):
                await router.select(Request("Compare"),policy)

    async def test_paid_judge_preserves_feasible_fallback(self):
        def entry(name, cost, task):
            return ModelProfile(name, max_input_tokens=10, input_price=cost*1_000_000,
                                output_price=0, measurements={task: Measurement("s",1,5,1)})
        catalog = Catalog([entry("default",10,"general"), entry("cheap",1,"implementation")])
        judge = AsyncMock(return_value=None)
        router = Router(catalog,classifier=Classifier(judge,max_cost=1))
        policy = Policy(min_quality={"general":1,"implementation":1}, suite="s", max_cost=10)
        result = await router.select(Request("hello",input_tokens=1,max_output_tokens=0),policy)
        self.assertEqual(result.model_id, "default")
        judge.assert_not_awaited()

    async def test_measured_preference_and_incomparable_latencies(self):
        a = ModelProfile("a", strengths={"analysis":1}, measurements={"analysis":Measurement("s",.2,4,50)})
        b = ModelProfile("b", measurements={"analysis":Measurement("s",.9,4,10)})
        self.assertEqual((await Router(Catalog([a,b])).select(Request("Compare"))).model_id,"b")
        c = ModelProfile("c", measurements={"analysis":Measurement("other",1,20,1)})
        router = Router(Catalog([a,c]))
        self.assertEqual((await router.select(Request("Compare"),Policy())).model_id,"a")
        with self.assertRaises(PolicyUnsatisfied):
            await router.select(Request("Compare"),Policy(max_total_ms=60))

    async def test_classifier_actual_cost_replaces_bound(self):
        models = [ModelProfile("a",max_input_tokens=8,input_price=1_000_000,output_price=0),
                  ModelProfile("b",max_input_tokens=8,input_price=1_000_000,output_price=0,
                               strengths={"analysis":1})]
        judge = AsyncMock(return_value=Judgment("analysis","b",cost_microusd=2))
        decision = await Router(Catalog(models), classifier=Classifier(judge,max_cost=5)).select(
            Request("unclassified",input_tokens=1,max_output_tokens=0), Policy(max_cost=10))
        self.assertEqual((decision.expected_cost,decision.classifier_spent,decision.classifier_reserved),
                         (3,2,0))

    async def test_http_extra_request_shape(self):
        try:
            import httpx
        except ImportError:
            self.skipTest("install the http extra for HTTP transport verification")
        from unittest.mock import patch
        def respond(request):
            self.assertEqual(str(request.url), "https://local.invalid/v1/chat/completions")
            self.assertEqual(request.headers["authorization"], "Bearer example")
            body = json.loads(request.content)
            self.assertEqual(body["max_tokens"], 128)
            self.assertEqual(body["model"], "version-1")
            return httpx.Response(200,json={"choices":[{"message":{"content":'{"score": 0.5}'}}],
                                            "usage":{"prompt_tokens":4,"completion_tokens":2}})
        endpoint = ChatEndpoint("https://local.invalid/v1/chat/completions","version-1",api_key="example",
                                max_input_tokens=100,input_price=1_000_000,output_price=2_000_000)
        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with patch.object(httpx, "AsyncClient", return_value=client):
            self.assertEqual(await endpoint.grade(EvaluationCase("q","analysis","Score"),"output"),
                             Grade(.5,8))

    async def test_malformed_classifier_content_preserves_charge(self):
        async def malformed(body):
            return {"choices":[{"message":{"content":"not-json"}}],
                    "usage":{"prompt_tokens":4,"completion_tokens":2}}
        endpoint = ChatEndpoint("https://example.invalid/chat","judge",input_price=1_000_000,
                                output_price=2_000_000,transport=malformed)
        models = Catalog([ModelProfile("a"),ModelProfile("b",strengths={"analysis":1})])
        router = Router(models,classifier=Classifier(endpoint.classify,max_cost=12))
        result = await router.select(Request("hello"))
        self.assertEqual((result.source,result.classifier_spent,result.classifier_reserved),
                         ("fallback",8,0))
