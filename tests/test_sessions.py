import asyncio
from dataclasses import asdict
import unittest
from unittest.mock import AsyncMock

from parion import (
    BrainstormSession, Catalog, Classifier, Judgment, Measurement, ModelProfile,
    NoCompatibleModel, Policy, PolicyUnsatisfied, Request, Router, Task,
)


class SessionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.writer = ModelProfile("writer", revision="w1", strengths={"brainstorm": 1},
                                   max_input_tokens=8000, max_output_tokens=1000, context_window=8000,
                                   input_price=1_000_000, output_price=1_000_000,
                                   measurements={"brainstorm": Measurement("v1", .9, 10, 500)})
        self.worker = ModelProfile("worker", capabilities={"tools"}, max_input_tokens=32000, max_output_tokens=1000,
                                   strengths={"implementation": 1, "analysis": 1},
                                   input_price=0, output_price=0,
                                   measurements={"brainstorm": Measurement("v2", .9, 10, 100)})
        self.router = Router(Catalog([self.worker, self.writer]))
        self.state = BrainstormSession("writer", "w1")

    async def test_discussion_subtask_and_resume(self):
        first = await self.router.select_turn(Request("Sugira ideias para a oficina"))
        self.assertEqual(first.session, self.state)
        restored = BrainstormSession(**asdict(first.session))
        for text in ("Compare as duas ideias", "Continue", "Como implementar a segunda opção?"):
            result = await self.router.select_turn(Request(text), session=restored)
            self.assertEqual((result.decision.model_id, result.decision.source), ("writer", "session"))
        job = await self.router.select_turn(Request("Implemente a conversão do identificador"),
                                            session=restored, subtask=True)
        self.assertEqual((job.decision.model_id, job.session), ("worker", self.state))
        resumed = await self.router.select_turn(Request("E agora?"), session=job.session)
        self.assertEqual(resumed.decision.model_id, "writer")

    async def test_implicit_or_explicit_start_and_no_session_leak(self):
        self.assertIsNone((await self.router.select_turn(Request("Oi"))).session)
        self.assertIsNone((await self.router.select_turn(Request("brainstorm"), subtask=True)).session)
        router = Router(self.router.catalog, classifier=Classifier(AsyncMock(return_value=Judgment(Task.BRAINSTORM))))
        first = await router.select_turn(Request("x"))
        self.assertEqual(first.session, self.state)
        await router.select_turn(Request("y"), session=first.session)
        router.classifier.predict.assert_awaited_once()
        self.assertEqual((await self.router.select(Request("Compare as ideias",task="analysis"))).model_id,"worker")

    async def test_policy_and_context_are_checked_for_the_anchored_model(self):
        req = Request("siga", input_tokens=20, max_output_tokens=10)
        result = await self.router.select_turn(req, Policy(suite="v1",max_cost=30), session=self.state)
        self.assertEqual(result.decision.expected_cost,30)
        for policy in (Policy(max_cost=29), Policy(max_total_ms=800),
                       Policy(suite="v1",min_quality={"brainstorm":.99})):
            with self.assertRaises(PolicyUnsatisfied):
                await self.router.select_turn(req, policy, session=self.state)
        for req in (Request("continue",required={"tools"}), Request("continue",input_tokens=7999,max_output_tokens=2)):
            with self.assertRaises(NoCompatibleModel):
                await self.router.select_turn(req,session=self.state)

    async def test_revision_change_and_distinct_sessions(self):
        for catalog in (Catalog([self.worker]), Catalog([ModelProfile("writer",revision="w2")])):
            with self.assertRaises(NoCompatibleModel):
                await Router(catalog).select_turn(Request("siga"),session=self.state)
        a,b = await asyncio.gather(
            self.router.select_turn(Request("siga"),session=self.state),
            self.router.select_turn(Request("siga"),session=BrainstormSession("worker","1")))
        self.assertEqual([a.decision.model_id,b.decision.model_id],["writer","worker"])
