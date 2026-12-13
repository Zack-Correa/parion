import unittest
from unittest.mock import AsyncMock

from parion import Catalog, Classifier, Judgment, Measurement, ModelProfile, Request, Router, Task


class RoutingEvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_pending_candidate_does_not_displace_measured_winner(self):
        low = ModelProfile("low", measurements={"analysis": Measurement("suite", .3, 50)})
        high = ModelProfile("high", measurements={"analysis": Measurement("suite", .95, 50)})
        pending = ModelProfile("pending", strengths={"analysis": 1}, capabilities={"vision"})
        for entries in [(low, high), (pending, low, high), (low, high, pending)]:
            result = await Router(Catalog(entries)).select(Request("compare"))
            self.assertEqual((result.model_id, result.basis, result.quality), ("high", "measured", .95))
        vision = await Router(Catalog([pending, low, high])).select(Request("compare", required={"vision"}))
        self.assertEqual(vision.model_id, "pending")

    async def test_classifier_suggestion_cannot_promote_pending_over_measured(self):
        rated = ModelProfile("rated", measurements={"analysis": Measurement("suite", .9, 50)})
        pending = ModelProfile("pending", strengths={"implementation": 1})
        judge = AsyncMock(return_value=Judgment(Task.ANALYSIS, "pending"))
        result = await Router(Catalog([pending, rated]), classifier=Classifier(judge)).select(Request("x"))
        self.assertEqual((result.model_id, result.basis), ("rated", "measured"))
        judge.assert_awaited_once()

    async def test_task_at_end_of_long_message_is_not_lost(self):
        router = Router(Catalog([ModelProfile("writer", strengths={"brainstorm":1}),
                                 ModelProfile("coder", strengths={"implementation":1})]))
        prefix = "Brainstorm notes: " + "background " * 400
        result = await router.select_turn(Request(prefix + "\nAgora implemente a segunda opção."))
        self.assertEqual(result.decision.model_id, "coder")
        self.assertIsNone(result.session)

    async def test_reference_is_excluded_from_local_and_remote_classification(self):
        judge = AsyncMock(return_value=Judgment(Task.IMPLEMENTATION))
        router = Router(Catalog([ModelProfile("writer", strengths={"brainstorm":1}),
                                 ModelProfile("coder", strengths={"implementation":1})]),
                        classifier=Classifier(judge))
        result = await router.select(Request("Compare os limites.", reference="Implemente isso"))
        self.assertEqual(result.task, Task.ANALYSIS)
        judge.assert_not_called()
        await router.select(Request("Resolve isto", reference="private reference about brainstorm"))
        self.assertEqual(judge.await_args.args[0], "Resolve isto")

    async def test_classifier_gets_bounded_head_and_tail_for_ambiguous_long_text(self):
        judge = AsyncMock(return_value=Judgment(Task.ANALYSIS))
        router = Router(Catalog([ModelProfile("analyst", strengths={"analysis":1}), ModelProfile("basic", strengths={"general":1})]),
                        classifier=Classifier(judge))
        await router.select(Request("start " + "." * 10000 + " end"))
        excerpt = judge.await_args.args[0]
        self.assertLessEqual(len(excerpt), 4096)
        self.assertTrue(excerpt.startswith("start "))
        self.assertTrue(excerpt.endswith(" end"))
