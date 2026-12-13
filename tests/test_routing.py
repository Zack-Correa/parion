import asyncio
import json
import unittest

from parion.routing import (
    Catalog, Classifier, Decision, Judgment, Measurement, ModelProfile, NoCompatibleModel,
    Policy, PolicyUnsatisfied, Request, Router, Task,
)


def profile(name, task, **options):
    return ModelProfile(name, strengths={task: 1}, **options)


class LocalRoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.router = Router(Catalog([
            ModelProfile("writer", description="Creative brainstorm and ideas"),
            profile("coder", Task.IMPLEMENTATION),
            profile("analyst", Task.ANALYSIS),
        ]))

    async def test_local_and_explicit(self):
        for prompt, model in [("Sugira ideias", "writer"), ("Implement a parser", "coder"),
                              ("Compare os planos", "analyst"), ("Oi", "writer")]:
            self.assertEqual((await self.router.select(Request(prompt))).model_id, model)
        result = await self.router.select(Request("ideias", task="implementation"))
        self.assertEqual((result.model_id, result.source), ("coder", "explicit"))

    async def test_judge_only_for_ambiguity(self):
        calls = []
        async def judge(text, models):
            calls.append(text)
            return Judgment("analysis", "analyst")
        router = Router(self.router.catalog, classifier=Classifier(judge))
        self.assertEqual((await router.select(Request("implemente"))).model_id, "coder")
        self.assertEqual((await router.select(Request("Ideias para implementar"))).model_id, "analyst")
        self.assertEqual(len(calls), 1)

    async def test_eligibility_and_context(self):
        router = Router(Catalog([ModelProfile("text"), ModelProfile(
            "tools", capabilities={"tools"}, max_input_tokens=10, max_output_tokens=8,
            context_window=12)]))
        self.assertEqual((await router.select(Request("", required={"tools"}, input_tokens=8,
                                                      max_output_tokens=4))).model_id, "tools")
        with self.assertRaises(NoCompatibleModel):
            await router.select(Request("", input_tokens=8, max_output_tokens=5))

    async def test_unknown_judge_and_deadline(self):
        async def bogus(text, models):
            return Judgment("analysis", "external")
        async def slow(text, models):
            await asyncio.sleep(60)
        for fn in [bogus, slow]:
            router = Router(self.router.catalog, classifier=Classifier(fn, timeout_s=.005))
            self.assertEqual((await router.select(Request("mixed"))).source, "fallback")

    async def test_policy(self):
        def measured(name, quality, ms, price):
            return ModelProfile(name, max_input_tokens=100, max_output_tokens=100,
                                input_price=price, output_price=price,
                                measurements={"analysis": Measurement("a", quality, 10, ms, ms/2)})
        router = Router(Catalog([measured("fast", .85, 20, 500_000),
                                 measured("cheap", .9, 50, 100_000),
                                 measured("weak", .4, 10, 0)]))
        req = Request("compare", input_tokens=10, max_output_tokens=10)
        floor = dict(min_quality={Task.ANALYSIS:.8}, suite="a", max_cost=20)
        self.assertEqual((await router.select(req, Policy(**floor))).model_id, "fast")
        self.assertEqual((await router.select(req, Policy(**floor,max_total_ms=60))).model_id, "cheap")
        with self.assertRaises(PolicyUnsatisfied):
            await router.select(req, Policy(**floor,max_total_ms=15))

    def test_manifest_and_duplicates(self):
        cat = Catalog.from_json(json.dumps({"models":[{"id":"demo","capabilities":["vision"]}]}))
        self.assertEqual(cat.models[0].capabilities, frozenset({"vision"}))
        with self.assertRaises(ValueError):
            Catalog([ModelProfile("a"), ModelProfile("a")])
