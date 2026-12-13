import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from parion import (
    BudgetedRouter,
    Catalog,
    Classifier,
    Embedding,
    FlowCase,
    FlowPolicy,
    Judgment,
    Measurement,
    ModelProfile,
    NoCompatibleModel,
    Policy,
    PolicyUnsatisfied,
    Request,
    Router,
    SessionBudgetLedger,
    Task,
)

A = ("economy", "1")
B = ("premium", "1")


def samples():
    return [
        FlowCase(
            str(i),
            {A: i >= 4, B: True},
            Embedding("space", [1, 0] if i < 4 else [0, 1]), cluster_id=str(i),
        )
        for i in range(8)
    ]


def gate(**options):
    return FlowPolicy("workshop", samples(), min_quality=0.4, min_cases=3, **options)


class FlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.a = ModelProfile(*A, strengths={Task.GENERAL: 1}, capabilities={"json"})
        self.b = ModelProfile(*B, strengths={Task.IMPLEMENTATION: 1})
        self.calls = []

        async def judge(text, models):
            self.calls.append(text)
            return Judgment(Task.IMPLEMENTATION)

        self.router = Router(
            Catalog([self.a, self.b]),
            classifier=Classifier(judge, prefer_classifier=True),
        )

    async def test_optional_retrieval_and_insufficient_neighbors(self):
        flow = gate(confidence=0, neighbors=4, min_similarity=0.9, experimental_semantic=True)
        self.assertEqual(
            (
                await self.router.for_flow(flow).select(Request("x", task=Task.GENERAL))
            ).model_id,
            A[0],
        )
        scoped = self.router.for_flow(flow, embedding=Embedding("space", [1, 0]))
        self.assertEqual((await scoped.select(Request("x"))).model_id, B[0])
        self.assertFalse(self.calls)
        self.assertEqual(flow.assess(A, Embedding("other", [1, 0])).source, "aggregate")
        with self.assertRaises(ValueError):
            flow.assess(A, Embedding("space", [1, 0, 0]))
        with self.assertRaises(NoCompatibleModel) as error:
            await scoped.select(Request("x", output_contract="json"))
        self.assertIn("capabilit", str(error.exception))

    async def test_only_ambiguous_classifier_and_session_pin(self):
        scoped = self.router.for_flow(gate(confidence=0, pin_session=True))
        first = await scoped.select_turn(
            Request("Implement a small function."), adaptive=True
        )
        self.assertFalse(self.calls)
        self.assertEqual(first.session.model_id, B[0])
        turn = await scoped.select_turn(
            Request("what next?"), session=first.session, adaptive=True
        )
        self.assertEqual(turn.decision.model_id, B[0])
        self.assertFalse(self.calls)
        await scoped.select(Request("What next?"))
        self.assertEqual(len(self.calls), 1)
        await self.router.select(Request("Implement a small function."))
        self.assertEqual(len(self.calls), 2)

    async def test_unknown_revision_and_sparse_or_low_evidence(self):
        with self.assertRaises(PolicyUnsatisfied):
            Router(Catalog([replace(self.a, revision="2")])).for_flow(gate())
        with self.assertRaises(PolicyUnsatisfied):
            self.router.for_flow(
                FlowPolicy("flow", samples(), min_quality=0.99, min_cases=3)
            )
        self.assertFalse(gate(confidence=0).assess(("missing", "1")).eligible)
        with self.assertRaises(ValueError):
            FlowPolicy("x", [samples()[0]] * 2, min_quality=0.5)
        with self.assertRaises(ValueError):
            Embedding("space", [float("nan")])

    async def test_pin_rechecks_legacy_quality_for_clear_new_task(self):
        measured = replace(
            self.b,
            measurements={
                Task.BRAINSTORM: Measurement("suite", 1, 20, 10),
                Task.IMPLEMENTATION: Measurement("suite", 0.3, 20, 50),
            },
        )
        scoped = Router(Catalog([measured])).for_flow(gate(confidence=0))
        policy = Policy({Task.BRAINSTORM: 0.9, Task.IMPLEMENTATION: 0.9}, "suite")
        first = await scoped.select_turn(Request("Brainstorm two ideas"), policy)
        with self.assertRaises(PolicyUnsatisfied):
            await scoped.select_turn(
                Request("Implement our earlier proposal"), policy, session=first.session
            )
        with self.assertRaises(PolicyUnsatisfied):
            await scoped.select_turn(
                Request("What next?", task=Task.IMPLEMENTATION),
                policy,
                session=first.session,
            )

    async def test_resume_qualified_retained_revision_after_rollover(self):
        old = self.router.for_flow(gate(confidence=0))
        state = (await old.select_turn(Request("Implement a function"))).session
        catalog = Catalog([replace(self.b, revision="2"), self.a], retained=[self.b])
        rebuilt = Router(catalog).for_flow(gate(confidence=0))
        self.assertEqual(
            (
                await rebuilt.select_turn(Request("Continue"), session=state)
            ).decision.revision,
            "1",
        )
        self.assertEqual(
            (await rebuilt.select(Request("Implement a function"))).model_id, A[0]
        )

    async def test_budgeted_resume_keeps_eligible_historical_price(self):
        old = replace(
            self.b,
            input_price=1_000_000,
            output_price=1_000_000,
            max_input_tokens=50,
            max_output_tokens=10,
        )
        active = replace(old, revision="2", input_price=3_000_000)
        catalog = Catalog([active], retained=[old])
        req = Request("Implement our plan", input_tokens=10, max_output_tokens=2)
        state = (
            await Router(Catalog([old])).for_flow(gate(confidence=0)).select_turn(req)
        ).session
        with tempfile.TemporaryDirectory() as directory:
            ledger = SessionBudgetLedger(Path(directory) / "budget.db")
            ledger.create_session("chat", 12)
            scoped = Router(catalog).for_flow(gate(confidence=0))
            bound = BudgetedRouter(scoped, ledger)
            resumed = await bound.select_turn(
                req, session=state, adaptive=True, session_id="chat", turn_id="continue"
            )
            self.assertEqual(resumed.decision.revision, old.revision)
            self.assertEqual(ledger.balance("chat").reserved, 12)
            with self.assertRaises(NoCompatibleModel):
                await scoped.select(req)

    def test_perfect_cosine_match_on_diagonal(self):
        v = Embedding("space", [1, 1])
        rows = [
            FlowCase(str(i), {A: i >= 3}, v if i < 3 else Embedding("space", [1, 0]))
            for i in range(9)
        ]
        flow = FlowPolicy(
            "flow", rows, min_quality=0.5, confidence=0, min_cases=3, min_similarity=1, experimental_semantic=True
        )
        assessment = flow.assess(A, v)
        self.assertFalse(assessment.eligible)
        self.assertEqual(assessment.source, "semantic")

    def test_full_reference_tolerance_uses_known_loss_range(self):
        rows = [FlowCase(str(i), {A: i % 2 == 0, B: True}, cluster_id=str(i)) for i in range(4)]
        flow = FlowPolicy(
            "flow",
            rows,
            min_quality=0,
            min_cases=4,
            confidence=0.95,
            reference=B,
            max_quality_loss=1,
        )
        self.assertTrue(flow.assess(A).eligible)

    def test_paired_reference_uses_common_observations(self):
        rows = [
            FlowCase(str(i), {A: True, B: True} if i == 0 else {A: True})
            for i in range(5)
        ]
        flow = FlowPolicy(
            "test",
            rows,
            min_quality=0.4,
            min_cases=3,
            confidence=0,
            reference=B,
            max_quality_loss=0.2,
        )
        self.assertFalse(flow.assess(A).eligible)
        self.assertFalse(flow.assess(B).eligible)
