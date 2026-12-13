import asyncio
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from parion import Catalog, ModelProfile, PolicyUnsatisfied, Request, Router
from parion.diagnostics import decision_event, explain, jsonl_sink
from parion.evidence import (
    GainPolicy,
    Pair,
    PairSpec,
    Profile,
    budget_plan,
    calibrate,
    paired_cells,
    risk_curve,
    select_profiled,
)
from parion.monitoring import (
    PremiumWindow,
    ShadowEvaluator,
    ShadowOutcome,
    drift_report,
)
from parion.replay import _DEMO, compare_receipts, replay


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.spec = PairSpec(("a", "1"), ("b", "1"), "rubric-1", "language-mix-1")
        self.profile = Profile("code", "complex")
        self.rows = [Pair(str(i), str(i), self.profile, False, True) for i in range(30)]
        self.model = GainPolicy(self.spec, self.rows)

    def test_evidence_and_sparse_fallback(self):
        self.assertEqual(self.model.estimate(self.profile).samples, 30)
        unseen = self.model.estimate(Profile("code", "simple"))
        self.assertEqual(
            (unseen.samples, unseen.source, unseen.gain), (0, "use_case", 1)
        )
        unknown = Pair("x", "family", self.profile, None, True)
        self.assertEqual(paired_cells([unknown])["missing"], 1)
        self.assertEqual(
            self.model.estimate(Profile("new", "unknown")).source, "workload"
        )
        with self.assertRaises(ValueError):
            GainPolicy(self.spec, [unknown])
        with self.assertRaises(ValueError):
            GainPolicy(self.spec, self.rows + self.rows)

    def test_artifact_round_trip_and_corrupt_evidence(self):
        exported = json.loads(json.dumps(self.model.to_dict()))
        loaded = GainPolicy.from_dict(exported)
        self.assertEqual(
            self.model.estimate(self.profile), loaded.estimate(self.profile)
        )
        exported["cells"][0]["counts"]["squared"] = 1
        with self.assertRaises(ValueError):
            GainPolicy.from_dict(exported)

    def test_preceding_classifier_counts_toward_cost_cap(self):
        from parion import Policy

        router = Router(
            Catalog(
                [
                    ModelProfile(
                        "a",
                        input_price=0,
                        output_price=0,
                        max_input_tokens=20,
                        max_output_tokens=10,
                    ),
                    ModelProfile(
                        "b",
                        input_price=0,
                        output_price=0,
                        max_input_tokens=20,
                        max_output_tokens=10,
                    ),
                ]
            )
        )
        req = Request(
            "code", task="implementation", input_tokens=20, max_output_tokens=10
        )
        with self.assertRaises(PolicyUnsatisfied):
            select_profiled(
                router,
                req,
                Policy(max_cost=5),
                self.model,
                self.profile,
                premium_slot=True,
                classifier_cost=6,
            )

    def test_batch_budget_and_runtime_hard_filters(self):
        requests = [(str(i), self.profile) for i in range(10)]
        self.assertEqual(len(self.model.plan(requests, 0.3)), 3)
        best = budget_plan(
            [("x", 0.9, 5), ("y", 0.6, 3), ("z", 0.6, 3), ("unknown", 1, None)], 6
        )
        self.assertEqual(best["premium"], ["y", "z"])
        router = Router(
            Catalog(
                [ModelProfile("a"), ModelProfile("b", capabilities={"strict_json"})]
            )
        )
        req = Request(
            "secret prompt", task="implementation", output_contract="strict_json"
        )
        with self.assertRaises(PolicyUnsatisfied):
            select_profiled(
                router, req, None, self.model, self.profile, premium_slot=False
            )
        decision = select_profiled(
            router, req, None, self.model, self.profile, premium_slot=True
        )
        desc = explain(router, req, decision)
        self.assertEqual(desc["discarded"][0]["reason"], "output_contract")
        stream = io.StringIO()
        jsonl_sink(stream)(
            decision_event(
                decision, run_id="r", case_id="x", turn_id=1, policy_version="v1"
            )
        )
        self.assertNotIn(req.prompt, stream.getvalue())

    def test_sparse_profile_cannot_prefer_premium_without_support(self):
        router = Router(Catalog([ModelProfile("a"), ModelProfile("b")]))
        req = Request("code", task="implementation")
        unseen = Profile("new", "simple")
        decision = select_profiled(
            router,
            req,
            None,
            self.model,
            unseen,
            premium_slot=True,
            min_profile_samples=5,
        )
        self.assertEqual(decision.model_id, "a")
        self.assertEqual(
            select_profiled(
                router,
                req,
                None,
                self.model,
                self.profile,
                premium_slot=True,
                min_profile_samples=5,
            ).model_id,
            "b",
        )

    def test_explanation_identifies_unpriced_alternative(self):
        from parion import Policy

        router = Router(
            Catalog(
                [ModelProfile("a", input_price=0, output_price=0), ModelProfile("b")]
            )
        )
        policy = Policy(max_cost=0)
        req = Request("select", task="general", input_tokens=0, max_output_tokens=0)
        choice = asyncio.run(router.select(req, policy))
        desc = explain(router, req, choice, policy)
        self.assertEqual(
            desc["discarded"],
            [dict(model="b", revision="1", reason="unknown_cost_bound")],
        )

    def test_abstention_calibration_groups_ties(self):
        observations = [(0.7, True)] * 24 + [(0.5, False)] * 12
        self.assertEqual(len(risk_curve(observations)), 2)
        self.assertEqual(
            calibrate(observations, target_precision=0.8)["threshold"], 0.7
        )
        self.assertIsNone(calibrate(observations, target_precision=1))

    def test_quota_idempotent_and_concurrent(self):
        with tempfile.TemporaryDirectory() as temp:
            quota = PremiumWindow(Path(temp) / "q.sqlite")

            def request(i):
                return quota.admit(
                    "experiment", str(i), wants_premium=True, size=10, percent=30
                )

            with ThreadPoolExecutor(8) as pool:
                first = list(pool.map(request, range(30)))
            self.assertEqual(sum(first), 9)
            self.assertEqual(first, [request(i) for i in range(30)])

    def test_shadow_isolation_and_reserved_unknown_cost(self):
        async def trial(folder):
            shadow = ShadowEvaluator(
                Path(folder) / "ledger.sqlite", "trial", budget_microusd=10
            )
            source = [{"user": "example"}]

            async def run(rows):
                rows[0]["user"] = "changed"
                return ShadowOutcome(True, None, "v1")

            await shadow.evaluate("a", source, run, replay_safe=True, max_cost=7)
            self.assertEqual(source, [{"user": "example"}])
            with self.assertRaises(PolicyUnsatisfied):
                await shadow.evaluate("b", source, run, replay_safe=True, max_cost=4)
            self.assertEqual(shadow.ledger.balance("trial").available, 3)

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(trial(folder))

    def test_replay_never_imputes_unknown_and_matches_historical_split(self):
        rows = []
        expected = (
            [(True, True)] * 9
            + [(True, False)]
            + [(False, True)] * 5
            + [(False, False)] * 2
            + [(None, True)] * 3
        )
        for i, (a, b) in enumerate(expected):
            for arm, model, ok in [
                ("auto", "b" if a is None else "a", b if a is None else a),
                ("fixed", "b", b),
            ]:
                rows.append(
                    dict(
                        case=str(i),
                        mode=arm,
                        model=model,
                        success=ok,
                        cost_microusd=None,
                    )
                )
        report = compare_receipts(rows, economy="a", premium="b")
        self.assertEqual(
            report["paired"],
            dict(both=9, economy_only=1, premium_only=5, neither=2, missing=3),
        )
        self.assertIsNone(report["arms"]["fixed"]["upper_total_microusd"])
        result = asyncio.run(replay(_DEMO))
        self.assertFalse(result[1]["current"]["observation"]["accepted"])
        self.assertTrue(result[1]["candidate"]["observation"]["accepted"])
        self.assertIsNone(result[2]["candidate"]["observation"])
        with self.assertRaises(ValueError):
            compare_receipts(rows + rows[:1], economy="a", premium="b")

    def test_sparse_drift_slice(self):
        data = drift_report(
            [dict(window="recent", revision="v1", language="pt", accepted=False)]
        )
        self.assertIsNone(data[0]["baseline"])
        self.assertEqual(data[0]["recent"]["accepted"], dict(n=1, rate=0))
