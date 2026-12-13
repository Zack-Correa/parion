import math
import unittest
from dataclasses import replace

from parion.evidence import Pair, PairSpec, Profile
from parion.experimental import (
    Example,
    NeighborhoodGain,
    incremental_utility,
)
from parion.flows import Embedding, FlowCase, FlowPolicy

A, B = ("small", "r1"), ("large", "r1")
SPEC = PairSpec(A, B, "all-answers/v1", "session-entry")
PROFILE = Profile("schedule", "simple")
V = Embedding("encoder-v1", (1, 0))


class AdmissionBounds(unittest.TestCase):
    def assessment(self, hits, n, confidence=0.95):
        cases = [FlowCase(str(i), {A: i < hits}, cluster_id=str(i)) for i in range(n)]
        return FlowPolicy(
            "f",
            cases,
            0,
            min_cases=1,
            confidence=confidence,
            bound_method="exact_binomial",
        ).assess(A)

    def test_exact_bounds_and_observed_rate(self):
        for n in (3, 8, 20):
            self.assertEqual(self.assessment(0, n).lower_quality, 0)
            self.assertAlmostEqual(
                self.assessment(1, n).lower_quality, 1 - 0.95 ** (1 / n)
            )
            self.assertAlmostEqual(self.assessment(n, n).lower_quality, 0.05 ** (1 / n))
        # Independent inversion check for a nontrivial upper tail.
        a = self.assessment(4, 9)
        p = a.lower_quality
        tail = sum(math.comb(9, j) * p**j * (1 - p) ** (9 - j) for j in range(4, 10))
        self.assertAlmostEqual(tail, 0.05)
        self.assertEqual(a.observed_rate, 4 / 9)
        self.assertEqual(self.assessment(4, 9, 0).lower_quality, 4 / 9)

    def test_unknown_and_changed_revision_abstain(self):
        policy = FlowPolicy(
            "f", [FlowCase("x", {A: True})], 0.5, bound_method="exact_binomial"
        )
        self.assertIsNone(policy.assess(B).observed_rate)
        self.assertFalse(policy.assess((A[0], "r2")).eligible)
        self.assertIsNone(policy.assess(A).lower_quality)
        self.assertEqual(policy.assess(A).observed_rate, 1)
        with self.assertRaises(ValueError):
            replace(policy, bound_method="unsupported")


class PairedNeighborhood(unittest.TestCase):
    def record(self, i, e, p, v=V, signals=()):
        return Example(Pair(str(i), "family", PROFILE, e, p), v, frozenset(signals))

    def test_negative_zero_and_unknown_are_distinct(self):
        examples = [
            self.record(1, True, False),
            self.record(2, True, True),
            self.record(3, None, True),
            self.record(4, True, False),
        ]
        policy = NeighborhoodGain(SPEC, examples)
        pred = policy.estimate(PROFILE, V, spec=SPEC, k=4)
        self.assertAlmostEqual(pred.gain, -2 / 3)
        self.assertAlmostEqual(pred.variance, 1 / 3)
        self.assertEqual((pred.effective_n, pred.missing), (3, 1))
        self.assertEqual(pred.neighbors, ("1", "2", "3", "4"))
        unknown = NeighborhoodGain(SPEC, [self.record(1, False, None)])
        self.assertIsNone(unknown.estimate(PROFILE, V, spec=SPEC).gain)

    def test_effective_support_and_fallback(self):
        policy = NeighborhoodGain(
            SPEC,
            [
                self.record(1, True, False, signals=("match",)),
                self.record(2, False, True),
                self.record(3, True, True),
            ],
        )
        pred = policy.estimate(
            PROFILE, V, spec=SPEC, k=3, signals={"match"}, hybrid=True
        )
        self.assertAlmostEqual(pred.effective_n, 16 / 6)
        self.assertIsNotNone(pred.fallback_reason)
        self.assertEqual(pred.gain, 0)
        mismatch = policy.estimate(PROFILE, Embedding("new", (0, 1)), spec=SPEC)
        self.assertEqual(mismatch.neighbors, ())
        with self.assertRaises(ValueError):
            policy.estimate(PROFILE, Embedding(V.space, (1, 0, 0)), spec=SPEC)
        with self.assertRaises(ValueError):
            policy.estimate(PROFILE, V, spec=replace(SPEC, premium=(B[0], "r2")))
        with self.assertRaises(ValueError):
            NeighborhoodGain(SPEC, [self.record(1, True, True)] * 2)

    def test_utility_preserves_sign_and_unpriced_overheads(self):
        def utility(gain, cost, overhead=0):
            return incremental_utility(
                gain,
                acceptance_value=0.1,
                incremental_cost=cost,
                switching_overhead=overhead,
            )

        self.assertAlmostEqual(utility(-0.2, -0.03), 0.01)
        self.assertLess(utility(0.2, 0.03), 0)
        self.assertIsNone(utility(0.5, 0, None))
        self.assertIsNone(utility(None, 0))
        self.assertIsNone(utility(0.5, None))
        with self.assertRaises(ValueError):
            utility(1.5, 0)
