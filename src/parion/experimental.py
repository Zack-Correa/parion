"""Opt-in estimators for paired evidence. These functions never authorize a dispatch."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from .evidence import GainPolicy, Pair, PairSpec, Profile
from .flows import Embedding
from .profiles import integer, number


@dataclass(frozen=True)
class Example:
    pair: Pair
    vector: Embedding
    signals: frozenset[str] = frozenset()

    def __post_init__(self):
        if isinstance(self.signals, str):
            raise ValueError("expected a collection of named signals")
        signals = frozenset(self.signals)
        if not all(isinstance(s, str) and s for s in signals):
            raise ValueError("expected nonempty signal names")
        object.__setattr__(self, "signals", signals)


@dataclass(frozen=True)
class Uplift:
    gain: float | None
    source: str
    neighbors: tuple[str, ...]
    effective_n: float
    missing: int
    variance: float | None
    fallback_reason: str | None


class NeighborhoodGain:
    """Estimate the paired difference within one deployment pair, rubric and workload."""

    def __init__(self, spec: PairSpec, examples: Iterable[Example]):
        self.spec = spec
        self.examples = tuple(examples)
        dimensions = {}
        for example in self.examples:
            if dimensions.setdefault(
                example.vector.space, len(example.vector.values)
            ) != len(example.vector.values):
                raise ValueError("inconsistent encoder dimensions")
        rows = [e.pair for e in self.examples]
        if len({r.case_id for r in rows}) != len(rows):
            raise ValueError("duplicate paired case")
        self.profile = (
            GainPolicy(spec, rows) if any(r.delta is not None for r in rows) else None
        )

    def estimate(
        self,
        profile: Profile,
        vector: Embedding,
        *,
        spec: PairSpec,
        k=4,
        min_effective=3,
        min_similarity=0.30,
        signals=frozenset(),
        hybrid=False,
    ):
        if spec != self.spec:
            raise ValueError(
                "deployment revisions, workload or rubric differ from registration"
            )
        integer(k, "neighbors")
        number(min_effective, "minimum effective count")
        number(min_similarity, "minimum cosine", 1)
        if k < 1 or min_effective < 1:
            raise ValueError("positive evidence counts required")
        ranked = []
        for e in self.examples:
            if e.vector.space != vector.space:
                continue
            if len(e.vector.values) != len(vector.values):
                raise ValueError("mismatched encoder dimensions")
            cosine = math.fsum(x * y for x, y in zip(e.vector.values, vector.values))
            if cosine > 0 and cosine >= min_similarity:
                weight = cosine * (1 + len(signals & e.signals) if hybrid else 1)
                ranked.append((-weight, e.pair.case_id, e.pair.delta))
        nearest = sorted(ranked)[:k]
        known = [(-neg, delta) for neg, _, delta in nearest if delta is not None]
        total = sum(w for w, _ in known)
        squares = sum(w * w for w, _ in known)
        effective = total * total / squares if squares else 0.0
        ids = tuple(key for _, key, _ in nearest)
        missing = len(nearest) - len(known)
        if effective + 1e-12 < min_effective:
            prior = self.profile.estimate(profile) if self.profile else None
            return Uplift(
                prior.gain if prior else None,
                prior.source if prior else "unknown",
                ids,
                effective,
                missing,
                None,
                "insufficient_paired_support",
            )
        gain = sum(w * d for w, d in known) / total
        denominator = total - squares / total
        variance = (
            sum(w * (d - gain) ** 2 for w, d in known) / denominator
            if denominator > 0
            else None
        )
        return Uplift(
            gain,
            "hybrid" if hybrid else "semantic",
            ids,
            effective,
            missing,
            variance,
            None,
        )


def incremental_utility(
    gain, *, acceptance_value, incremental_cost, switching_overhead
):
    """Expected incremental monetary value for an already eligible alternative; None is unknown."""
    number(acceptance_value, "value of acceptance")
    if gain is None or incremental_cost is None or switching_overhead is None:
        return None
    if type(gain) not in (float, int) or not math.isfinite(gain) or abs(gain) > 1:
        raise ValueError("expected acceptance difference in [-1, 1]")
    if type(incremental_cost) not in (float, int) or not math.isfinite(
        incremental_cost
    ):
        raise ValueError("expected finite cost difference")
    number(switching_overhead, "switching overhead")
    return gain * acceptance_value - incremental_cost - switching_overhead
