"""Whole-flow acceptance evidence, optionally conditioned on neighboring workloads."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from types import MappingProxyType

from .profiles import integer, label, number

Revision = tuple[str, str]


@lru_cache(maxsize=1024)
def _exact_lower(hits, n, confidence):
    """Invert the one-sided binomial upper tail at 1-confidence."""
    if confidence == 0 or hits == 0:
        return hits / n
    target = math.log1p(-confidence)
    if hits == n:
        return math.exp(target / n)
    coefficients = [
        math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1)
        for j in range(hits, n + 1)
    ]
    low, high = 0.0, 1.0
    for _ in range(54):
        mid = (low + high) / 2
        if mid == low or mid == high:
            break
        lp, lq = math.log(mid), math.log1p(-mid)
        terms = [v + j * lp + (n - j) * lq for j, v in enumerate(coefficients, hits)]
        peak = max(terms)
        log_tail = peak + math.log(math.fsum(math.exp(v - peak) for v in terms))
        if log_tail < target:
            low = mid
        else:
            high = mid
    return low


def _quality_upper(losses, gains, n, confidence, comparisons):
    """Upper bound for paired loss, using simultaneous exact discordance tails."""
    if confidence == 0:
        return (losses - gains) / n
    level = 1 - (1 - confidence) / (2 * comparisons)
    if level >= 1:
        return 1.0
    return 1 - _exact_lower(n - losses, n, level) - _exact_lower(gains, n, level)


def _cluster_losses(differences):
    """Bound any within-family mean by its maximum paired loss (-1, 0, or +1).

    With independent, identically sampled families, exact bounds on these two
    disjoint events bound the expected loss for an equally weighted family.
    Cases within a family can be arbitrarily dependent.
    """
    worst = {}
    for cluster, delta in differences:
        if cluster is None:
            return None
        worst[cluster] = max(delta, worst.get(cluster, -1))
    return list(worst.values())


def _revision(key):
    if not isinstance(key, tuple) or len(key) != 2:
        raise ValueError("expected a (deployment, revision) pair")
    for v in key:
        label(v, "deployment or revision")


@dataclass(frozen=True)
class Embedding:
    """An encoder/version namespace and its unit vector. The host owns encoding."""

    space: str
    values: tuple[float, ...]

    def __post_init__(self):
        label(self.space, "embedding space")
        values = tuple(self.values)
        if not values or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in values
        ):
            raise ValueError("embedding coordinates must be finite numbers")
        scale = max(map(abs, values))
        if not scale:
            raise ValueError("embedding must be nonzero")
        # Keep serialized unit coordinates stable when rebuilding an evidence pack.
        if abs(math.hypot(*values) - 1.0) <= 4 * math.ulp(1.0):
            object.__setattr__(self, "values", values)
            return
        scaled = tuple(v / scale for v in values)
        length = math.hypot(*scaled)
        object.__setattr__(self, "values", tuple(v / length for v in scaled))


def _nearest_cases(query, cases, limit, min_similarity, *, positive_only=False):
    """Retrieve normalized vectors within one encoder space, breaking ties by case ID."""
    if query is None:
        return ()
    if not isinstance(query, Embedding):
        raise ValueError("expected a query embedding")
    scored = []
    for case in cases:
        v = case.embedding
        if v is None or v.space != query.space:
            continue
        if len(v.values) != len(query.values):
            raise ValueError("query and index dimensions differ in the same embedding space")
        similarity = (1.0 if v.values == query.values else
                      math.fsum(x * y for x, y in zip(v.values, query.values)))
        if similarity >= min_similarity and (not positive_only or similarity > 0):
            scored.append((-similarity, case.case_id, case))
    return tuple(case for _, _, case in sorted(scored)[:limit])


@dataclass(frozen=True)
class FlowCase:
    """One independently graded input or complete session, with one outcome per tested revision."""

    case_id: str
    outcomes: Mapping[Revision, bool]
    embedding: Embedding | None = None
    cluster_id: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        label(self.case_id, "case ID")
        if self.cluster_id is not None:
            label(self.cluster_id, "cluster identity")
        outcomes = dict(self.outcomes)
        for key, accepted in outcomes.items():
            _revision(key)
            if type(accepted) is not bool:
                raise ValueError(
                    "observed acceptance must be boolean; omit unobserved models"
                )
        if self.embedding is not None and not isinstance(self.embedding, Embedding):
            raise ValueError("invalid case embedding")
        object.__setattr__(self, "outcomes", MappingProxyType(outcomes))


@dataclass(frozen=True)
class FlowAssessment:
    eligible: bool
    reason: str
    source: str
    samples: int
    lower_quality: float | None
    observed_rate: float | None = field(default=None, kw_only=True)
    independent_clusters: int | None = field(default=None, kw_only=True)
    upper_quality_loss: float | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class FlowPolicy:
    """Admission on a single versioned flow/rubric; confidence zero uses observed means."""

    name: str
    cases: tuple[FlowCase, ...]
    min_quality: float
    min_cases: int = 5
    confidence: float = 0.95
    neighbors: int = 8
    min_similarity: float = 0.65
    pin_session: bool = True
    reference: Revision | None = None
    max_quality_loss: float | None = None
    bound_method: str = field(default="exact_binomial", kw_only=True)
    experimental_semantic: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        label(self.name, "flow name")
        if self.bound_method not in ("hoeffding", "exact_binomial"):
            raise ValueError("unknown acceptance bound method")
        number(self.min_quality, "minimum flow quality", 1)
        number(self.confidence, "confidence", 1)
        number(self.min_similarity, "minimum cosine similarity", 1)
        if self.confidence == 1:
            raise ValueError("confidence must be below one")
        if type(self.experimental_semantic) is not bool:
            raise ValueError("experimental_semantic must be boolean")
        if type(self.pin_session) is not bool:
            raise ValueError("pin_session must be boolean")
        for n in (self.min_cases, self.neighbors):
            integer(n, "case count")
            if not n:
                raise ValueError("case counts must be positive")
        if (self.reference is None) != (self.max_quality_loss is None):
            raise ValueError(
                "provide both a reference revision and an allowed quality loss"
            )
        if self.reference is not None:
            _revision(self.reference)
            number(self.max_quality_loss, "allowed quality loss", 1)
        cases = tuple(self.cases)
        if not all(isinstance(c, FlowCase) for c in cases) or len(
            {c.case_id for c in cases}
        ) != len(cases):
            raise ValueError("flow cases require unique IDs")
        spaces = {}
        for case in cases:
            v = case.embedding
            if v and spaces.setdefault(v.space, len(v.values)) != len(v.values):
                raise ValueError("inconsistent embedding dimension within one space")
        object.__setattr__(self, "cases", cases)

    def _neighbors(self, query):
        return _nearest_cases(query, self.cases, self.neighbors, self.min_similarity)

    def _score(self, key, cases, source, comparisons):
        observed = [c for c in cases if key in c.outcomes]
        n = len(observed)
        rate = sum(c.outcomes[key] for c in observed) / n if n else None
        # Query-dependent neighborhoods only provide an exploratory veto.
        confidence = 0 if source == "semantic" else self.confidence
        lower = upper = count = None
        reason = "eligible"
        if n < self.min_cases:
            reason = "insufficient_cases"
        elif confidence and n != len(cases):
            reason = "incomplete_cases"
        else:
            failures = _cluster_losses((c.cluster_id, int(not c.outcomes[key])) for c in observed)
            count = len(failures) if failures is not None else None
            if confidence and (count is None or count < self.min_cases):
                reason = "insufficient_clusters"
            else:
                hits = n * rate if not confidence else failures.count(0)
                units = n if not confidence else count
                alpha = (1 - confidence) / comparisons
                if not confidence:
                    lower = rate
                elif 1 - alpha >= 1:
                    lower = 0.0
                elif self.bound_method == "exact_binomial":
                    lower = _exact_lower(hits, units, 1 - alpha)
                else:
                    lower = max(0.0, hits / units - math.sqrt(-math.log(alpha) / (2 * units)))
                if lower < self.min_quality:
                    reason = "quality_floor"
        if reason == "eligible" and self.reference is not None and key != self.reference:
            pairs = [(c.cluster_id, int(c.outcomes[self.reference]) - int(c.outcomes[key]))
                     for c in observed if self.reference in c.outcomes]
            if len(pairs) < self.min_cases or (confidence and len(pairs) != n):
                reason = "insufficient_pairs"
            else:
                differences = _cluster_losses(pairs) if confidence else [d for _, d in pairs]
                upper = _quality_upper(differences.count(1), differences.count(-1),
                                       len(differences), confidence, comparisons)
                if upper > self.max_quality_loss:
                    reason = "reference_loss"
        return FlowAssessment(reason == "eligible", reason, source, n, lower, observed_rate=rate,
                              independent_clusters=count, upper_quality_loss=upper)

    def assessments(
        self, revisions: Iterable[Revision], embedding: Embedding | None = None
    ):
        """Prespecified aggregate bounds across all measured revisions; optional local veto."""
        keys = tuple(revisions)
        family = {k for c in self.cases for k in c.outcomes} | set(keys)
        comparisons = max(1, len(family) + (len(family - {self.reference}) if self.reference else 0))
        nearby = self._neighbors(embedding) if self.experimental_semantic else ()
        results = {}
        for key in keys:
            _revision(key)
            result = self._score(key, self.cases, "aggregate", comparisons)
            if result.eligible and nearby:
                local = self._score(key, nearby, "semantic", comparisons)
                if not local.eligible and local.reason not in ("insufficient_cases", "insufficient_pairs"):
                    result = local
            results[key] = result
        return MappingProxyType(results)

    def assess(self, revision: Revision, embedding: Embedding | None = None):
        return self.assessments((revision,), embedding)[revision]
