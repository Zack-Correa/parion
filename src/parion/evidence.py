"""Offline paired evidence for two immutable executor revisions and one rubric."""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable

from .profiles import integer, label, number


def tie_key(case_id):
    return hashlib.sha256(("mtr-tie-v1/" + case_id).encode()).hexdigest()


@dataclass(frozen=True)
class PairSpec:
    economy: tuple[str, str]
    premium: tuple[str, str]
    suite: str
    workload: str

    def __post_init__(self):
        for pair in (self.economy, self.premium):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("use a deployment ID and immutable revision")
            for value in pair:
                label(value, "deployment")
        if self.economy == self.premium:
            raise ValueError("distinct deployments required")
        label(self.suite, "grading suite")
        label(self.workload, "workload conditions")


@dataclass(frozen=True)
class Profile:
    use_case: str
    complexity: str

    def __post_init__(self):
        label(self.use_case, "use case")
        label(self.complexity, "complexity")


@dataclass(frozen=True)
class Pair:
    case_id: str
    family: str
    profile: Profile
    economy_ok: bool | None
    premium_ok: bool | None

    def __post_init__(self):
        label(self.case_id, "case ID")
        label(self.family, "family")
        for value in (self.economy_ok, self.premium_ok):
            if value is not None and type(value) is not bool:
                raise ValueError("acceptance must be boolean or unknown")

    @property
    def delta(self):
        if self.economy_ok is None or self.premium_ok is None:
            return None
        return int(self.premium_ok) - int(self.economy_ok)


@dataclass(frozen=True)
class Estimate:
    gain: float
    samples: int
    domain_samples: int
    total_samples: int
    source: str
    # Descriptive uncertainty of the unshrunk cell mean; tasks must be independent.
    standard_error: float | None


@dataclass
class _Counts:
    n: int = 0
    total: int = 0
    squared: int = 0

    def add(self, gain):
        self.n += 1
        self.total += gain
        self.squared += gain * gain

    def shrink(self, prior, weight):
        return (self.total + weight * prior) / (self.n + weight)


class GainPolicy:
    """Fit once on matched outcomes. Missing alternatives never become failures."""

    def __init__(self, spec: PairSpec, training: Iterable[Pair], *, prior_samples=20):
        integer(prior_samples, "prior samples")
        if not prior_samples:
            raise ValueError("prior samples must be positive")
        self.spec = spec
        self.prior_samples = prior_samples
        self._global = _Counts()
        self._domains = defaultdict(_Counts)
        self._cells = defaultdict(_Counts)
        self.training_families = set()
        ids = set()
        for row in training:
            if row.case_id in ids:
                raise ValueError("duplicate training case")
            ids.add(row.case_id)
            self.training_families.add(row.family)
            if row.delta is None:
                continue
            for count in (
                self._global,
                self._domains[row.profile.use_case],
                self._cells[row.profile],
            ):
                count.add(row.delta)
        if not self._global.n:
            raise ValueError("paired training evidence required")

    def estimate(self, profile: Profile) -> Estimate:
        global_mean = self._global.total / self._global.n
        domain = self._domains.get(profile.use_case, _Counts())
        base = domain.shrink(global_mean, self.prior_samples)
        cell = self._cells.get(profile, _Counts())
        gain = cell.shrink(base, self.prior_samples)
        se = None
        if cell.n > 1:
            se = math.sqrt(
                max(0, cell.squared - cell.total**2 / cell.n) / ((cell.n - 1) * cell.n)
            )
        source = "profile" if cell.n else ("use_case" if domain.n else "workload")
        return Estimate(gain, cell.n, domain.n, self._global.n, source, se)

    def to_dict(self):
        """Export aggregate sufficient statistics. Family IDs and raw examples stay local."""
        return dict(
            schema=1,
            spec=asdict(self.spec),
            prior_samples=self.prior_samples,
            cells=[
                dict(profile=asdict(p), counts=asdict(count))
                for p, count in sorted(
                    self._cells.items(),
                    key=lambda item: (item[0].use_case, item[0].complexity),
                )
            ],
        )

    @classmethod
    def from_dict(cls, data):
        if type(data["schema"]) is not int or data["schema"] != 1:
            raise ValueError("unsupported paired evidence schema")
        spec = dict(data["spec"])
        for role in ("economy", "premium"):
            if not isinstance(spec[role], (list, tuple)):
                raise ValueError("expected a deployment pair")
            spec[role] = tuple(spec[role])
        policy = cls.__new__(cls)
        policy.spec = PairSpec(**spec)
        integer(data["prior_samples"], "prior samples")
        if data["prior_samples"] == 0:
            raise ValueError("positive prior required")
        policy.prior_samples = data["prior_samples"]
        policy._global = _Counts()
        policy._cells = {}
        policy._domains = defaultdict(_Counts)
        policy.training_families = set()
        for row in data["cells"]:
            profile = Profile(**row["profile"])
            count = _Counts(**row["counts"])
            integer(count.n, "sample count")
            integer(count.squared, "discordant count")
            if (
                not count.n
                or type(count.total) is not int
                or abs(count.total) > count.squared
                or count.squared > count.n
                or (count.total - count.squared) % 2
                or profile in policy._cells
            ):
                raise ValueError("inconsistent paired evidence counts")
            policy._cells[profile] = count
            for group in (policy._global, policy._domains[profile.use_case]):
                group.total += count.total
                group.squared += count.squared
                group.n += count.n
        if not policy._global.n:
            raise ValueError("empty paired evidence")
        return policy

    def plan(self, requests, share, *, fill=False):
        """Rank (request ID, profile) pairs at a premium-share ceiling, before dispatch."""
        number(share, "premium share", 1)
        ranked = []
        ids = set()
        for case_id, profile in requests:
            label(case_id, "case ID")
            if case_id in ids:
                raise ValueError("duplicate planning case")
            ids.add(case_id)
            gain = self.estimate(profile).gain
            if fill or gain > 0:
                ranked.append((-gain, tie_key(case_id), case_id))
        return {item[2] for item in sorted(ranked)[: math.floor(len(ids) * share)]}


def paired_cells(rows):
    counts = Counter(
        dict.fromkeys(("both", "economy_only", "premium_only", "neither", "missing"), 0)
    )
    for row in rows:
        if row.delta is None:
            counts["missing"] += 1
        else:
            key = (
                ("both" if row.premium_ok else "economy_only")
                if row.economy_ok
                else ("premium_only" if row.premium_ok else "neither")
            )
            counts[key] += 1
    return dict(counts)


def risk_curve(observations):
    """(confidence, correct) on calibration data; include ties at the same threshold."""
    buckets = defaultdict(lambda: [0, 0])
    for score, correct in observations:
        number(score, "classifier score")
        if type(correct) is not bool:
            raise ValueError("correct must be boolean")
        buckets[score][0] += 1
        buckets[score][1] += int(correct)
    total = sum(n for n, _ in buckets.values())
    accepted = hits = 0
    curve = []
    for score, (n, right) in sorted(buckets.items(), reverse=True):
        accepted += n
        hits += right
        curve.append(
            dict(
                threshold=score,
                routed=accepted,
                correct=hits,
                coverage=accepted / total,
                precision=hits / accepted,
            )
        )
    return curve


def select_profiled(
    router,
    request,
    policy,
    evidence,
    profile,
    *,
    premium_slot,
    min_profile_samples=0,
    min_gain=0,
    classifier_cost=0,
    classifier_ms=0,
):
    """Select within the evidence pair. The host supplies task, profile and quota admission."""
    from dataclasses import replace
    from .routing import NoCompatibleModel, PolicyUnsatisfied, _eligible

    if request.task is None:
        raise ValueError("resolve the task before applying profile evidence")
    if type(premium_slot) is not bool:
        raise ValueError("premium_slot must be boolean")
    integer(min_profile_samples, "minimum profile evidence")
    number(min_gain, "minimum gain", 1)
    integer(classifier_cost, "classifier charge or upper bound")
    number(classifier_ms, "classifier elapsed time")
    spec = evidence.spec
    active = {(m.id, m.revision): m for m in router.catalog.models}
    if spec.economy not in active or spec.premium not in active:
        raise NoCompatibleModel("evidence revisions must be active")
    cheap, strong = active[spec.economy], active[spec.premium]
    eligible = tuple(m for m in (cheap, strong) if _eligible(m, request))
    if not eligible:
        raise NoCompatibleModel("neither measured revision meets the request")
    estimate = evidence.estimate(profile)
    prefer = (
        premium_slot
        and estimate.samples >= min_profile_samples
        and estimate.gain > min_gain
    )
    for candidate in (strong, cheap) if prefer else (cheap, strong):
        if candidate not in eligible or (candidate is strong and not premium_slot):
            continue
        try:
            choice = router._choose(
                eligible,
                request.task,
                request,
                policy,
                "profile",
                charge=classifier_cost,
                elapsed=classifier_ms,
                pinned=candidate,
            )
        except PolicyUnsatisfied:
            continue
        metric = candidate.measurements.get(request.task)
        return replace(
            choice,
            basis="paired_profile",
            classifier_reserved=classifier_cost,
            classifier_ms=classifier_ms,
            quality=choice.quality if policy else (metric.quality if metric else None),
        )
    raise PolicyUnsatisfied(
        "no measured revision fits the policy and premium allocation"
    )


def calibrate(observations, *, target_precision, min_routed=20):
    """Maximum coverage threshold whose Wilson lower precision bound clears the target."""
    number(target_precision, "target precision", 1)
    integer(min_routed, "minimum routed examples")
    if min_routed < 1:
        raise ValueError("positive sample minimum required")
    best = None
    for row in risk_curve(observations):
        n, p = row["routed"], row["precision"]
        z = 1.959963984540054
        lower = (
            p + z * z / (2 * n) - z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
        ) / (1 + z * z / n)
        if n >= min_routed and lower >= target_precision:
            best = dict(row, lower_precision=lower)
    return best


def budget_plan(opportunities, extra_budget):
    """Exact offline upgrade allocation for integer extra costs and additive expected gains."""
    integer(extra_budget, "extra budget")
    # Pareto frontier: at each retained spend keep only the greatest attainable benefit.
    frontier = {0: (0.0, ())}
    ids = set()
    for case_id, gain, cost in opportunities:
        label(case_id, "case")
        if case_id in ids:
            raise ValueError("duplicate upgrade opportunity")
        ids.add(case_id)
        if cost is None:  # Unknown extra cost cannot fit a hard dollar ceiling.
            continue
        integer(cost, "extra cost")
        if type(gain) not in (int, float) or not math.isfinite(gain):
            raise ValueError("finite gain required")
        if gain <= 0 or cost > extra_budget:
            continue
        candidates = frontier.copy()
        for spend, (value, chosen) in frontier.items():
            total = spend + cost
            if total <= extra_budget and (
                total not in candidates or value + gain > candidates[total][0]
            ):
                candidates[total] = (value + gain, (*chosen, case_id))
        frontier = {}
        top = -1.0
        for spend, (value, chosen) in sorted(candidates.items()):
            if value > top:
                frontier[spend] = (value, chosen)
                top = value
    spend = max(frontier)
    gain, chosen = frontier[spend]
    return dict(extra_cost=spend, gain=gain, premium=list(chosen))
