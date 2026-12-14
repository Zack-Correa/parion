"""Generalist serving with capability filtering, empirical retrieval and a durable budget."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from .utility import _resource as maintenance_panels
from .budget import _ledger_call
from .general_evidence import Signal, estimate, knowledge, neighborhood
from .profiles import ModelProfile, integer, label, number
from .requirements import represent
from .routing import PolicyUnsatisfied, Request, _cost, _eligible
from .serving import ServingReceipt
from .transports import Invocation, Prepared, Unsupported


@dataclass(frozen=True)
class PairedRisk:
    """Historical outcomes for this candidate against one fully bound reference."""

    reference: ModelProfile
    cases: int
    losses: int
    gains: int

    def __post_init__(self):
        for count in (self.cases, self.losses, self.gains):
            integer(count, "paired count")
        if not self.cases or self.losses + self.gains > self.cases:
            raise ValueError("invalid paired counts")

    def bounds(self, prior_loss):
        # Two weak, exchangeable task-prior observations. One posterior standard
        # deviation is an operational risk allowance, not a frequentist guarantee.
        n = self.cases + 2
        loss = (self.losses + 2 * prior_loss) / n
        gain = (self.gains + 2 * prior_loss) / n
        net = loss - gain
        return (
            net + math.sqrt(max(0, loss + gain - net * net) / (n + 1)),
            loss + math.sqrt(loss * (1 - loss) / (n + 1)),
        )


@dataclass(frozen=True)
class Deployment:
    profile: ModelProfile
    adapter: object = field(repr=False)
    observations: tuple[Signal, ...] = ()
    peer_group: str | None = None
    typical_seconds: float | None = None
    cache_write_price: int | None = None
    paired: PairedRisk | None = None
    compute_role: str | None = None
    signals: tuple = field(init=False, repr=False)

    def __post_init__(self):
        if not self.profile.execution:
            raise ValueError("each deployment requires a provider-native identity")
        if self.peer_group is not None:
            label(self.peer_group, "host-declared comparable capability group")
        if self.compute_role not in {
            None,
            "full-reasoning",
            "intermediate-compute",
            "reduced-compute",
            "compact-direct",
        }:
            raise ValueError("unknown transferable computation role")
        if self.typical_seconds is not None:
            number(self.typical_seconds, "host latency estimate")
        if self.cache_write_price is not None:
            integer(self.cache_write_price, "cache write tariff")
            ceiling = self.profile.max_input_price
            if ceiling is None:
                ceiling = self.profile.input_price
            if ceiling is None or self.cache_write_price > ceiling:
                raise ValueError("maximum input tariff must cover cache writes")
        object.__setattr__(
            self,
            "signals",
            tuple((s, represent(s.example).vector if s.example else None) for s in self.observations),
        )

    @property
    def identity(self):
        return self.profile.id, self.profile.revision, self.profile.execution


@dataclass(frozen=True)
class Preferences:
    mode: str = "balanced"
    premium_microusd: int = 0
    value_per_second: int | None = None
    failure_value: int = 5000
    max_net_loss: float = 0.06
    max_individual_loss: float = 0.16

    def __post_init__(self):
        if self.mode not in {"savings", "balanced", "speed"}:
            raise ValueError("unknown preference")
        for x in (self.premium_microusd, self.failure_value):
            integer(x, "utility amount")
        if self.value_per_second is not None:
            integer(self.value_per_second, "value of time")
        if self.mode == "savings" and (self.premium_microusd or self.value_per_second):
            raise ValueError("savings requires a zero premium and zero time value")
        number(self.max_net_loss, "maximum estimated net loss", 1)
        number(self.max_individual_loss, "maximum estimated individual loss", 1)

    @property
    def time_value(self):
        if self.value_per_second is not None:
            return self.value_per_second
        return {"savings": 0, "balanced": 200, "speed": 1000}[self.mode]


@dataclass(frozen=True)
class Session:
    """Pass the returned immutable state to the next dependent turn."""

    id: str
    last: tuple | None = None
    failed: bool = False
    # Configuration IDs whose response in this session stopped at the output cap.
    exhausted: tuple[str, ...] = ()

    def __post_init__(self):
        label(self.id, "session ID")
        object.__setattr__(self, "exhausted", tuple(dict.fromkeys(self.exhausted)))


@dataclass(frozen=True)
class Choice:
    profile: ModelProfile
    reference: str
    reason: str
    axes: tuple
    estimates: dict
    excluded: dict
    frontier: tuple
    cost_bound_microusd: int
    expected_utility_gain: float | None
    # Every blocking reason per excluded candidate; `excluded` keeps the first one.
    reasons: dict = field(default_factory=dict)
    # Diagnostics for the host. They never change the selected configuration.
    warnings: tuple = ()


class IdentityMismatch(ValueError):
    """The bill was reconciled, but the returned execution identity differed."""


class GeneralistEngine:
    def __init__(
        self,
        deployments,
        *,
        reference,
        max_output_tokens,
        preferences=None,
        switch_seconds=0.0,
        switch_fee_microusd=0,
    ):
        entries = tuple(deployments)
        self.catalog = MappingProxyType({d.profile.id: d for d in entries})
        if reference not in self.catalog or len(entries) != len(self.catalog):
            raise ValueError("register unique configuration IDs including the reference")
        self.reference = reference
        integer(max_output_tokens, "output cap")
        if not max_output_tokens:
            raise ValueError("output cap must be positive")
        self.limit = max_output_tokens
        self.preferences = preferences or Preferences()
        number(switch_seconds, "handoff latency")
        integer(switch_fee_microusd, "handoff fee")
        self.switch_seconds, self.switch_fee = switch_seconds, switch_fee_microusd
        self._bank, self._panels = knowledge(), maintenance_panels()
        self._mismatches = set()

    def _plan(self, call, session, *, budget, allowed=None, cache_tokens=0):
        integer(budget, "request budget")
        integer(cache_tokens, "host-confirmed reusable prefix tokens")
        call = Invocation(call) if isinstance(call, str) else call
        instruction = call.prompt
        if call.history and len(instruction) < 100 and not represent(instruction).axes:
            previous = next((text for role, text in reversed(call.history) if role == "user"), "")
            instruction = previous[-8192:] + "\n" + instruction
        req = represent(
            instruction,
            turns=1 + len(call.history) + int(session.last is not None),
            tools="tools" in call.required,
            structured="structured" in call.required,
        )
        prior = neighborhood(req, self._bank["priors"])
        pref, ref = self.preferences, self.catalog[self.reference]
        ref_cfg = ref.profile.execution
        excluded, rows, quotes, prepared = {}, {}, {}, {}
        unrepresentable = []
        sent_to = set(self.catalog) if allowed is None else set(allowed)
        if sent_to - self.catalog.keys():
            raise ValueError("unknown authorized configuration")
        for key, deployment in self.catalog.items():
            p = deployment.profile
            if key not in sent_to:
                excluded[key] = "unauthorized"
                continue
            if deployment.identity in self._mismatches:
                excluded[key] = "identity_mismatch"
                continue
            if not call.required <= p.capabilities:
                excluded[key] = "required_capability"
                continue
            try:
                wire = deployment.adapter.prepare(p, call, self.limit)
            except Unsupported as error:
                excluded[key] = str(error)
                unrepresentable.append(key)
                continue
            if not isinstance(wire, Prepared):
                raise ValueError("adapter must return a bounded Prepared input")
            envelope = Request(
                call.prompt,
                required=call.required,
                input_tokens=wire.input_tokens,
                max_output_tokens=self.limit,
            )
            if not _eligible(p, envelope):
                excluded[key] = "context_or_output_capacity"
                continue
            bound = _cost(p, wire.input_tokens, self.limit, upper_bound=True)
            if bound is None or p.input_price is None:
                excluded[key] = "incomplete_tariff"
                continue
            warm = session.last == deployment.identity and not session.failed
            switching = session.last is not None and session.last != deployment.identity
            if warm and cache_tokens > wire.input_tokens:
                raise ValueError("reusable prefix exceeds prepared input")
            cache = cache_tokens if warm and p.cache_read_price is not None else 0
            paired = (
                ref_cfg.provider == p.execution.provider
                and ref.profile.revision == ref_cfg.deployment
                and (ref_cfg.effort_key, ref_cfg.effort_value) == (p.execution.effort_key, "high")
                and (
                    ref_cfg.deployment
                    == ("gpt-5.6-luna" if ref_cfg.provider == "openai" else "gpt-5.6-sol")
                )
                and ref_cfg.generation_parameters == p.execution.generation_parameters
            )
            row = estimate(
                deployment,
                call,
                req,
                wire,
                self.limit,
                prior,
                cache=cache,
                paired_reference=paired,
                bank=self._bank,
                panels=self._panels,
                anchor_role=ref.compute_role,
            )
            pair = deployment.paired
            if pair and pair.reference == ref.profile and "local" in row.evidence:
                net, gross = pair.bounds(prior[1])
                row = replace(
                    row,
                    net_upper=net,
                    gross=gross,
                    uncertainty=0.0,
                    evidence=row.evidence + "+paired_local_risk",
                )
            extra = self.switch_fee if switching else 0
            rows[key] = replace(
                row,
                cost=row.cost + extra,
                seconds=None
                if row.seconds is None
                else row.seconds + (self.switch_seconds if switching else 0),
            )
            prepared[key] = wire
            quotes[key] = bound + wire.extra_fee_bound + extra
            if quotes[key] > budget:
                excluded[key] = "reservation_exceeds_budget"
            elif session.failed and session.last == deployment.identity and key != self.reference:
                excluded[key] = "previous_failure_on_session"
        base = rows.get(self.reference)
        if base is None:
            raise PolicyUnsatisfied(f"cannot evaluate authorized reference: {excluded}")
        reasons = {key: [why] for key, why in excluded.items()}
        points = {}
        for key, row in rows.items():
            if key != self.reference:
                problems = self._problems(self.catalog[key], row, ref, base)
                if key in excluded:
                    reasons[key] += [p for p in problems if p not in reasons[key]]
                    continue
                if problems:
                    excluded[key] = problems[0]
                    reasons[key] = problems
                    continue
            elif key in excluded:
                continue
            points[key] = (1 - row.quality, row.cost, row.seconds)
        for key in unrepresentable:
            # Diagnostic only: would evidence also have blocked this candidate? The
            # reference's prepared input stands in for the unrepresentable one.
            p = self.catalog[key].profile
            if p.input_price is None or p.output_price is None:
                reasons[key].append("incomplete_tariff")
                continue
            proxy = estimate(
                self.catalog[key],
                call,
                req,
                prepared[self.reference],
                self.limit,
                prior,
                cache=0,
                paired_reference=False,
                bank=self._bank,
                panels=self._panels,
                anchor_role=ref.compute_role,
            )
            for point in (proxy, base):
                if "tariff" in point.evidence or "insufficient" in point.evidence:
                    if point.evidence not in reasons[key]:
                        reasons[key].append(point.evidence)
        warnings = ()
        if self.reference in session.exhausted:
            warnings = ("reference_exhausted_output_cap",)
        if not points:
            raise PolicyUnsatisfied(f"no authorized affordable decision: {excluded}")

        def coords(point):
            # An unknown elapsed time never competes on fabricated latency.
            return point[:2] if point[2] is None else point

        def dominates(a, b):
            a, b = coords(a), coords(b)
            return len(a) == len(b) and a != b and all(x <= y for x, y in zip(a, b))

        frontier = tuple(
            k for k, p in points.items() if not any(dominates(o, p) for o in points.values())
        )

        def loss(row):
            return (
                row.cost + pref.failure_value * (1 - row.quality) + pref.time_value * (row.seconds or 0)
            )

        winner = min(frontier, key=lambda k: (loss(rows[k]), k != self.reference, k))
        reason = "maximum_expected_utility"
        if winner == self.reference:
            reason = "reference_under_utility" if len(points) > 1 else "reference_only_eligible"
            if not any(k != self.reference and k in rows and k not in excluded for k in rows):
                if any("evidence" in v or "tariff" in v for v in excluded.values()):
                    reason = "abstained_insufficient_evidence"
        choice = Choice(
            self.catalog[winner].profile,
            self.reference,
            reason,
            req.axes,
            rows,
            excluded,
            frontier,
            quotes[winner],
            loss(base) - loss(rows[winner]) if winner != self.reference else 0.0,
            {key: tuple(why) for key, why in reasons.items()},
            warnings,
        )
        return choice, prepared[winner]

    def _reject(self, binding, row, ref, base):
        problems = self._problems(binding, row, ref, base)
        return problems[0] if problems else None

    def _problems(self, binding, row, ref, base):
        """All blocking reasons, in the order `_reject` has always reported them."""
        pref, found = self.preferences, []

        def add(problem):
            if problem not in found:
                found.append(problem)

        for point in (row, base):
            if "tariff" in point.evidence or "insufficient" in point.evidence:
                add(point.evidence)
        if "compute_role_transfer" in (row.evidence, base.evidence) and row.evidence != base.evidence:
            add("incompatible_transfer_evidence")
        if row.evidence.startswith("declared_peer") or base.evidence.startswith("declared_peer"):
            if not ref.peer_group or binding.peer_group != ref.peer_group:
                add("incompatible_peer_evidence")
        if pref.time_value and (
            row.evidence.endswith("pooled_time") != base.evidence.endswith("pooled_time")
        ):
            add("incomparable_latency_evidence")
        if pref.time_value and (base.seconds is None or row.seconds is None):
            add("insufficient_latency_evidence")
        if row.cost > base.cost + pref.premium_microusd:
            add("expected_premium_limit")
        margin = max(row.uncertainty, base.uncertainty)
        net = (
            base.quality - row.quality + margin
            if row.net_upper is None
            else max(row.net_upper, base.quality - row.quality)
        )
        gross = min(base.quality, 1 - row.quality) if row.gross is None else row.gross
        if (
            net > pref.max_net_loss
            or gross + (margin if row.net_upper is None else 0) > pref.max_individual_loss
        ):
            add("estimated_quality_risk")
        return found

    def decide(self, call, session, *, budget, **constraints):
        return self._plan(call, session, budget=budget, **constraints)[0]

    async def serve(
        self, call, *, session, ledger, attempt_id, budget=None, accepted=None, **constraints
    ):
        """One authorized dispatch. A transport error retains its reservation for reconciliation."""
        available = (await _ledger_call(ledger.balance, session.id)).available
        if budget is not None:
            integer(budget, "request budget")
        choice, wire = self._plan(
            call,
            session,
            budget=max(0, available) if budget is None else min(budget, max(0, available)),
            **constraints,
        )
        deployment = self.catalog[choice.profile.id]
        key = (session.id, attempt_id)
        await _ledger_call(
            ledger.reserve_dispatch,
            *key,
            choice.cost_bound_microusd,
            on_cancel=lambda: ledger.settle(*key, inference_cost=0),
        )
        receipt = await deployment.adapter.execute(wire, choice.profile, attempt_id)
        if not isinstance(receipt, ServingReceipt):
            raise ValueError("adapter must return a ServingReceipt")
        if receipt.cost_microusd is not None:
            integer(receipt.cost_microusd, "provider charge")
            if session.last is not None and session.last != deployment.identity:
                receipt = replace(receipt, cost_microusd=receipt.cost_microusd + self.switch_fee)
        await _ledger_call(ledger.settle, *key, inference_cost=receipt.cost_microusd)
        if receipt.actual_config is not None and receipt.actual_config != deployment.identity[:2]:
            self._mismatches.add(deployment.identity)
            raise IdentityMismatch("billed identity differs from selection; registration quarantined")
        # A missing attestation cannot justify cache reuse or a verified session pin.
        last = deployment.identity if receipt.actual_config is not None else None
        failed = False if accepted is None else not accepted(receipt.value)
        exhausted = session.exhausted
        if receipt.output_exhausted:
            exhausted += (choice.profile.id,)
        return choice, receipt, Session(session.id, last, failed, exhausted)
