"""Generalist serving with capability filtering, empirical retrieval and a durable budget."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from .budget import PolicyUnsatisfied, _ledger_call
from .contextual import DEFAULT_NEIGHBORHOODS, ContextualEvidence, Neighborhood, _cluster_mean_var, _multiplier
from .general_evidence import Signal, estimate, knowledge, neighborhood, panels
from .profiles import ModelProfile, _cost, _fits, integer, label, number
from .requirements import represent
from .transports import Invocation, Prepared, ServingReceipt, Unsupported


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


# The packaged single-turn panels (general_evidence) were measured against these references at "high" effort.
# They transfer only to that exact reference; every other catalog relies on measured contextual evidence.
_PANEL_REFERENCE = {"openai": "gpt-5.6-luna"}
_PANEL_REFERENCE_DEFAULT = "gpt-5.6-sol"
_PANEL_EFFORT = "high"


def _same_identity(registered, measured):
    """Same deployment, native effort and generation parameters; the provider label is the host's own."""
    return (registered.deployment, registered.effort_key, registered.effort_value,
            registered.generation_parameters) == (measured.deployment, measured.effort_key,
                                                  measured.effort_value, measured.generation_parameters)


@dataclass(frozen=True)
class Preferences:
    mode: str = "balanced"
    premium_microusd: int = 0
    value_per_second: int | None = None
    failure_value: int = 5000
    max_net_loss: float = 0.06
    max_individual_loss: float = 0.16
    # How measured evidence chooses among configurations (0.3.1rc2). "simultaneous": every configuration's
    # bound holds for all candidates at once, so picking the cheapest of many cannot reward a lucky estimate;
    # "per_candidate": each bound on its own (0.3.0 and 0.3.1rc1).
    selection: str = "simultaneous"
    # "pessimistic": candidates are ranked with their acceptance at its lower bound; "expected": at its point
    # estimate (0.3.0 and 0.3.1rc1). The quality contract is the same either way.
    ranking: str = "pessimistic"

    def __post_init__(self):
        if self.mode not in {"savings", "balanced", "speed"}:
            raise ValueError("unknown preference")
        if self.selection not in {"simultaneous", "per_candidate"}:
            raise ValueError("selection must be 'simultaneous' or 'per_candidate'")
        if self.ranking not in {"pessimistic", "expected"}:
            raise ValueError("ranking must be 'pessimistic' or 'expected'")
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
    # The evidence packs whose calibrated policies produced this choice (set by PackRouter).
    packs: tuple = ()


@dataclass(frozen=True)
class PolicyScore:
    """How one candidate policy did when the engine decided held-out clusters of the evidence."""

    acceptance: float            # realized acceptance of the policy's choices
    reference_acceptance: float  # realized acceptance of the reference on the same tasks
    net_upper: float             # upper bound of the realized net loss against the reference
    gross_upper: float           # upper bound of the realized individual loss
    cost_per_workflow: float     # micro-USD: realized charges plus the decision model when it is used
    seconds_per_workflow: float
    loss: float                  # the engine's own utility loss: cost + failure value + time value
    loss_gap_se: float           # standard error of this policy's paired loss gap to the best qualifying one
    passed: bool                 # within max_net_loss and max_individual_loss
    scored: int                  # held-out tasks
    unmeasured: int              # tasks whose chosen configuration was never measured: counted as failures


@dataclass(frozen=True)
class ContextualCalibration:
    """The policy the engine serves with contextual evidence. ``neighborhood=None`` keeps the reference."""

    neighborhood: Neighborhood | None
    scores: MappingProxyType     # policy name ("reference", "global", "k=20", ...) -> PolicyScore
    decision_cost_microusd: int
    decision_seconds: float
    # policy name -> configuration -> held-out tasks on which the fold's engine chose it (calibration folds)
    fold_choices: MappingProxyType = field(default_factory=lambda: MappingProxyType({}))

    @property
    def needs_features(self):
        return self.neighborhood is not None and self.neighborhood.local

    @property
    def policy(self):
        return "reference" if self.neighborhood is None else self.neighborhood.name


@dataclass(frozen=True)
class PolicyReport:
    """``GeneralistEngine.preflight``: the installed policy, inspected on its own evidence."""

    policy: str                      # "reference", "global", "k=40+prior=20", ...
    served: MappingProxyType         # configuration -> evidence tasks it would serve
    coverage: float                  # share of evidence tasks that leave the reference
    keeps_reference: bool            # the policy never switches: it keeps the reference by construction
    global_rule: str                 # what one rule for every task would serve before the held-out check
    reasons: tuple                   # why, when it keeps the reference
    blocked: MappingProxyType        # configuration -> every reason it is excluded (global policies)
    fold_choices: MappingProxyType   # how the calibration's held-out folds chose under the served policy
    fold_divergence: float           # share of held-out choices that differ from the installed policy's
    alternatives: MappingProxyType   # the same for every other candidate policy
    scores: MappingProxyType         # candidate policy -> PolicyScore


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
        contextual=None,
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
        self._bank, self._panels = knowledge(), panels()
        self._mismatches = set()
        if contextual is not None:
            if not isinstance(contextual, ContextualEvidence):
                raise ValueError("contextual evidence must be a ContextualEvidence")
            if contextual.reference != reference:
                raise ValueError("contextual evidence was measured against another reference")
            for key in contextual.configs:
                if key not in self.catalog:
                    continue
                measured = contextual.identities.get(key)
                if measured is None:
                    raise ValueError(f"contextual evidence must state the measured identity of {key}")
                if not _same_identity(self.catalog[key].profile.execution, measured):
                    raise ValueError(f"contextual evidence for {key} was measured on another model, effort or "
                                     "parameters than the registered deployment")
                if any(key in c.outcomes and c.outcomes[key].cost_microusd is None for c in contextual.cases):
                    raise ValueError(f"contextual evidence for {key} has no costs: reprice it with your tariffs")
        self.contextual = contextual
        self.calibration = None
        self._served_context = None

    @property
    def _z(self):
        """The normal multiplier of the evidence bounds under the host's selection preference."""
        if self.contextual is None or self.preferences.selection != "simultaneous":
            return None
        return self.contextual.simultaneous_z()

    @property
    def needs_features(self):
        """Whether decisions need task features: only a calibrated local policy uses the decision model."""
        return self.calibration is not None and self.calibration.needs_features

    @classmethod
    def pretrained(cls, deployments, *, reference, max_output_tokens, preferences=None, decision_space=None,
                   decision_cost_microusd=0, decision_seconds=0.0, evidence_options=None, pack=None, vectors=None,
                   keep=(), equivalences=(), **options):
        """An engine calibrated on an evidence pack, with no measurement campaign and no inference.

        ``pack`` is the packaged agentic-coding evidence by default, another packaged pack ID
        (``available_packs``), or a path or dict (``read_pack``). ``keep`` lists profile IDs whose evidence must
        be kept when the pack measured them on only part of its tasks.
        Your deployments are matched to measured configurations by exact identity and repriced with your
        tariffs; calibration runs locally. Without ``decision_space`` only the reference and one rule for every
        task compete, so no decision model is needed. Pass the evidence's feature space when you can encode
        tasks with that decision model, with its price per task, to let per-task policies compete too.
        ``vectors`` (case ID to ``Embedding``) supplies or replaces the pack's features. ``equivalences`` lists
        demonstrated ``parion.portability.Equivalence`` values for deployments that send another native identity."""
        from .pretrained import packaged_evidence

        deployments = tuple(deployments)
        evidence = packaged_evidence(deployments, reference, pack=pack, vectors=vectors, keep=keep,
                                     equivalences=equivalences, **(evidence_options or {}))
        if decision_space is not None and decision_space != evidence.space:
            raise ValueError(f"the evidence vectors are in {evidence.space!r}, not {decision_space!r}")
        engine = cls(deployments, reference=reference, max_output_tokens=max_output_tokens,
                     preferences=preferences, contextual=evidence, **options)
        engine.calibrate(neighborhoods=DEFAULT_NEIGHBORHOODS if decision_space else (Neighborhood(),),
                         decision_cost_microusd=decision_cost_microusd, decision_seconds=decision_seconds)
        return engine

    def calibrate(self, call_for=None, *, neighborhoods=DEFAULT_NEIGHBORHOODS, decision_cost_microusd=0,
                  decision_seconds=0.0):
        """Choose how contextual evidence is used by deciding it with this engine, cluster by cluster.

        For every candidate policy (keep the reference, one global rule, local neighborhoods with or without
        shrinkage), each evidence cluster is held out, the evidence is standardized on the rest, and this
        engine decides every held-out task exactly as it would serve it: same preferences, gates, utility
        and catalog. The decision is then scored with what the chosen configuration really did on that task.
        A local policy also pays ``decision_cost_microusd`` and ``decision_seconds`` per task, the price of
        the decision model that produces task features; the global rule and the reference do not need it.

        Qualifying policies are those whose realized net and individual losses against the reference stay
        within ``max_net_loss`` and ``max_individual_loss`` (the same cluster-robust bounds as the evidence);
        the reference always qualifies. Among them the engine serves the simplest policy whose utility loss
        is within one cluster-level standard error of the lowest (the one-standard-error rule), so a more
        complex policy must earn its place rather than win by noise. Simplicity: reference, global rule,
        then local neighborhoods from the largest and most shrunk to the smallest and purely local.
        ``call_for(case)`` returns the invocation the engine prepares for an evidence case; by default the
        case text or a generic instruction, since evidence costs are measured per workflow.
        """
        evidence = self.contextual
        if evidence is None:
            raise ValueError("calibration requires contextual evidence on the engine")
        integer(decision_cost_microusd, "decision model cost")
        number(decision_seconds, "decision model latency")
        options = tuple(neighborhoods)
        if not options or any(not isinstance(n, Neighborhood) for n in options) or len(set(options)) != len(options):
            raise ValueError("neighborhoods must be distinct Neighborhood values")
        pref, ref = self.preferences, self.reference
        folds = {g: evidence._holdout(g) for g in evidence.clusters}
        if call_for is None:
            def call_for(case):
                return case.text or "Complete the measured agent workflow."
        calls = {c.case_id: call_for(c) for c in evidence.cases}
        unbounded = 2 ** 62

        per_case = {}
        z = self._z

        def score(name, picks, local):
            # A choice without a measured outcome is neither a success nor dropped: it counts as a failure
            # at the reference's cost and time, so every policy is scored on the same tasks.
            rows, unmeasured = [], 0
            for c, k in picks:
                r = c.outcomes[ref]
                if k in c.outcomes:
                    rows.append((c.cluster, c.outcomes[k], r, c.case_id))
                else:
                    unmeasured += 1
                    rows.append((c.cluster, replace(r, accepted=False), r, c.case_id))
            n = len(rows)
            diff, loss = {}, {}
            for g, o, r, _ in rows:
                diff.setdefault(g, []).append(int(r.accepted) - int(o.accepted))
                loss.setdefault(g, []).append(int(r.accepted and not o.accepted))
            mean_d, var_d = _cluster_mean_var(diff, n)
            mean_l, var_l = _cluster_mean_var(loss, n)
            t = _multiplier(evidence.z, len(diff)) if evidence.small_sample else evidence.z
            extra_cost = decision_cost_microusd if local else 0
            extra_seconds = decision_seconds if local else 0.0
            cost = math.fsum(o.cost_microusd for _, o, _, _ in rows) / n + extra_cost
            seconds = math.fsum(o.seconds for _, o, _, _ in rows) / n + extra_seconds
            acceptance = sum(o.accepted for _, o, _, _ in rows) / n
            net, gross = mean_d + t * math.sqrt(var_d), mean_l + t * math.sqrt(var_l)
            per_case[name] = {
                case_id: (g, o.cost_microusd + extra_cost + pref.failure_value * (1 - o.accepted)
                          + pref.time_value * (o.seconds + extra_seconds))
                for g, o, _, case_id in rows}
            return PolicyScore(
                acceptance=acceptance,
                reference_acceptance=sum(r.accepted for _, _, r, _ in rows) / n,
                net_upper=net, gross_upper=gross, cost_per_workflow=cost, seconds_per_workflow=seconds,
                loss=cost + pref.failure_value * (1 - acceptance) + pref.time_value * seconds,
                loss_gap_se=0.0,
                passed=net <= pref.max_net_loss and gross <= pref.max_individual_loss,
                scored=n, unmeasured=unmeasured)

        fold_choices = {"reference": MappingProxyType({ref: len(evidence.cases)})}
        scores = {"reference": score("reference", [(c, ref) for c in evidence.cases], False)}
        scores["reference"] = replace(scores["reference"], passed=True)
        by_name = {"reference": None}
        for option in options:
            picks = []
            shared = {}   # a global option ignores task features: one assessment per held-out cluster
            for c in evidence.cases:
                fold = folds[c.cluster]
                if option.local:
                    context = evidence._estimates(fold, evidence._raw[c.case_id], option, z)
                else:
                    if c.cluster not in shared:
                        shared[c.cluster] = evidence._estimates(fold, None, option, z)
                    context = shared[c.cluster]
                choice, _ = self._plan(calls[c.case_id], Session(f"calibration-{c.case_id}"),
                                       budget=unbounded, _context=context)
                picks.append((c, choice.profile.id))
            scores[option.name] = score(option.name, picks, option.local)
            by_name[option.name] = option
            counts = {}
            for _, k in picks:
                counts[k] = counts.get(k, 0) + 1
            fold_choices[option.name] = MappingProxyType(dict(sorted(counts.items(), key=lambda kv: -kv[1])))
        def simplicity(name):
            option = by_name[name]
            if option is None:
                return (0, 0, 0)
            if not option.local:
                return (1, 0, 0)
            return (2, -option.neighbors, -option.prior)

        qualified = [name for name, s in scores.items() if s.passed]
        lowest = min(qualified, key=lambda name: (scores[name].loss, simplicity(name)))
        for name in qualified:
            # Paired per-task gaps, clustered like every other bound and weighted per task like the loss.
            gaps = {}
            for case_id, (g, value) in per_case[name].items():
                gaps.setdefault(g, []).append(value - per_case[lowest][case_id][1])
            se = 0.0
            if name != lowest:
                _, var = _cluster_mean_var(gaps, sum(len(v) for v in gaps.values()))
                se = math.sqrt(var)
            scores[name] = replace(scores[name], loss_gap_se=se)
        best = min((name for name in qualified
                    if scores[name].loss <= scores[lowest].loss + scores[name].loss_gap_se),
                   key=simplicity)
        self.calibration = ContextualCalibration(
            by_name[best], MappingProxyType(scores), decision_cost_microusd, decision_seconds,
            MappingProxyType(fold_choices))
        self._served_context = None
        return self.calibration

    def _plan(self, call, session, *, budget, allowed=None, cache_tokens=0, features=None, _context=None):
        integer(budget, "request budget")
        integer(cache_tokens, "host-confirmed reusable prefix tokens")
        context = _context
        kept_reference = False
        if context is None and (features is not None or self.calibration is not None):
            if self.contextual is None:
                raise ValueError("task features require contextual evidence on the engine")
            if self.calibration is None:
                raise ValueError("calibrate the contextual evidence before deciding with task features")
            chosen = self.calibration.neighborhood
            if chosen is None:
                kept_reference = True
                chosen = Neighborhood()
            elif chosen.local and features is None:
                raise ValueError("the calibrated contextual policy needs task features")
            if chosen.local:
                context = self.contextual.assess(features, chosen, z=self._z)
            else:
                # The served global rule (or the kept reference) does not depend on the task: assess it once.
                if self._served_context is None:
                    served = self.contextual.assess(None, chosen, z=self._z)
                    if kept_reference:
                        served = {self.reference: served[self.reference]}
                    self._served_context = served
                context = self._served_context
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
            if not _fits(p, call.required, wire.input_tokens, self.limit):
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
            # Transferred single-turn panels apply only against the exact reference they were measured on.
            paired = (
                ref_cfg.provider == p.execution.provider
                and ref.profile.revision == ref_cfg.deployment
                and (ref_cfg.effort_key, ref_cfg.effort_value) == (p.execution.effort_key, _PANEL_EFFORT)
                and ref_cfg.deployment == _PANEL_REFERENCE.get(ref_cfg.provider, _PANEL_REFERENCE_DEFAULT)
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
            if context is not None:
                found = context.get(key)
                if found is None:
                    excluded[key] = (
                        "calibration_kept_reference" if kept_reference else "insufficient_contextual_evidence"
                    )
                    continue
                # Contextual paired evidence replaces every transferred estimate for this task,
                # reference included, so all candidates are compared on one basis: the whole measured
                # workflow (observed charges and elapsed time), the unit the calibration scores.
                outputs = found.output_tokens_per_call
                row = replace(
                    row,
                    quality=found.quality,
                    seconds=found.seconds_per_workflow,
                    cost=found.cost_per_workflow,
                    evidence="contextual_paired",
                    uncertainty=0.0,
                    net_upper=found.net_upper,
                    gross=found.gross_upper,
                    output_tokens=None if outputs is None else max(0, min(self.limit, round(outputs))),
                    consumption_source="contextual_workflow_means",
                )
            pair = deployment.paired
            if context is None and pair and pair.reference == ref.profile and "local" in row.evidence:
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
        # Ranking quality: the point estimate, or with pessimistic ranking the lower bound the paired evidence
        # gives (reference acceptance minus the net-loss bound). Choice.estimates keep the point estimates.
        rank_quality = {}
        for key, row in rows.items():
            q = row.quality
            if (pref.ranking == "pessimistic" and key != self.reference and row.evidence == "contextual_paired"
                    and row.net_upper is not None):
                q = min(row.quality, max(0.0, base.quality - row.net_upper))
            rank_quality[key] = q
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
            points[key] = (1 - rank_quality[key], row.cost, row.seconds)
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

        def loss(row, quality=None):
            quality = row.quality if quality is None else quality
            return (
                row.cost + pref.failure_value * (1 - quality) + pref.time_value * (row.seconds or 0)
            )

        winner = min(frontier, key=lambda k: (loss(rows[k], rank_quality[k]), k != self.reference, k))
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

    def preflight(self, call=None):
        """What the installed policy will do, before any traffic or reserved validation (``PolicyReport``).

        It decides ``call`` (a generic one by default) with the calibrated policy, and reports the configuration
        served, why every other configuration is excluded, the coverage the policy reaches on its own evidence,
        how the held-out folds of the calibration chose, and whether the policy keeps the reference by
        construction."""
        if self.calibration is None:
            raise ValueError("calibrate before a preflight")
        cal, ev = self.calibration, self.contextual
        call = Invocation("Complete the task.") if call is None else call
        served = {}
        if cal.needs_features:
            for c in ev.cases:
                k = self.decide(call, Session("preflight"), budget=2 ** 62, features=ev.vector(c.case_id)).profile.id
                served[k] = served.get(k, 0) + 1
            choice = None
        else:
            choice = self.decide(call, Session("preflight"), budget=2 ** 62)
            served[choice.profile.id] = len(ev.cases)
        total = sum(served.values())
        coverage = 1 - served.get(self.reference, 0) / total
        name = cal.policy
        folds = dict(cal.fold_choices.get(name, {}))
        main = max(served, key=served.get)
        fold_total = sum(folds.values()) or 1
        divergence = 1 - folds.get(main, 0) / fold_total if folds else 0.0
        alternatives = {n: dict(v) for n, v in cal.fold_choices.items() if n != name}
        # The global rule as the evidence alone would pick it, before the held-out policy check.
        rule, _ = self._plan(call, Session("preflight"), budget=2 ** 62, _context=ev.assess(None, z=self._z))
        blocked = {k: tuple(v) for k, v in rule.reasons.items() if k != rule.profile.id}
        failing = {n: (round(s.net_upper, 4), round(s.gross_upper, 4)) for n, s in cal.scores.items()
                   if not s.passed}
        why = ()
        if coverage == 0:
            why = tuple(f"{n} failed held-out validation: net loss bound {net:.3f} > {self.preferences.max_net_loss}"
                        f" or individual loss bound {gross:.3f} > {self.preferences.max_individual_loss}"
                        for n, (net, gross) in failing.items())
            if rule.profile.id == self.reference:
                why += ("no configuration passes the evidence bounds against the reference (see blocked)",)
            elif name != "reference":
                why += ("the calibrated policy's own choice is the reference",)
        return PolicyReport(policy=name, served=MappingProxyType(served), coverage=coverage, global_rule=rule.profile.id,
                            keeps_reference=coverage == 0, reasons=why, blocked=MappingProxyType(blocked),
                            fold_choices=MappingProxyType(folds), fold_divergence=divergence,
                            alternatives=MappingProxyType(alternatives),
                            scores=MappingProxyType({n: s for n, s in cal.scores.items()}))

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
