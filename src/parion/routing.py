"""Local model selection with an optional bounded classifier for ambiguous prompts."""
from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from time import monotonic

from .flows import Embedding, FlowPolicy
from .profiles import (Catalog, InferenceConfig, Measurement, ModelProfile, Task, integer, label, labels,
                       instruction_tasks, number, scores)


class NoCompatibleModel(ValueError):
    """No advertised model satisfies capabilities and token limits."""


class PolicyUnsatisfied(NoCompatibleModel):
    """No eligible model satisfies the measured policy."""


@dataclass(frozen=True)
class Request:
    prompt: str
    task: Task | None = None
    required: frozenset[str] = frozenset()
    input_tokens: int | None = None
    max_output_tokens: int | None = None
    expected_output_tokens: int | None = None
    reference: str = field(default="", kw_only=True, repr=False)
    routing_context: str = field(default="", kw_only=True, repr=False)
    output_contract: str | None = field(default=None, kw_only=True)
    cache_read_tokens: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.output_contract is not None:
            label(self.output_contract, "output contract")
        if not isinstance(self.prompt, str):
            raise ValueError("prompt must be text")
        if not isinstance(self.routing_context, str):
            raise ValueError("routing_context must be text")
        if not isinstance(self.reference, str):
            raise ValueError("reference must be text")
        if self.task is not None:
            object.__setattr__(self, "task", Task(self.task))
        object.__setattr__(self, "required", labels(self.required))
        for value in (self.input_tokens, self.max_output_tokens, self.expected_output_tokens):
            if value is not None:
                integer(value, "tokens")
        if self.cache_read_tokens is not None:
            integer(self.cache_read_tokens, "cache_read_tokens")
            if self.input_tokens is None or self.cache_read_tokens > self.input_tokens:
                raise ValueError("cache_read_tokens must fit the supplied input_tokens")
        if self.expected_output_tokens is not None and (
            self.max_output_tokens is None or self.expected_output_tokens > self.max_output_tokens
        ):
            raise ValueError("expected output must fit the requested output limit")


@dataclass(frozen=True)
class Policy:
    min_quality: Mapping[Task, float] = field(default_factory=dict)
    suite: str | None = None
    max_cost: int | None = None  # micro-USD, entire request
    max_total_ms: float | None = None
    max_first_token_ms: float | None = None
    streaming: bool = False
    require_token_bounds: bool = field(default=False, kw_only=True)
    objective: str | None = field(default=None, kw_only=True)
    penalty_deadline_ms: float | None = field(default=None, kw_only=True)
    affinity_quality_tolerance: float = field(default=0.05, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "min_quality", scores(self.min_quality))
        if type(self.require_token_bounds) is not bool:
            raise ValueError("require_token_bounds must be boolean")
        if self.objective not in (None, "minimize_time_to_acceptance", "minimize_cost", "minimize_reasoning_tokens"):
            raise ValueError("unknown execution objective")
        number(self.affinity_quality_tolerance, "affinity quality tolerance", 1)
        time_objective = self.objective == "minimize_time_to_acceptance"
        if time_objective != (self.penalty_deadline_ms is not None):
            raise ValueError("validated-time optimization requires a matching penalty deadline")
        if time_objective:
            number(self.penalty_deadline_ms, "penalty deadline")
            if self.penalty_deadline_ms == 0:
                raise ValueError("positive penalty deadline required")
        if self.min_quality or self.suite is not None or self.objective in ("minimize_time_to_acceptance", "minimize_reasoning_tokens"):
            label(self.suite, "suite for quality comparison")
        if self.max_cost is not None:
            integer(self.max_cost, "max_cost")
        for ms in (self.max_total_ms, self.max_first_token_ms):
            if ms is not None:
                number(ms, "latency target")


@dataclass(frozen=True)
class Judgment:
    task: Task | None
    model_id: str | None = None
    cost_microusd: int | None = None
    axes: Mapping[str, str] | None = field(default=None, kw_only=True)
    prefer_model: bool = field(default=False, kw_only=True)
    abstention_reason: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.axes is not None:
            for axis, value in self.axes.items():
                label(axis, "axis")
                label(value, "choice")
            object.__setattr__(self, "axes", dict(self.axes))
        if self.prefer_model and self.model_id is None:
            raise ValueError("a model preference requires a model ID")
        if self.cost_microusd is not None:
            integer(self.cost_microusd, "classifier usage")


@dataclass(frozen=True)
class Classifier:
    predict: Callable[[str, tuple[ModelProfile, ...]], Awaitable[Judgment | None] | Judgment | None]
    timeout_s: float = 1.0
    max_cost: int | None = None
    estimated_ms: float | None = None
    prefer_classifier: bool = field(default=False, kw_only=True)
    max_context_chars: int = field(default=2048, kw_only=True)

    def __post_init__(self):
        integer(self.max_context_chars, "max_context_chars")
        number(self.timeout_s, "timeout")
        if self.timeout_s == 0:
            raise ValueError("timeout must be positive")
        if self.max_cost is not None:
            integer(self.max_cost, "classifier cost bound")
        if self.estimated_ms is not None:
            number(self.estimated_ms, "classifier latency")


@dataclass(frozen=True)
class Decision:
    model_id: str
    task: Task
    source: str
    basis: str
    expected_cost: int | None = None
    p95_ms: float | None = None
    quality: float | None = None
    classifier_spent: int | None = None
    classifier_reserved: int | None = None
    revision: str | None = None
    axes: Mapping[str, str] | None = field(default=None, kw_only=True)
    fallback_reason: str | None = field(default=None, kw_only=True)
    classifier_ms: float | None = field(default=None, kw_only=True)
    execution: InferenceConfig | None = field(default=None, kw_only=True)
    estimated_validated_ms: float | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class RoutingSession:
    """Caller-owned affinity to a concrete deployment and immutable revision."""
    model_id: str
    revision: str
    flow: str | None = field(default=None, kw_only=True)
    task: Task | None = field(default=None, kw_only=True)

    def __post_init__(self):
        label(self.model_id, "session model ID")
        label(self.revision, "session model revision")
        if self.flow is not None:
            label(self.flow, "session flow")
        if self.task is not None:
            object.__setattr__(self, "task", Task(self.task))


# Compatibility spelling retained for applications migrating existing sessions.
BrainstormSession = RoutingSession


@dataclass(frozen=True)
class TurnDecision:
    decision: Decision
    session: RoutingSession | None


def _eligible(m, r):
    return (r.required <= m.capabilities
            and (r.output_contract is None or r.output_contract in m.capabilities)
            and (r.input_tokens or 0) <= (m.max_input_tokens or 0)
            and (r.max_output_tokens or 0) <= (m.max_output_tokens or 0)
            and (m.context_window is None or
                 (r.input_tokens or 0) + (r.max_output_tokens or 0) <= m.context_window))


def _cost(m, inputs, outputs, *, upper_bound=False):
    price = m.max_input_price if upper_bound and m.max_input_price is not None else m.input_price
    if None in (price, m.output_price, inputs, outputs):
        return None
    return (price * inputs + m.output_price * outputs + 999_999) // 1_000_000


def _estimated_charge(profile, request, *, warm=False):
    """Unrounded token charge numerator, with cache reuse only on the pinned revision."""
    outputs = request.expected_output_tokens
    if outputs is None:
        outputs = request.max_output_tokens
    inputs = request.input_tokens
    if None in (inputs, outputs, profile.input_price, profile.output_price):
        return None
    total = inputs * profile.input_price + outputs * profile.output_price
    if warm:
        if request.cache_read_tokens is None or profile.cache_read_price is None:
            return None
        total -= request.cache_read_tokens * (profile.input_price - profile.cache_read_price)
    return total


def _affinity(m, task):
    if task in m.strengths:
        return (2, m.strengths[task])
    return (1 if task in m.inferred else 0, 0)


def _metric_rank(m, task, r, p, judge_cost, judge_ms, comparable, *, explain=False):
    if p.require_token_bounds and None in (r.input_tokens, r.max_output_tokens, m.max_input_tokens, m.max_output_tokens):
        return "unknown_token_bound" if explain else None
    metric = m.measurements.get(task) if comparable else None
    if metric and p.suite and metric.suite != p.suite:
        metric = None
    floor = p.min_quality.get(task)
    if floor is not None and (metric is None or metric.quality < floor):
        return ("missing_quality_evidence" if metric is None else "quality_floor") if explain else None
    worst = _cost(m, r.input_tokens, r.max_output_tokens, upper_bound=True)
    if p.max_cost is not None and (worst is None or worst + judge_cost > p.max_cost):
        return ("unknown_cost_bound" if worst is None else "cost_ceiling") if explain else None
    total = metric.total_ms if metric else None
    first = metric.first_token_ms if metric else None
    for target, elapsed in ((p.max_total_ms, total), (p.max_first_token_ms, first)):
        if target is not None and (elapsed is None or elapsed + judge_ms > target):
            if explain:
                return "missing_latency_evidence" if elapsed is None else "latency_ceiling"
            return None
    tokens = r.max_output_tokens if r.expected_output_tokens is None else r.expected_output_tokens
    expected = _cost(m, r.input_tokens, tokens)
    delay = first if p.streaming else total
    cost_key = math.inf if expected is None else expected
    speed_key = math.inf if delay is None else delay
    target_set = p.max_total_ms is not None or p.max_first_token_ms is not None
    rank = (cost_key, speed_key) if target_set else (speed_key, cost_key)
    if p.objective == "minimize_time_to_acceptance":
        if metric is None or metric.penalty_deadline_ms != p.penalty_deadline_ms:
            return "missing_validated_time" if explain else None
        rank = (metric.penalized_mean_ms + judge_ms, cost_key)
    elif p.objective == "minimize_reasoning_tokens":
        if metric is None or metric.mean_reasoning_tokens is None:
            return "missing_compute_evidence" if explain else None
        rank = (metric.mean_reasoning_tokens, cost_key)
    elif p.objective == "minimize_cost":
        if expected is None:
            return "unknown_expected_cost" if explain else None
        rank = (cost_key, speed_key)
    return rank, expected, delay, metric


class Router:
    def __init__(self, catalog: Catalog, *, classifier: Classifier | None = None):
        self.catalog = catalog
        self.classifier = classifier
        self._pinned_flow = None

    def for_flow(self, flow: FlowPolicy, *, embedding: Embedding | None = None) -> Router:
        """Bind a new session to eligible revisions under a host-selected flow/rubric."""
        retained = self.catalog.retained
        entries = (*self.catalog.models, *retained)
        assessments = flow.assessments(((m.id, m.revision) for m in entries), embedding)
        admitted = [m for m in self.catalog.models if assessments[m.id, m.revision].eligible]
        historical = [m for m in retained if assessments[m.id, m.revision].eligible]
        if not admitted and not historical:
            raise PolicyUnsatisfied(f"no revision meets the quality requirements of {flow.name!r}")
        judge = self.classifier
        if judge is not None and judge.prefer_classifier:
            judge = replace(judge, prefer_classifier=False)
        scoped = Router(Catalog(admitted, retained=historical), classifier=judge)
        scoped._pinned_flow = flow.name if flow.pin_session else None
        return scoped

    @staticmethod
    def _choose(models, task, req, policy, source, suggestion=None, charge=0, elapsed=0, *, pinned=None):
        if policy is not None:
            comparable = bool(policy.suite) or len({
                m.measurements[task].suite for m in models if task in m.measurements
            }) <= 1
            candidates = []
            for m in ((pinned,) if pinned is not None else models):
                result = _metric_rank(m, task, req, policy, charge, elapsed, comparable)
                if result is not None:
                    candidates.append((m, *result))
            if not candidates:
                raise PolicyUnsatisfied(f"no route satisfies policy for {task}")
            def order(row):
                m, rank, *_ = row
                affinity, score = _affinity(m, task)
                return rank, -affinity, -score, m.id != suggestion
            m, _, cost, delay, metric = min(candidates, key=order)
            return Decision(m.id, task, source, "policy",
                            None if cost is None else cost + charge,
                            None if delay is None else delay + elapsed,
                            metric.quality if metric else None, revision=m.revision, execution=m.execution,
                            estimated_validated_ms=(metric.penalized_mean_ms + elapsed
                                if policy.objective == "minimize_time_to_acceptance" else None))
        if pinned is not None:
            return Decision(pinned.id, task, source, "session_affinity", revision=pinned.revision, execution=pinned.execution)
        measured = [m for m in models if task in m.measurements]
        if measured and len({m.measurements[task].suite for m in measured}) == 1:
            m = max(measured, key=lambda entry: entry.measurements[task].quality)
            return Decision(m.id, task, source, "measured", quality=m.measurements[task].quality,
                            revision=m.revision, execution=m.execution)
        if suggestion is not None:
            chosen = next(m for m in models if m.id == suggestion)
            return Decision(chosen.id, task, source, "classifier", revision=chosen.revision, execution=chosen.execution)
        configured = [m for m in models if task in m.strengths]
        if configured:
            m = max(configured, key=lambda entry: entry.strengths[task])
            return Decision(m.id, task, source, "configured", revision=m.revision, execution=m.execution)
        for m in models:
            if task in m.inferred:
                return Decision(m.id, task, source, "description", revision=m.revision, execution=m.execution)
        return Decision(models[0].id, task, source, "catalog_order", revision=models[0].revision, execution=models[0].execution)

    async def select_turn(self, request: Request, policy: Policy | None = None, *,
                          session: RoutingSession | None = None, subtask: bool = False,
                          adaptive: bool = False, cache_warm: bool = False) -> TurnDecision:
        """Keep brainstorm affinity by default. Adaptive turns re-evaluate the current task.

        Pass cache_warm=True when the host has evidence of a reusable prefix on the
        previous revision. An eligible active revision within 0.05 of the fresh
        winner on the same measured task and suite can then serve this turn.
        With cache_read_tokens and known prices, retain it only when its estimated
        read-discounted cost is at most the fresh ordinary cost, using expected
        output tokens (or the requested maximum). Without a complete estimate the
        quality rule applies. Zero reusable tokens disables warm affinity. Cost
        ceilings and reservations always use ordinary or maximum rates.
        Adaptive state tracks every parent turn. A subtask preserves the parent.

        Keep the returned session alongside the conversation after successful inference.
        Supply token bounds for the whole payload the host intends to dispatch.
        """
        if self._pinned_flow is not None and not subtask:
            if session is None or session.flow != self._pinned_flow:
                decision = await self.select(request, policy)
                return TurnDecision(decision, RoutingSession(
                    decision.model_id, decision.revision, flow=self._pinned_flow, task=decision.task))
            adaptive = False
        if adaptive and not subtask:
            decision = await self._select(request, policy, warm_session=session if cache_warm else None)
            return TurnDecision(decision, RoutingSession(decision.model_id, decision.revision))

        if subtask or session is None:
            decision = await self.select(request, policy)
            if not subtask and decision.task == Task.BRAINSTORM:
                session = RoutingSession(decision.model_id, decision.revision)
            return TurnDecision(decision, session)

        pinned = self.catalog.resolve_revision(session.model_id, session.revision)
        if pinned is None:
            raise NoCompatibleModel("session model revision is unavailable")
        if not _eligible(pinned, request):
            raise NoCompatibleModel("session model revision cannot handle this turn")
        eligible = (pinned,)
        if policy is not None and policy.suite is None:
            # Keep suite comparability with eligible peers, using the session's own revision.
            eligible += tuple(m for m in self.catalog.models
                              if m.id != pinned.id and _eligible(m, request))
        task = request.task or Task.BRAINSTORM
        if self._pinned_flow is not None and request.task is None:
            matches = instruction_tasks(request.prompt)
            if len(matches) == 1:
                task = next(iter(matches))
            else:
                task = session.task or Task.GENERAL
                # An unresolved change in task cannot bypass stricter per-task bounds.
                if policy is not None:
                    for possible in matches or Task:
                        self._choose(eligible, possible, request, policy, "session", pinned=pinned)
        decision = self._choose(eligible, task, request, policy,
                                "session", pinned=pinned)
        return TurnDecision(decision, session)

    async def select(self, request: Request, policy: Policy | None = None) -> Decision:
        return await self._select(request, policy)

    async def _select(self, request, policy, *, warm_session=None):
        catalog = self.catalog
        models = tuple(m for m in catalog.models if _eligible(m, request))
        if not models:
            raise NoCompatibleModel("no model satisfies capabilities and token limits")
        warm = None
        if warm_session is not None and request.cache_read_tokens != 0:
            warm = next((m for m in models if (m.id, m.revision) ==
                         (warm_session.model_id, warm_session.revision)), None)

        def choose(task, source, suggestion=None, charge=0, elapsed=0):
            best = self._choose(models, task, request, policy, source, suggestion, charge, elapsed)
            if warm is None:
                return best
            warm_charge = _estimated_charge(warm, request, warm=True)
            price_warm = policy and policy.objective == "minimize_cost" and warm_charge is not None
            if price_warm and warm.id == best.model_id:
                return replace(best, expected_cost=(warm_charge + 999_999)//1_000_000 + charge)
            if warm.id == best.model_id or best.quality is None:
                return best
            metric = warm.measurements.get(task)
            winner = catalog.resolve_revision(best.model_id, best.revision)
            if metric is None or metric.suite != winner.measurements[task].suite:
                return best
            # Include the boundary when a decimal quality score rounds one ULP down.
            tolerance = policy.affinity_quality_tolerance if policy else 0.05
            if best.quality > math.nextafter(metric.quality + tolerance, math.inf):
                return best
            fresh_charge = _estimated_charge(winner, request)
            difference = None if None in (warm_charge, fresh_charge) else warm_charge - fresh_charge
            if policy and policy.objective is not None and (
                policy.objective != "minimize_cost" or difference is None or difference >= 0
            ):
                return best
            if difference is not None and difference > 0:
                return best
            try:
                retained = self._choose(models, task, request, policy, source, charge=charge,
                                        elapsed=elapsed, pinned=warm)
            except PolicyUnsatisfied:
                return best
            if price_warm:
                retained = replace(retained, expected_cost=(warm_charge + 999_999)//1_000_000 + charge)
            return replace(retained, basis="cache_affinity", quality=metric.quality)

        if request.task is not None:
            return choose(request.task, "explicit")
        excerpt = request.prompt
        if len(excerpt) > 4096:
            # Legacy flattened messages often end in the user's current instruction.
            tail = excerpt[-2045:]
            excerpt = excerpt[:2048] + "\n…\n" + tail
            matches = instruction_tasks(tail) or instruction_tasks(excerpt)
        else:
            matches = instruction_tasks(excerpt)
        judge = self.classifier
        local_task = next(iter(matches)) if len(matches) == 1 else Task.GENERAL
        if len(matches) == 1 and (judge is None or not judge.prefer_classifier):
            return choose(local_task, "local")

        def fallback(source="local", charge=0, elapsed=0):
            return choose(local_task, source, charge=charge, elapsed=elapsed)

        if judge is None or len(models) == 1 or not excerpt.strip():
            return fallback()
        if policy and ((policy.max_cost is not None and judge.max_cost is None)
                       or ((policy.max_total_ms is not None or policy.max_first_token_ms is not None)
                           and judge.estimated_ms is None)):
            return fallback()
        charge = judge.max_cost or 0
        delay = judge.estimated_ms or 0
        routes = set()
        for task in Task:
            try:
                routes.add(choose(task, "local").model_id)
            except PolicyUnsatisfied:
                routes.add(None)
                continue
            try:
                choose(task, "local", charge=charge, elapsed=delay)
            except PolicyUnsatisfied:
                # Preserve every initially feasible route, including abstention fallback.
                return fallback()
        if len(routes) == 1 and not judge.prefer_classifier:
            return fallback()

        if request.routing_context and judge.max_context_chars:
            context = request.routing_context[-judge.max_context_chars:]
            excerpt = f"Previous conversation:\n{context}\nCurrent user request:\n{excerpt}"

        async def classify():
            func = judge.predict
            if inspect.iscoroutinefunction(func) or inspect.iscoroutinefunction(getattr(func, "__call__", None)):
                return await func(excerpt, models)
            value = await asyncio.to_thread(func, excerpt, models)
            return await value if inspect.isawaitable(value) else value

        start = monotonic()
        spent = None
        axes = None
        preferred = None
        reason = None
        suggestion = None
        task = local_task
        source = "fallback"
        try:
            async with asyncio.timeout(judge.timeout_s):
                judgment = await classify()
        except TimeoutError:
            reason = "timeout"
        except Exception:
            reason = "classifier_error"
        else:
            if isinstance(judgment, Judgment):
                axes = judgment.axes
                spent = judgment.cost_microusd
            if judgment is None or (isinstance(judgment, Judgment) and judgment.task is None):
                reason = judgment.abstention_reason if judgment and judgment.abstention_reason else "abstained"
            elif not isinstance(judgment, Judgment) or judgment.task not in tuple(Task):
                reason = "invalid_result"
            elif judgment.model_id is not None and not any(m.id == judgment.model_id for m in models):
                reason = "ineligible_model"
            else:
                task, source, suggestion = Task(judgment.task), "classifier", judgment.model_id
                if judgment.prefer_model:
                    preferred = next(m for m in models if m.id == suggestion)
        total_charge = spent if spent is not None else judge.max_cost
        elapsed = (monotonic() - start) * 1000
        result = None
        if preferred is not None and (policy is None or policy.objective is None):
            try:
                result = self._choose(models, task, request, policy, source, charge=total_charge or 0,
                                      elapsed=elapsed, pinned=preferred)
            except PolicyUnsatisfied:
                pass
            else:
                result = replace(result, basis="classifier_rule")
        if result is None:
            result = choose(task, source, suggestion, total_charge or 0, elapsed)
        return replace(result, axes=axes, fallback_reason=reason, classifier_ms=elapsed, classifier_spent=spent,
                       classifier_reserved=judge.max_cost if spent is None else 0,
                       expected_cost=result.expected_cost if total_charge is not None else None)
