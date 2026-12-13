"""Offline selection from paired, host-graded calibration observations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import fmean

from .flows import Embedding, _cluster_losses, _nearest_cases, _quality_upper
from .profiles import integer, label, number


@dataclass(frozen=True)
class Workload:
    case_id: str
    workflow: str
    embedding: Embedding | None = None
    cluster_id: str | None = field(default=None, kw_only=True)
    replay_safe: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        label(self.case_id, "case ID")
        label(self.workflow, "workflow")
        if self.cluster_id is not None:
            label(self.cluster_id, "cluster ID")
        if type(self.replay_safe) is not bool:
            raise ValueError("replay_safe must be boolean")
        if self.embedding is not None and not isinstance(self.embedding, Embedding):
            raise ValueError("expected an Embedding")


@dataclass(frozen=True)
class Outcome:
    accepted: bool
    cost_microusd: int | None
    elapsed_ms: float
    reasoning_tokens: int | None = None

    def __post_init__(self):
        if type(self.accepted) is not bool:
            raise ValueError("acceptance must be boolean")
        number(self.elapsed_ms, "elapsed milliseconds")
        for name in ("cost_microusd", "reasoning_tokens"):
            if getattr(self, name) is not None:
                integer(getattr(self, name), name)


@dataclass(frozen=True)
class OptimizationPolicy:
    """Quality loss is an absolute acceptance-rate difference against the reference.

    An envelope minimizes mean cost under an observed validated-time p95 cap.
    A latency objective scores unsuccessful attempts at their configured penalty or
    actual elapsed time, whichever is larger. Unpenalized failures have unknown
    time to validation. Set confidence=0 explicitly for exploratory point estimates.
    """

    objective: str = "cost"
    max_quality_loss: float = 0.05
    min_cases: int = 5
    confidence: float = 0.95
    max_latency_ms: float | None = None
    neighbors: int = 0
    min_similarity: float = 0.8
    fixed_only: bool = False
    failure_penalty_ms: float | None = None
    min_relative_gain: float = 0.02
    knn_overhead_microusd: int = 0
    knn_overhead_ms: float = 0.0
    adoption_mode: str = "conservative"
    allow_experimental: bool = False
    require_workflow_quality: bool = False
    max_validation_looks: int = 1
    expected_submissions: int | None = None
    setup_microusd: int = 0
    extra_per_submission_microusd: int = 0

    def __post_init__(self):
        if self.adoption_mode not in ("conservative", "exploratory", "report_only", "best_effort"):
            raise ValueError("unknown adoption mode")
        if type(self.allow_experimental) is not bool or type(self.require_workflow_quality) is not bool:
            raise ValueError("strategy and workflow flags must be boolean")
        integer(self.max_validation_looks, "planned validation looks")
        if not self.max_validation_looks:
            raise ValueError("planned validation looks must be positive")
        if self.expected_submissions is not None:
            integer(self.expected_submissions, "expected submissions")
            if self.expected_submissions == 0:
                raise ValueError("expected submissions must be positive")
        integer(self.setup_microusd, "incremental setup cost")
        integer(self.extra_per_submission_microusd, "incremental cost per submission")
        if self.objective not in ("cost", "cost_per_accept", "latency", "reasoning_tokens", "envelope"):
            raise ValueError("unknown optimization objective")
        if self.objective == "envelope" and self.max_latency_ms is None:
            raise ValueError("envelope requires max_latency_ms")
        number(self.min_relative_gain, "minimum relative routing gain", 1)
        integer(self.knn_overhead_microusd, "per-query retrieval cost")
        number(self.knn_overhead_ms, "per-query retrieval latency")
        number(self.max_quality_loss, "maximum acceptance loss", 1)
        number(self.confidence, "confidence", 1)
        if self.confidence == 1:
            raise ValueError("confidence must be less than one")
        integer(self.min_cases, "minimum cases")
        if not self.min_cases:
            raise ValueError("minimum cases must be positive")
        integer(self.neighbors, "neighbors")
        number(self.min_similarity, "minimum cosine similarity", 1)
        if type(self.fixed_only) is not bool:
            raise ValueError("fixed_only must be boolean")
        if self.max_latency_ms is not None:
            number(self.max_latency_ms, "latency ceiling")
        if self.failure_penalty_ms is not None:
            number(self.failure_penalty_ms, "failure penalty")
            if not self.failure_penalty_ms:
                raise ValueError("failure penalty must be positive")


def _complete_mean(values):
    return fmean(values) if values and None not in values else None


def _validated_ms(row, policy):
    if row.accepted:
        return row.elapsed_ms
    if policy.failure_penalty_ms is not None:
        return max(row.elapsed_ms, policy.failure_penalty_ms)
    return None


def _assessment(ids, rows, reference, policy, comparisons, *, workloads, is_reference=False,
                overhead_ms=0.0, overhead_cost=0, switched_cases=None):
    paired = [c for c in ids if c in reference and c in rows]
    n = len(paired)
    accepted = [rows[c] for c in paired]
    diffs = [(workloads[c].cluster_id, int(reference[c].accepted) - int(rows[c].accepted))
             for c in paired]
    differences = [d for _, d in diffs]
    clusters = _cluster_losses(diffs)
    count = len(clusters) if clusters is not None else None
    losses, gains = differences.count(1), differences.count(-1)
    upper = None
    if n and is_reference:
        upper = 0.0
    elif n and not policy.confidence:
        upper = (losses - gains) / n
    elif count:
        upper = _quality_upper(clusters.count(1), clusters.count(-1), count,
                               policy.confidence, comparisons)
    validated = [_validated_ms(row, policy) for row in accepted]
    latency = sorted(r.elapsed_ms for r in accepted)
    passes = sum(row.accepted for row in accepted)
    mean_cost = _complete_mean([row.cost_microusd for row in accepted])
    if mean_cost is not None:
        switched_share = (sum(c in switched_cases for c in paired) / n
                          if switched_cases is not None else int(not is_reference))
        mean_cost += overhead_cost + switched_share * policy.extra_per_submission_microusd
    cost_per_accept = mean_cost * n / passes if passes and mean_cost is not None else None
    amortized = cost_per_accept
    if not is_reference and policy.setup_microusd:
        amortized = (None if not policy.expected_submissions or cost_per_accept is None else
                     cost_per_accept + policy.setup_microusd * n / (policy.expected_submissions * passes))
    metrics = {
        "samples": n, "expected_cases": len(ids), "independent_clusters": count,
        "acceptance_rate": passes / n if n else None,
        "reference_acceptance_rate": sum(reference[c].accepted for c in paired) / n if n else None,
        "quality_loss": (losses - gains) / n if n else None, "upper_quality_loss": upper,
        "losses": losses, "gains": gains,
        "clusters_with_any_loss": clusters.count(1) if clusters is not None else None,
        "clusters_with_all_gains": clusters.count(-1) if clusters is not None else None,
        "mean_latency_ms": _complete_mean(latency), "mean_validated_ms": _complete_mean(validated),
        "p95_latency_ms": (sorted(validated)[math.ceil(0.95*n)-1]
                           if n and None not in validated else None),
        "p95_samples": n, "raw_p95_latency_ms": latency[math.ceil(0.95*n)-1] if n else None,
        "mean_cost_microusd": mean_cost, "cost_per_accept_microusd": cost_per_accept,
        "amortized_cost_per_accept_microusd": amortized,
        "mean_reasoning_tokens": _complete_mean([r.reasoning_tokens for r in accepted]),
    }
    for key in ("mean_latency_ms", "mean_validated_ms", "p95_latency_ms", "raw_p95_latency_ms"):
        if metrics[key] is not None:
            metrics[key] += overhead_ms
    objective_key = {
        "cost": "mean_cost_microusd", "cost_per_accept": "cost_per_accept_microusd",
        "latency": "mean_validated_ms", "reasoning_tokens": "mean_reasoning_tokens",
        "envelope": "mean_cost_microusd",
    }[policy.objective]
    value = metrics[objective_key]
    if n < policy.min_cases:
        reason = "insufficient_pairs"
    elif n != len(ids):
        reason = "incomplete_pairs"
    elif policy.confidence and not is_reference and (count is None or count < policy.min_cases):
        reason = "insufficient_clusters"
    elif upper > policy.max_quality_loss:
        reason = "quality_loss"
    elif value is None:
        reason = "unknown_objective"
    elif amortized is None and not is_reference:
        reason = "unknown_economics"
    elif policy.max_latency_ms is not None and (metrics["p95_latency_ms"] is None or
                                               metrics["p95_latency_ms"] > policy.max_latency_ms):
        reason = "latency_ceiling"
    else:
        reason = "qualified"
    return dict(metrics, objective_value=value, eligible=reason == "qualified", reason=reason)


def _assess_configs(ids, keys, reference, outcomes, policy, comparisons, workloads, *, knn=False):
    rows = {k: {c: outcomes[c][k] for c in ids if k in outcomes.get(c, {})} for k in keys}
    metrics = {k: _assessment(ids, rows[k], rows[reference], policy, comparisons,
                           workloads=workloads, is_reference=k == reference,
                           overhead_ms=policy.knn_overhead_ms if knn else 0,
                           overhead_cost=policy.knn_overhead_microusd if knn else 0) for k in keys}
    for key in keys:
        m = metrics[key]
        if key != reference and m["eligible"] and not _improves(m, metrics[reference], policy.min_relative_gain):
            m.update(eligible=False, reason="minimum_gain")
    return metrics


def _winner(metrics, reference, prefer):
    # Unknown reference utility gives no basis for asserting savings.
    if metrics[reference]["objective_value"] is None:
        return reference
    eligible = [k for k, m in metrics.items() if m["eligible"]]
    if not eligible:
        return reference
    return min(eligible, key=lambda k: (metrics[k]["objective_value"], k != prefer,
                                        k != reference, k))


def _plan_metrics(ids, choices, reference, outcomes, policy, comparisons, workloads, *, knn=False):
    rows = {c: outcomes[c][choices[c]] for c in ids if choices[c] in outcomes.get(c, {})}
    ref = {c: outcomes[c][reference] for c in ids if reference in outcomes.get(c, {})}
    return _assessment(ids, rows, ref, policy, comparisons,
                       workloads=workloads, is_reference=all(choices[c] == reference for c in ids),
                       switched_cases={c for c in ids if choices[c] != reference},
                       overhead_ms=policy.knn_overhead_ms if knn else 0,
                       overhead_cost=policy.knn_overhead_microusd if knn else 0)


def _improves(new, old, min_relative_gain):
    if not new["eligible"]:
        return False
    for key in ("objective_value", "amortized_cost_per_accept_microusd"):
        baseline, candidate = old[key], new[key]
        if baseline is None or candidate is None:
            return False
        gain = baseline - candidate
        if gain <= 0 or gain < min_relative_gain * baseline:
            return False
    return True


def _observed_harm(metric, policy):
    return (metric["samples"] >= policy.min_cases and
            metric["samples"] == metric["expected_cases"] and
            metric["quality_loss"] > policy.max_quality_loss)


def _local(base, keys, reference, policy, workloads, outcomes, workflow, embedding,
           comparisons, exclude=None):
    excluded_cluster = workloads[exclude].cluster_id if exclude is not None else None
    cases = (w for c, w in workloads.items() if c != exclude and w.workflow == workflow
             and (excluded_cluster is None or w.cluster_id != excluded_cluster))
    nearby = _nearest_cases(embedding, cases, policy.neighbors, policy.min_similarity,
                            positive_only=True)
    ids = [w.case_id for w in nearby]
    if len(ids) < policy.min_cases:
        return reference, "insufficient_neighbors"
    metrics = _assess_configs(ids, keys, reference, outcomes, policy, comparisons, workloads, knn=True)
    if not any(m["eligible"] for m in metrics.values()):
        return reference, "insufficient_local_evidence"
    return _winner(metrics, reference, base), "paired_neighbors"


def fit(reference: str, candidate_ids: tuple[str, ...], policy: OptimizationPolicy,
        workloads: dict[str, Workload], outcomes: dict[str, dict[str, Outcome]], *,
        comparison_multiplier=1) -> dict:
    """Fit fixed, workflow and optional leave-one-out neighborhood choices on registration data."""
    label(reference, "reference configuration")
    if isinstance(candidate_ids, str):
        raise ValueError("expected a collection of candidate IDs")
    keys = tuple(dict.fromkeys((reference, *candidate_ids)))
    for k in keys:
        label(k, "configuration ID")
    if outcomes.keys() - workloads.keys():
        raise ValueError("outcome has unknown workload")
    groups = {}
    spaces = {}
    for c, w in sorted(workloads.items()):
        if not isinstance(w, Workload) or w.case_id != c:
            raise ValueError("workload ID mismatch")
        if any(not isinstance(r, Outcome) for r in outcomes.get(c, {}).values()):
            raise ValueError("expected graded Outcome objects")
        groups.setdefault(w.workflow, []).append(c)
        v = w.embedding
        if v and spaces.setdefault(v.space, len(v.values)) != len(v.values):
            raise ValueError("inconsistent embedding dimensions")
    ids = tuple(sorted(workloads))
    # Include all fitted scopes and proposed composite policies in the quality
    # error budget. Reusing registration to select a strategy still needs an
    # independent replay before making a deployment performance claim.
    experimental = policy.allow_experimental and not policy.fixed_only
    scopes = 1 + (len(groups) if experimental or policy.require_workflow_quality else 0)
    comparisons = comparison_multiplier * max(1, scopes * (len(keys) - 1) + int(experimental))
    metrics = _assess_configs(ids, keys, reference, outcomes, policy, comparisons, workloads)
    by_flow = {flow: _assess_configs(subset, keys, reference, outcomes, policy, comparisons, workloads)
               for flow, subset in groups.items()}
    # Refuse an aggregate downgrade that spends an entire workflow's quality
    # allowance elsewhere. Sparse groups cannot independently establish harm.
    for k, metric in metrics.items():
        unsafe = [flow for flow, by_config in by_flow.items()
                  if _observed_harm(by_config[k], policy)]
        metric["unsafe_workflows"] = unsafe
        if metric["eligible"] and unsafe:
            metric.update(eligible=False, reason="workflow_quality_loss")
    default = _winner(metrics, reference, reference)
    result = {
        "strategy": "reference" if default == reference else "fixed", "default": default,
        "workflows": {}, "alternatives": metrics, "workflow_alternatives": by_flow,
        "min_relative_gain": policy.min_relative_gain,
        "quality_scope": "per_workflow" if policy.require_workflow_quality else "aggregate_workload_mix",
        "quality_estimand": ("observed submission acceptance loss" if not policy.confidence else
                             "upper bound on expected paired loss for an equally weighted independent family"),
        "quality_comparisons": comparisons, "strategy_metrics": {"fixed": metrics[default]},
        "rationale": ("retain reference under the paired evidence and objective"
                      if default == reference else "one fixed configuration qualifies and improves the objective"),
    }
    if not experimental or not ids:
        return result
    best = metrics[default]
    choices = {}
    overrides = {}
    for flow, subset in groups.items():
        by_config = by_flow[flow]
        choice = default
        if len(subset) >= policy.min_cases:
            choice = _winner(by_config, reference, default)
        if choice != default:
            overrides[flow] = choice
        choices.update(dict.fromkeys(subset, choice))
    per_flow = _plan_metrics(ids, choices, reference, outcomes, policy, comparisons, workloads)
    per_flow["evaluation"] = "exploratory in-sample selection across workflows"
    result["strategy_metrics"]["workflow"] = per_flow
    if overrides and _improves(per_flow, best, policy.min_relative_gain):
        result.update(strategy="workflow", workflows=overrides,
                      rationale="qualified workflow choices improve on the fixed configuration")
        best = per_flow
    if policy.neighbors >= policy.min_cases:
        choices = {}
        for c, w in workloads.items():
            base = result["workflows"].get(w.workflow, default)
            choices[c], _ = _local(base, keys, reference, policy, workloads, outcomes,
                                   w.workflow, w.embedding, comparisons, exclude=c)
        knn = _plan_metrics(ids, choices, reference, outcomes, policy, comparisons, workloads, knn=True)
        # A query-local policy must also preserve quality in each supported workflow.
        unsafe = [flow for flow, subset in groups.items() if _observed_harm(
            _plan_metrics(subset, choices, reference, outcomes, policy, comparisons, workloads, knn=True), policy
        )]
        knn.update(unsafe_workflows=unsafe, overhead_microusd=policy.knn_overhead_microusd,
                   overhead_ms=policy.knn_overhead_ms)
        if unsafe and knn["eligible"]:
            knn.update(eligible=False, reason="workflow_quality_loss")
        knn["evaluation"] = "exploratory conditional policy; leave-one-out retrieval on registration data"
        result["strategy_metrics"]["knn"] = knn
        if _improves(knn, best, policy.min_relative_gain):
            result.update(strategy="knn", rationale="leave-one-out neighbor choices improve on the simpler policy")
    return result


def local_choice(fit_result, reference, policy, workloads, outcomes, workflow, embedding):
    """Select locally using an already fitted report and matching registration evidence."""
    base = fit_result["workflows"].get(workflow, fit_result["default"])
    if fit_result["strategy"] != "knn":
        return base, "workflow" if workflow in fit_result["workflows"] else "default"
    return _local(base, tuple(fit_result["alternatives"]), reference, policy,
                  workloads, outcomes, workflow, embedding, fit_result["quality_comparisons"])
