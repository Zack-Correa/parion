"""Serving observations are descriptive. Reference charges for unexecuted paths are estimates."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import math
from collections.abc import Mapping

from .profiles import integer, label, number


@dataclass(frozen=True)
class ServingObservation:
    """One host-validated request, including the cost and time of every attempt."""
    request_id: str
    workflow: str | None
    config_id: str
    revision: str
    accepted: bool
    cost_microusd: int | None
    elapsed_ms: float
    outstanding_microusd: int | None = None
    failure_category: str | None = None
    recovery_actions: tuple[str, ...] = ()
    identity_changed: bool = False
    usage: tuple[tuple[str, int], ...] = ()

    def __post_init__(self):
        pairs = self.usage.items() if isinstance(self.usage, Mapping) else self.usage
        usage = {}
        for name, amount in pairs:
            label(name, "usage meter")
            integer(amount, "usage count")
            if name in usage:
                raise ValueError("duplicate usage meter")
            usage[name] = amount
        object.__setattr__(self, "usage", tuple(sorted(usage.items())))
        for value in (self.request_id, self.config_id, self.revision):
            label(value, "serving identity")
        if self.workflow is not None:
            label(self.workflow, "workflow")
        if type(self.accepted) is not bool or type(self.identity_changed) is not bool:
            raise ValueError("invalid observation flags")
        for amount in (self.cost_microusd, self.outstanding_microusd):
            if amount is not None:
                integer(amount, "serving charge or outstanding bound")
        number(self.elapsed_ms, "elapsed time")
        if self.failure_category is not None:
            label(self.failure_category, "failure category")
        if isinstance(self.recovery_actions, str):
            raise ValueError("recovery_actions requires a sequence")
        actions = tuple(self.recovery_actions)
        for action in actions:
            label(action, "recovery action")
        object.__setattr__(self, "recovery_actions", actions)


def _mean_cost(rows):
    if not rows or any(x.cost_microusd is None for x in rows):
        return None
    return sum(x.cost_microusd for x in rows) / len(rows)


def _latencies(rows, penalty, overhead_ms=0):
    def quantile(values, q):
        return sorted(values)[math.ceil(q*len(values))-1] if values else None
    elapsed = [x.elapsed_ms + overhead_ms for x in rows]
    accepted = [v for x, v in zip(rows, elapsed) if x.accepted]
    penalized = [v if x.accepted else max(v, penalty) for x, v in zip(rows, elapsed)] if penalty else []
    p95 = quantile(penalized, .95)
    # A nearest-rank value may tie across outcomes. Attribute it only when
    # every submission at that value has the same acceptance status.
    attribution = "unavailable"
    if p95 is not None:
        matches = {x.accepted for x, value in zip(rows, penalized) if value == p95}
        if matches == {True}:
            attribution = "accepted"
        elif matches == {False}:
            attribution = "failure_at_penalty" if p95 == penalty else "failure_above_penalty"
        else:
            attribution = "mixed_tie"
    return dict(submitted_n=len(rows), accepted_n=len(accepted), raw_p95_ms=quantile(elapsed,.95),
                accepted_p95_ms=quantile(accepted,.95), penalty_ms=penalty,
                penalized_median_ms=quantile(penalized,.5), penalized_p95_ms=p95,
                deadline_completion_rate=(sum(v <= penalty for v in accepted)/len(rows)
                                          if rows and penalty else None),
                penalty_saturated=attribution == "failure_at_penalty", p95_attribution=attribution)


def _units(rows, overhead=(0, 0)):
    cost = _mean_cost(rows)
    accepted = sum(x.accepted for x in rows)
    rate = accepted / len(rows) if rows else None
    if cost is not None:
        cost += overhead[0]
    mean_ms = sum(x.elapsed_ms for x in rows) / len(rows) + overhead[1] if rows else None
    return dict(submitted=len(rows), accepted=accepted, acceptance=rate,
                missing_costs=sum(x.cost_microusd is None for x in rows),
                cost_per_submission_microusd=cost,
                cost_per_accept_microusd=cost / rate if cost is not None and rate else None,
                mean_elapsed_ms=mean_ms)


def _difference(selected, reference):
    return None if selected is None or reference is None else selected - reference


def _projection(reference, selected, coverage, total, setup, reserve, volume):
    advantage = projected = break_even = None
    if coverage == 0:
        status = "no_paired_workloads"
    elif coverage < total:
        status = "incomplete_workload_coverage"
    elif not reference["accepted"] or not selected["accepted"]:
        status = "zero_accepted_results"
    elif reference["missing_costs"] or selected["missing_costs"]:
        status = "missing_calibration_charges"
    else:
        # Equal accepted output, expressed in submissions of the selected plan.
        advantage = ((reference["cost_per_accept_microusd"] - selected["cost_per_accept_microusd"])
                     * selected["acceptance"])
        projected = [volume * advantage - setup - reserve, volume * advantage - setup]
        if advantage > 0:
            break_even = [math.ceil(x / advantage) for x in (setup, setup + reserve)]
        status = "positive_unit_savings" if advantage > 0 else "no_positive_unit_savings"
    return dict(projection_status=status, break_even_submissions=break_even,
                gross_savings_per_projected_submission_microusd=advantage,
                projection_submissions=volume, projected_net_savings_microusd=projected)


def economics(reference, cases, outcomes, selections, served, accounts, volume, *,
              contextual_overhead=(0, 0), penalty_ms=None, setup_microusd=0,
              extra_per_submission_microusd=0):
    """Estimate equal-output economics, using the measured mix and incremental setup ledger.

    contextual_overhead is (micro-USD, milliseconds) per selected submission.
    Serving observations already include all host-accounted attempts and routing costs.
    Range endpoints reflect outstanding charges. Statistical variation and historical
    acquisition costs of imported observations are outside these accounting ranges.
    """
    integer(volume, "projection volume")
    overhead_cost, overhead_ms = contextual_overhead
    integer(overhead_cost, "contextual overhead in micro-USD")
    number(overhead_ms, "contextual overhead in milliseconds")
    ref, selected = [], []
    by_flow = defaultdict(list)
    expected = defaultdict(int)
    for case_id, case in cases.items():
        expected[case.workflow] += 1
        row = outcomes.get(case_id, {})
        if reference in row:
            by_flow[case.workflow].append(row[reference])
            if selections[case_id] in row:
                ref.append(row[reference])
                outcome = row[selections[case_id]]
                if selections[case_id] != reference and outcome.cost_microusd is not None:
                    outcome = replace(outcome, cost_microusd=outcome.cost_microusd+extra_per_submission_microusd)
                selected.append(outcome)
    a, b = _units(ref), _units(selected, contextual_overhead)
    a["latency"] = _latencies(ref, penalty_ms)
    b["latency"] = _latencies(selected, penalty_ms, overhead_ms)
    deltas = {key: _difference(b[key], a[key]) for key in (
        "acceptance", "cost_per_submission_microusd", "cost_per_accept_microusd", "mean_elapsed_ms"
    )}
    setup = sum(x["spent"] for x in accounts.values())
    reserve = sum(x["reserved"] for x in accounts.values())
    projection = _projection(a, b, len(ref), len(cases), setup + setup_microusd, reserve, volume)

    served = list(served)
    known = sum(x.cost_microusd or 0 for x in served)
    unbounded = any(x.cost_microusd is None and x.outstanding_microusd is None for x in served)
    upper = None if unbounded else known + sum(x.outstanding_microusd or 0 for x in served)
    ref_means = {flow: _mean_cost(rows) for flow, rows in by_flow.items()
                 if len(rows) == expected[flow]}
    matched = [ref_means.get(x.workflow) for x in served]
    baseline = sum(matched) if served and all(x is not None for x in matched) else None
    accepted = sum(x.accepted for x in served)
    meters = {}
    for item in served:
        for name, value in item.usage:
            counts = meters.setdefault(name, {"reported": 0, "sum": 0})
            counts["reported"] += 1
            counts["sum"] += value
    gross = net = None
    if baseline is not None:
        gross = [baseline - upper if upper is not None else None, baseline - known]
        net = [gross[0] - setup - reserve - setup_microusd if gross[0] is not None else None,
               gross[1] - setup - setup_microusd]
    return dict(
        calibration=dict(external_setup_microusd=setup_microusd, known_microusd=setup, outstanding_microusd=reserve, sessions=accounts,
                         cost_scope="incremental_local_calibration",
                         imported_evidence_acquisition_cost="excluded"),
        paired_calibration=dict(reference=a, selected=b, coverage=len(ref), total_workloads=len(cases),
                                selected_minus_reference=deltas, estimate="in_sample_policy_replay",
                                contextual_overhead_microusd=overhead_cost, contextual_overhead_ms=overhead_ms),
        serving=dict(latency=_latencies(served, penalty_ms), usage_meters=meters, submitted=len(served), accepted=accepted, known_microusd=known,
                     upper_microusd=upper, missing_receipts=sum(x.cost_microusd is None for x in served),
                     mean_elapsed_ms=sum(x.elapsed_ms for x in served) / len(served) if served else None,
                     cost_per_submission_range_microusd=_per_unit(known, upper, len(served)),
                     cost_per_accept_range_microusd=_per_unit(known, upper, accepted),
                     estimated_reference_microusd=baseline, counterfactual_basis="calibration_workflow_means",
                     estimated_savings_range_microusd=gross, estimated_net_savings_range_microusd=net),
        **projection,
    )


def _per_unit(lower, upper, n):
    return [lower / n, upper / n if upper is not None else None] if n else None


def _show(value):
    return "unknown" if value is None else f"{value:,.5g}"


def _range(bounds):
    if bounds is None:
        return "unavailable"
    if bounds[0] == bounds[1]:
        return _show(bounds[0])
    return f"{_show(bounds[0])} to {_show(bounds[1])}"


def _loss_summary(metric):
    observed, upper = metric["quality_loss"], metric["upper_quality_loss"]
    if observed is None:
        return "unknown loss"
    if upper is None:
        return f"observed loss {100 * observed:.2f} pp; insufficient independent cluster evidence for an upper bound"
    return f"observed loss {100 * observed:.2f} pp, upper loss {100 * upper:.2f} pp"


def format_report(report):
    """Render calibration estimates, observed spend and workflow-matched counterfactuals."""
    fit, cal = report["plan"], report["calibration"]
    paired = report.get("paired_holdout", report["paired_calibration"])
    serving = report["serving"]
    a, b = paired["reference"], paired["selected"]
    d = paired["selected_minus_reference"]
    metric = fit["strategy_metrics"].get(fit["strategy"], fit["strategy_metrics"]["fixed"])
    if report.get("headline_basis") == "holdout":
        metric = fit["validation"]["aggregate"]["selected"]
    lines = [
        f"Reference {report['reference']} | strategy {fit['strategy']} | default {fit['default']}",
        fit["rationale"].capitalize() + ".",
    ]
    if "validation" in fit:
        lines.append(f"Mode {fit['adoption_mode']}. Downgrade active: {fit['activated']}. "
                     f"Validation: {fit['validation']['status']}.")
    if fit["workflows"]:
        lines.append("Workflow choices include " + ", ".join(
            f"{flow} → {key}" for flow, key in sorted(fit["workflows"].items())) + ".")
    lines.extend([
        f"Paired {report.get('headline_basis', 'calibration')} covers {paired['coverage']}/{paired['total_workloads']} workloads. "
        f"The reference accepted {a['accepted']}/{a['submitted']} and the plan accepted "
        f"{b['accepted']}/{b['submitted']}.",
        f"The {report['qualification']} plan estimate has {_loss_summary(metric)}. "
        "Loss is the reference acceptance rate minus the plan rate, in percentage points.",
    ])
    if report.get("max_quality_loss") is not None:
        lines.append(f"The allowed loss is {100 * report['max_quality_loss']:.2f} percentage points.")
    if report.get("confidence"):
        lines.append(f"The configured confidence level for qualification is {100 * report['confidence']:g}%.")
    if report["qualification"] == "exploratory" and not report.get("confidence"):
        lines.append("The exploratory upper loss equals the observed loss.")
    if fit["strategy"] == "knn":
        lines.append("Neighbor selection excluded the case being scored. This replay uses registration data.")
    alternatives = {**fit["alternatives"], **fit.get("evaluated_recovery_paths", {})}
    for key, m in sorted(alternatives.items()):
        lines.append(f"  {key} | {m['samples']}/{m['expected_cases']} pairs | "
                     f"{_loss_summary(m)} | {m['reason']}")
    lines.extend([
        f"Mean elapsed time was {_show(a['mean_elapsed_ms'])} ms for the reference and "
        f"{_show(b['mean_elapsed_ms'])} ms for the plan (change {_show(d['mean_elapsed_ms'])} ms).",
        f"Micro-USD per submission was {_show(a['cost_per_submission_microusd'])} for the reference "
        f"and {_show(b['cost_per_submission_microusd'])} for the plan "
        f"(change {_show(d['cost_per_submission_microusd'])}).",
        f"Micro-USD per acceptance was {_show(a['cost_per_accept_microusd'])} for the reference "
        f"and {_show(b['cost_per_accept_microusd'])} for the plan "
        f"(change {_show(d['cost_per_accept_microusd'])}).",
    ])
    validated_ms = metric["mean_validated_ms"]
    ref_validated_ms = fit["alternatives"][report["reference"]]["mean_validated_ms"]
    if report.get("headline_basis") != "holdout" and validated_ms is not None and ref_validated_ms is not None and (
        validated_ms != b["mean_elapsed_ms"] or ref_validated_ms != a["mean_elapsed_ms"]
    ):
        lines.append(f"With the failure penalty, mean validation time is {_show(ref_validated_ms)} ms for "
                     f"the reference and {_show(validated_ms)} ms for the plan "
                     f"(change {_show(validated_ms - ref_validated_ms)} ms).")
    if paired["contextual_overhead_microusd"] or paired["contextual_overhead_ms"]:
        lines.append(f"Each projected plan submission includes {paired['contextual_overhead_microusd']} "
                     f"micro-USD and {_show(paired['contextual_overhead_ms'])} ms of retrieval overhead.")
    lines.append(f"Incremental calibration spend is {cal['known_microusd']} micro-USD with "
                 f"{cal['outstanding_microusd']} micro-USD outstanding. "
                 "The ledger excludes historical acquisition costs of imported evidence.")
    status = report["projection_status"]
    if report["projected_net_savings_microusd"] is not None:
        lines.append(f"At {report['projection_submissions']} projected submissions and equal accepted output, "
                     f"estimated net savings are {_range(report['projected_net_savings_microusd'])} micro-USD. "
                     "The range reflects outstanding calibration charges at the measured workload mix.")
        if status == "positive_unit_savings":
            lines.append(f"Estimated break-even volume is {_range(report['break_even_submissions'])} submissions.")
        else:
            lines.append("The projection shows no positive savings per submission to repay setup costs.")
    else:
        reasons = {
            "no_paired_workloads": "there are no paired outcomes",
            "incomplete_workload_coverage": "some workloads lack a paired outcome",
            "zero_accepted_results": "a compared path accepted zero workloads, so cost per acceptance is undefined",
            "missing_calibration_charges": "some calibration charges are unknown",
        }
        lines.append(f"Projected savings and break-even are unavailable because {reasons[status]}.")
    lines.append(f"Serving observations cover {serving['submitted']} submissions and "
                 f"{serving['accepted']} acceptances. Recorded spend is {serving['known_microusd']} "
                 f"micro-USD with an upper bound of {_show(serving['upper_microusd'])} micro-USD.")
    if serving["submitted"]:
        lines.append(f"Serving cost is {_range(serving['cost_per_submission_range_microusd'])} micro-USD "
                     f"per submission and {_range(serving['cost_per_accept_range_microusd'])} per acceptance. "
                     f"Mean elapsed time is {_show(serving['mean_elapsed_ms'])} ms.")
        if not serving["accepted"]:
            lines.append("Cost per serving acceptance is undefined with zero accepted requests.")
        if serving["missing_receipts"]:
            lines.append(f"{serving['missing_receipts']} serving submissions have unknown charges.")
        if serving["estimated_reference_microusd"] is None:
            lines.append("The serving cost comparison lacks complete reference charges for the observed workflows.")
        else:
            lines.append(f"Workflow-matched {report.get('headline_basis', 'calibration')} means imply {_show(serving['estimated_reference_microusd'])} "
                         f"micro-USD of reference spend over the same submissions. Estimated net savings after "
                         f"incremental calibration are {_range(serving['estimated_net_savings_range_microusd'])} micro-USD.")
    latency = b.get("latency", {})
    if latency.get("penalized_p95_ms") is not None:
        lines.append(f"Penalized median {_show(latency['penalized_median_ms'])} ms, "
                     f"p95 {_show(latency['penalized_p95_ms'])} ms on {latency['submitted_n']} submissions. "
                     f"Accepted-only p95 {_show(latency['accepted_p95_ms'])} ms on {latency['accepted_n']} accepts.")
        explanation = {
            "failure_at_penalty": "Failures put the p95 at the configured failure penalty.",
            "failure_above_penalty": "Failed submissions took longer than the penalty at p95.",
            "accepted": "The penalized p95 corresponds to successful submissions.",
            "mixed_tie": "Successful and failed submissions tie at p95; attribution is ambiguous.",
        }.get(latency.get("p95_attribution"))
        if explanation:
            lines.append(explanation)
    for title, key in (("Failure categories", "failure_categories"), ("Recovery actions", "recovery_actions")):
        if report.get(key):
            lines.append(title + " include " + ", ".join(
                f"{name} ({count})" for name, count in sorted(report[key].items())) + ".")
    if report["revalidate"]:
        lines.append("Revalidation signals include " + ", ".join(report["revalidate"]) + ".")
    if "history" in report:
        history = report["history"]
        prior = history["catalog_match"]["empirical_prior"]
        lines.append(f"Historical prior: {prior['reason']}.")
        pair = history["registration"]
        if pair:
            lines.append(f"{pair['study']} registration on {pair['cases']} paired cases: "
                         f"low lost {pair['losses']} reference successes and gained {pair['gains']}.")
            for arm, cell in pair["arms"].items():
                price = _show(cell["estimated_microusd_per_accept"])
                lines.append(f"  {arm}: {cell['accepted']} accepted, p95 {cell['p95_ms']} ms, "
                             f"estimated {price} micro-USD per acceptance at host rates.")
        if "maintenance" in history:
            comparison = history["maintenance"]
            lines.append(f"Maintenance calibration comparison against fixed High: {comparison['reason']}.")
            for name, row in comparison["comparisons"].items():
                cost = _show(row["reconstructed_per_accept_microusd"])
                lines.append(f"  {name}: {row['accepted']}/{row['submitted']} accepted, "
                             f"{row['losses']} lost and {row['gains']} gained vs High, "
                             f"{cost} micro-USD per acceptance at host rates.")
        supplement = history["local_report"]
        lines.append(f"Local reference report: {supplement['status']}.")
        if supplement["status"] == "available":
            lines.extend(supplement["catalog"]["summary"])
    return "\n".join(lines)
