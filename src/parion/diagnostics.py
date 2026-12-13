"""Reconstruct selection evidence locally and export a small host-owned event."""

from __future__ import annotations

import json
from dataclasses import asdict

from .routing import _eligible, _metric_rank


def explain(router, request, decision, policy=None):
    """Explain a completed decision against the original snapshot, without calling a judge."""
    winner = router.catalog.resolve_revision(decision.model_id, decision.revision)
    if winner is None:
        raise ValueError("the selected revision is absent from this snapshot")
    charge = (
        decision.classifier_spent
        if decision.classifier_spent is not None
        else decision.classifier_reserved
    )
    elapsed = decision.classifier_ms or 0
    others = []
    discarded = []
    models = tuple(m for m in router.catalog.models if _eligible(m, request))
    comparable = policy is not None and (
        bool(policy.suite)
        or len(
            {
                m.measurements[decision.task].suite
                for m in models
                if decision.task in m.measurements
            }
        )
        <= 1
    )
    for m in router.catalog.models:
        if (m.id, m.revision) == (winner.id, winner.revision):
            continue
        reason = None
        if m not in models:
            if (
                request.output_contract
                and request.output_contract not in m.capabilities
            ):
                reason = "output_contract"
            elif request.required - m.capabilities:
                reason = "capabilities"
            else:
                reason = "token_limits"
        elif policy:
            assessment = _metric_rank(
                m,
                decision.task,
                request,
                policy,
                charge or 0,
                elapsed,
                comparable,
                explain=True,
            )
            if isinstance(assessment, str):
                reason = assessment
        if reason:
            discarded.append(dict(model=m.id, revision=m.revision, reason=reason))
        else:
            others.append(m)
    alternative = None
    if others:
        alt = router._choose(
            others,
            decision.task,
            request,
            policy,
            "explain",
            charge=charge or 0,
            elapsed=elapsed,
        )
        a, b = (
            winner.measurements.get(decision.task),
            router.catalog.resolve_revision(alt.model_id, alt.revision),
        )
        alt_metric = b.measurements.get(decision.task)
        alternative = dict(
            model=alt.model_id,
            revision=alt.revision,
            basis=alt.basis,
            measured_quality_delta=a.quality - alt_metric.quality
            if a and alt_metric and a.suite == alt_metric.suite
            else None,
        )
    return dict(
        selected=winner.id,
        revision=winner.revision,
        task=decision.task,
        decisive=decision.basis,
        source=decision.source,
        alternative=alternative,
        discarded=discarded,
    )


def decision_event(decision, *, run_id, case_id, turn_id, policy_version):
    """Pass the result to a callback, JSONL stream or OpenTelemetry span."""
    return dict(
        schema=1,
        run_id=run_id,
        case_id=case_id,
        turn_id=turn_id,
        policy_version=policy_version,
        **asdict(decision),
    )


def jsonl_sink(stream):
    def write(event):
        stream.write(json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n")

    return write


def otel_sink(span):
    def write(event):
        attrs = {
            key: value
            for key, value in event.items()
            if isinstance(value, (str, int, float, bool))
        }
        span.add_event("model.router.decision", attributes=attrs)

    return write
