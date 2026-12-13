"""Prespecified, single-look replay of a frozen optimization plan on independent families."""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict

from .flows import Embedding
from .optimization_policy import Outcome, Workload, _improves, _plan_metrics, local_choice
from .profiles import integer, label, number


def required_independent_clusters(max_quality_loss, confidence=.95, comparisons=1):
    """Minimum families with zero discordances for the two one-sided exact bounds.

    Assumes complete pairs, iid families and a prespecified comparison family.
    This best-case threshold is not power against a specified alternative.
    A zero tolerance has no finite solution at positive confidence.
    """
    number(max_quality_loss, "maximum quality loss", 1)
    number(confidence, "confidence", 1)
    integer(comparisons, "comparison count")
    if not comparisons or not 0 < confidence < 1:
        raise ValueError("a positive comparison count and confidence between 0 and 1 are required")
    if max_quality_loss == 0:
        return None
    if max_quality_loss == 1:
        return 1
    log_alpha = math.log1p(-confidence) - math.log(2 * comparisons)
    return math.ceil(log_alpha / math.log1p(-max_quality_loss))


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _unpack_case(values):
    values = dict(values)
    if values.get("embedding") is not None:
        values["embedding"] = Embedding(**values["embedding"])
    return Workload(**values)


class ValidationStudy:
    """Keep holdouts out of calibration, later cohorts, and plan fitting."""

    def __init__(self):
        self.seen_ids = set()
        self.seen_clusters = set()
        self.seen_plans = set()
        self.frozen = None
        self.receipt = None
        self.cases = {}
        self.rows = {}
        self.choices = {}
        self.report = {"status": "incomplete", "reason": "no_frozen_holdout"}

    def check_calibration(self, cases):
        if any(c.case_id in self.seen_ids or c.cluster_id in self.seen_clusters for c in cases):
            raise ValueError("calibration overlaps a registered holdout case or cluster")

    def invalidate(self, reason):
        self.frozen = self.receipt = None
        self.cases, self.rows, self.choices = {}, {}, {}
        self.report = {"status": "incompatible", "reason": reason}

    def freeze(self, optimizer, workloads):
        if optimizer._active or not optimizer._cases or optimizer._invalid:
            raise ValueError("freeze requires completed calibration on current identities")
        if self.frozen is not None:
            raise ValueError("this calibrated plan already has a registered holdout")
        cases = list(workloads)
        if not cases or any(not isinstance(c, Workload) for c in cases):
            raise ValueError("register a nonempty holdout of Workload objects")
        if len({c.case_id for c in cases}) != len(cases):
            raise ValueError("duplicate holdout workload")
        self.check_calibration(cases)
        calibration_clusters = {c.cluster_id for c in optimizer._cases.values()}
        if any(c.case_id in optimizer._cases or c.cluster_id is not None and
               c.cluster_id in calibration_clusters for c in cases):
            raise ValueError("holdout overlaps calibration workload or cluster")

        policy = optimizer._economic_policy()
        manifest = json.loads(json.dumps([asdict(c) for c in sorted(cases, key=lambda c: c.case_id)]))
        fit = optimizer._fit
        plan_id = _digest([optimizer._scope, asdict(policy), fit, optimizer.export_evidence()["outcomes"],
                           sorted((c.case_id, c.cluster_id, c.workflow)
                                  for c in optimizer._cases.values())])
        if plan_id in self.seen_plans:
            raise ValueError("this calibrated plan already used its independent validation")
        selections = {c.case_id: local_choice(fit, optimizer.reference.id, policy,
                      optimizer._cases, optimizer._rows, c.workflow, c.embedding)[0] for c in cases}
        groups = sorted({c.workflow for c in cases})
        workflow_claims = policy.require_workflow_quality or fit["strategy"] == "workflow"
        look = len(self.seen_plans) + 1
        comparisons = policy.max_validation_looks * (1 + (len(groups) if workflow_claims else 0))
        self.frozen = dict(plan_id=plan_id, workloads=manifest, selections=selections,
                           criteria=asdict(policy), header=optimizer.evidence_header(),
                           quality_comparisons=comparisons, validation_look=look)
        self.cases = {c.case_id: c for c in cases}
        self.choices = selections
        self.seen_ids.update(self.cases)
        self.seen_clusters.update(c.cluster_id for c in cases if c.cluster_id is not None)
        self.seen_plans.add(plan_id)
        self.report = dict(status="incomplete", reason="awaiting_paired_holdout", plan_id=plan_id,
                           manifest_id=_digest(self.frozen))
        return deepcopy(self.frozen)

    def evaluate(self, optimizer, observations, header, source):
        label(source, "holdout evidence provenance")
        if optimizer._active or self.frozen is None or self.receipt is not None:
            raise ValueError("register one fresh holdout before importing its results")
        if header != self.frozen["header"] or asdict(optimizer._economic_policy()) != self.frozen["criteria"]:
            self.invalidate("incompatible_validation_evidence_or_criteria")
            return deepcopy(self.report)
        ref = optimizer.reference.id
        rows = {c: {} for c in self.cases}
        for (case_id, key), outcome in observations.items():
            if case_id not in rows or key not in {ref, self.choices[case_id]}:
                raise ValueError("outcome outside the frozen validation comparison")
            if not isinstance(outcome, Outcome):
                raise ValueError("expected imported graded Outcome objects")
            rows[case_id][key] = outcome
        policy = optimizer._economic_policy()
        comparisons = self.frozen["quality_comparisons"]

        def assess(ids):
            reference = _plan_metrics(ids, dict.fromkeys(ids, ref), ref, rows, policy,
                                      comparisons, self.cases)
            selected = _plan_metrics(ids, self.choices, ref, rows, policy, comparisons, self.cases,
                                     knn=optimizer._fit["strategy"] == "knn")
            return {"reference": reference, "selected": selected}

        aggregate = assess(list(self.cases))
        groups = defaultdict(list)
        for case in self.cases.values():
            groups[case.workflow].append(case.case_id)
        by_flow = {flow: assess(ids) for flow, ids in groups.items()}
        selected = aggregate["selected"]
        scopes = set(optimizer._fit["workflow_alternatives"])
        workflow_claims = policy.require_workflow_quality or optimizer._fit["strategy"] == "workflow"
        missing_clusters = any(c.cluster_id is None for c in (*self.cases.values(), *optimizer._cases.values()))
        if selected["samples"] != len(self.cases):
            status, reason = "incomplete", "missing_paired_outcomes"
        elif missing_clusters and policy.confidence > 0:
            status, reason = "incomplete", "cluster_independence_unknown"
        elif policy.confidence and selected["independent_clusters"] < policy.min_cases:
            status, reason = "incomplete", "insufficient_clusters"
        elif workflow_claims and scopes - groups.keys():
            status, reason = "incomplete", "missing_workflow_evidence"
        elif not selected["eligible"]:
            status, reason = "not_qualified", selected["reason"]
        elif workflow_claims and any(not m["selected"]["eligible"] for m in by_flow.values()):
            status, reason = "not_qualified", "workflow_qualification_failed"
        elif any(k != ref for k in self.choices.values()) and not _improves(
                selected, aggregate["reference"], policy.min_relative_gain):
            status, reason = "not_qualified", "minimum_gain"
        elif self.frozen["validation_look"] > policy.max_validation_looks:
            status, reason = "exploratory", "prespecified_validation_looks_exhausted"
        elif (optimizer._fit["strategy"] in ("knn", "workflow") or
              set(self.choices.values()) & optimizer._recovery_paths):
            status, reason = "exploratory", "experimental_strategy_without_independent_fixed_comparator"
        elif not policy.confidence or missing_clusters:
            status, reason = "exploratory", "exploratory_point_estimate"
        else:
            status, reason = "independently_validated", "frozen_holdout_qualified"
        self.rows = rows
        self.receipt = dict(source=source, outcomes={
            c: {key: asdict(r) for key, r in by_key.items()} for c, by_key in rows.items()
        })
        self.report.update(status=status, reason=reason, source=source, aggregate=aggregate,
                           workflow_metrics=by_flow, quality_comparisons=comparisons,
                           validation_look=self.frozen["validation_look"],
                           scope=optimizer._fit["quality_scope"],
                           estimand=optimizer._fit["quality_estimand"],
                           economic_uncertainty="descriptive paired costs at the observed mix")
        return deepcopy(self.report)

    def snapshot(self):
        return dict(frozen=self.frozen, receipt=self.receipt, report=self.report,
                    seen_ids=sorted(self.seen_ids), seen_clusters=sorted(self.seen_clusters),
                    seen_plans=sorted(self.seen_plans))

    def restore(self, optimizer, snapshot):
        """Recompute decisions and bounds from the saved prespecification and receipts."""
        frozen = snapshot["frozen"]
        if frozen is not None:
            self.seen_plans = set(snapshot["seen_plans"]) - {frozen["plan_id"]}
            if self.freeze(optimizer, [_unpack_case(c) for c in frozen["workloads"]]) != frozen:
                raise ValueError("saved validation manifest differs from the fitted plan")
            if snapshot["receipt"] is not None:
                receipt = snapshot["receipt"]
                rows = {(c, k): Outcome(**r) for c, by_key in receipt["outcomes"].items()
                        for k, r in by_key.items()}
                self.evaluate(optimizer, rows, frozen["header"], receipt["source"])
        elif snapshot["report"]["status"] == "incompatible":
            self.invalidate(snapshot["report"]["reason"])
        if self.report != snapshot["report"]:
            raise ValueError("saved validation differs from the recomputed holdout")
        for attr in ("seen_ids", "seen_clusters", "seen_plans"):
            old = set(snapshot[attr])
            if not old >= getattr(self, attr):
                raise ValueError("saved holdout history omits current validation")
            setattr(self, attr, old)
        self.check_calibration(optimizer._cases.values())
