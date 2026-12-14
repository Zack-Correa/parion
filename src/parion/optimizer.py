"""Local optimization lifecycle for host-owned inference and validation."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .budget import _ledger_call
from .bundled import inspect_catalog
from .knowledge import empirical_prior, history_report
from .flows import Embedding
from .optimization_calibration import run_calibration
from .optimization_policy import OptimizationPolicy, Outcome, Workload, fit, local_choice
from .optimization_report import ServingObservation, economics, format_report
from .profiles import Catalog, ModelProfile, integer, label
from .recovery import RecoveryDecision, after_validation
from .registry import _entry, outcome_identity, pricing_identity
from .routing import PolicyUnsatisfied, Request, _cost, _eligible
from .validation import ValidationStudy
from .utility import UtilityPreferences, _DIGEST as _UTILITY_DIGEST, _METHOD, select_pretrained
from .maintenance import _profiles as maintenance_profiles


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class OptimizationDecision:
    profile: ModelProfile
    reason: str
    workflow: str | None
    scope: str
    cost_bound_microusd: int | None


class InferenceOptimizer:
    """Calibrate on representative tasks. Select locally without sending the prompt anywhere."""

    def __init__(self, *, reference: ModelProfile, candidates=(), rubric: str,
                 workload_scope: str, policy: OptimizationPolicy | None = None, recovery_paths=(),
                 use_bundled_evidence: bool = True, workload_kind: str | None = None,
                 pretrained: UtilityPreferences | None = None):
        if pretrained is not None and (not isinstance(pretrained, UtilityPreferences) or policy is not None):
            raise ValueError("choose a pretrained utility contract or a local optimization policy")
        self._pretrained = pretrained
        if workload_kind is not None:
            label(workload_kind, "workload kind")
        self.workload_kind = workload_kind
        if type(use_bundled_evidence) is not bool:
            raise ValueError("use_bundled_evidence must be boolean")
        self._use_bundled_evidence = use_bundled_evidence
        label(rubric, "versioned validator")
        label(workload_scope, "versioned workload population and history conditions")
        self.reference = reference
        self.catalog = Catalog((reference, *candidates))
        self._profiles = {m.id: m for m in self.catalog.models}
        self._policy = policy or OptimizationPolicy()
        if self.policy.objective == "reasoning_tokens":
            deployments = {(m.execution.provider, m.execution.deployment)
                           for m in self.catalog.models if m.execution}
            if len(deployments) != 1 or any(m.execution is None for m in self.catalog.models):
                raise ValueError("reasoning token comparison requires a common native deployment")
        self.rubric = rubric
        self.workload_scope = workload_scope
        self._identities = {m.id: outcome_identity(m) for m in self.catalog.models}
        # A recovery-path profile represents a separately evaluated whole policy.
        # Its native configuration is the first attempt; the reference is the only retry.
        self._recovery_paths = frozenset(recovery_paths)
        if self._recovery_paths and not self.policy.allow_experimental:
            raise ValueError("recovery paths require allow_experimental=True")
        if not self._recovery_paths <= (self._profiles.keys() - {reference.id}):
            raise ValueError("recovery paths must be explicitly registered non-reference profiles")
        self._tariffs = {p.id: pricing_identity(p) for p in self.catalog.models}
        for key in self._recovery_paths:
            self._identities[key] = _digest(["validated-retry-v1", self._identities[key],
                                             self._identities[reference.id]])
            self._tariffs[key] = _digest([self._tariffs[key], self._tariffs[reference.id]])
        self._namespace = _digest([rubric, workload_scope])
        self._scope = _digest([reference.id, self._identities, self._tariffs, rubric, workload_scope, asdict(self.policy)])
        if workload_kind is not None:
            self._scope = _digest([self._scope, workload_kind])
        if pretrained is not None:
            self._scope = _digest([self._scope, _UTILITY_DIGEST, asdict(pretrained), use_bundled_evidence])
            for profile in self.catalog.models:
                bound_rate = profile.max_input_price if profile.max_input_price is not None else profile.input_price
                if bound_rate is not None and (pretrained.cache_write_price or 0) > bound_rate:
                    raise ValueError("max_input_price must cover cache writes for a bounded dispatch")
        self._utility_profiles = maintenance_profiles(self, _METHOD) if pretrained and use_bundled_evidence else {}
        self._cases = {}
        self._rows = {}
        self._sources = set()
        self._accounts = {}
        self._served = {}
        self._prior_paused = False
        self._invalid = set()
        self._active = False
        self._study = ValidationStudy()
        self._fit = self._build({}, {})
        self._bundled_evidence = inspect_catalog(
            self.catalog, reference, rubric, workload_scope, self._recovery_paths,
            enabled=use_bundled_evidence,
        )

        self._prior = (empirical_prior(self.catalog, reference, self.policy, rubric, workload_scope,
                                       workload_kind, self._recovery_paths)
                       if use_bundled_evidence and self._bundled_evidence["status"] != "invalid"
                       else {"recommendation": None, "reason": self._bundled_evidence["reason"]})
        self._bundled_evidence["empirical_prior"] = self._prior

    @property
    def bundled_evidence(self):
        """Historical measurements and a candidate to investigate under this scope."""
        diagnostic = deepcopy(self._bundled_evidence)
        guidance = self.calibration_comparison()
        if "population" in guidance:
            diagnostic["calibration_study"] = {
                key: guidance[key] for key in ("population", "requested_model", "identity_level", "role",
                                                "reason", "primary_baseline", "execution_authorized")
            }
        return diagnostic

    @property
    def pretrained(self):
        return self._pretrained

    @property
    def policy(self):
        return self._policy

    def _economic_policy(self):
        setup = self.policy.setup_microusd + sum(a["spent"] + a["reserved"] for a in self._accounts.values())
        return replace(self.policy, setup_microusd=setup)

    def _build(self, cases, rows):
        policy = self._economic_policy()
        multiplier = 2 if self._recovery_paths else 1
        result = fit(self.reference.id, tuple(self._profiles), policy, cases, rows,
                     comparison_multiplier=multiplier)
        if self._recovery_paths:
            simple = fit(self.reference.id, tuple(k for k in self._profiles if k not in self._recovery_paths),
                         policy, cases, rows, comparison_multiplier=multiplier)
            def score(plan):
                key = plan["strategy"]
                return plan["strategy_metrics"].get(key, plan["strategy_metrics"]["fixed"])
            planned, baseline = score(result), score(simple)
            from .optimization_policy import _improves
            if not _improves(planned, baseline, policy.min_relative_gain):
                simple["evaluated_recovery_paths"] = {k: result["alternatives"][k]
                                                      for k in sorted(self._recovery_paths)}
                result = simple
        result["recovery"] = {k: self.reference.id for k in sorted(self._recovery_paths)}
        return result

    @property
    def _validation(self):
        return self._study.report

    def _downgrade_allowed(self):
        if self._invalid or self._fit["strategy"] == "reference" or self.policy.adoption_mode == "report_only":
            return False
        status = self._validation["status"]
        if status == "independently_validated":
            return True
        exploratory = status == "exploratory" or self._validation["reason"] == "no_frozen_holdout"
        return self.policy.adoption_mode == "exploratory" and exploratory and not self.policy.require_workflow_quality

    @property
    def plan(self):
        result = dict(deepcopy(self._fit), validation=deepcopy(self._validation),
                      adoption_mode=self.policy.adoption_mode, activated=self._downgrade_allowed())
        if self.pretrained is not None:
            result["pretrained"] = dict(contract=asdict(self.pretrained), qualification="empirical_transfer",
                                        resource_sha256=_UTILITY_DIGEST,
                                        matched_profiles=sorted(self._utility_profiles))
        return result

    def freeze_plan(self, holdout_cases):
        """Register case and family membership and predictions before inspecting holdout outcomes."""
        return self._study.freeze(self, holdout_cases)

    async def validate_plan(self, observations, *, header, source):
        """Evaluate imported (case ID, selected or reference ID) pairs once, without dispatch."""
        return self._study.evaluate(self, observations, header, source)

    def _holdout_evidence(self):
        if self._study.receipt is None:
            return None
        return self._study.cases, self._study.rows, self._study.choices

    def evidence_header(self):
        """Producer metadata. Capture at measurement time and store with the observations."""
        return dict(schema=2, tariffs=dict(self._tariffs), rubric=self.rubric, workload_scope=self.workload_scope,
                    configurations=dict(self._identities))

    def add_evidence(self, workloads, observations, *, header, source):
        """Import host-authorized calibration pairs. Missing pairs remain unknown.

        observations maps (case ID, config ID) to Outcome. Import conflicts are atomic.
        A case ID must identify an independent, immutable workload in this population.
        """
        if self._active:
            raise RuntimeError("calibration is in progress")
        self._merge(workloads, observations, header, source)
        return self.plan

    def _merge(self, workloads, observations, header, source):
        label(source, "evidence provenance")
        if (header["schema"] != 2 or header["rubric"] != self.rubric or
                header["workload_scope"] != self.workload_scope):
            raise ValueError("incompatible evidence rubric or workload scope")
        cases = dict(self._cases)
        rows = {key: dict(value) for key, value in self._rows.items()}
        for case in workloads:
            if not isinstance(case, Workload) or cases.setdefault(case.case_id, case) != case:
                raise ValueError("conflicting workload identity")
            rows.setdefault(case.case_id, {})
        for (case_id, config_id), result in observations.items():
            if (case_id not in cases or config_id not in self._identities or
                    header["configurations"].get(config_id) != self._identities[config_id]):
                raise ValueError("incompatible evidence configuration or case")
            if not isinstance(result, Outcome):
                raise ValueError("expected a measured Outcome")
            if header.get("tariffs", {}).get(config_id) != self._tariffs[config_id]:
                # Keep compatible acceptance and latency; historical charges cannot price a new tariff.
                result = replace(result, cost_microusd=None)
            previous = rows[case_id].get(config_id)
            if (not isinstance(result, Outcome) or
                    (previous is not None and previous != result and
                     (previous.cost_microusd is not None or
                      replace(previous, cost_microusd=result.cost_microusd) != result))):
                raise ValueError("conflicting observations for one case and configuration")
            rows[case_id][config_id] = result
        self._study.check_calibration(cases.values())
        fitted = self._build(cases, rows)
        if self._study.frozen is not None and (cases != self._cases or rows != self._rows):
            self._study.invalidate("calibration_changed")
        self._cases, self._rows, self._fit = cases, rows, fitted
        self._sources.add(source)

    def _known(self, ids):
        return {(c, m): o for c in ids for m, o in self._rows.get(c, {}).items()}

    def _batch(self, workloads):
        cases = tuple(workloads)
        ids = set()
        for case in cases:
            if (not isinstance(case, Workload) or case.case_id in ids or
                    self._cases.get(case.case_id, case) != case):
                raise ValueError("invalid, conflicting or duplicate workload")
            ids.add(case.case_id)
        self._study.check_calibration(cases)
        return cases

    def calibration_comparison(self, *, cache_write_prices=None, population=None):
        """Compare host-priced fixed efforts and nominate a pair for optional local calibration."""
        from .maintenance import calibration_comparison
        return calibration_comparison(self, cache_write_prices=cache_write_prices, population=population)

    def prepare_calibration(self, *, cache_write_prices=None):
        """Create a fresh two-profile calibration optimizer from a supported development comparison.

        The host explicitly requests this smaller catalog before collecting any local evidence.
        All calibration, budget, holdout and serving operations retain their ordinary contracts.
        Return None when the evidence supplies no pair.
        """
        pair = self.calibration_comparison(cache_write_prices=cache_write_prices)["calibration_pair"]
        if pair is None:
            return None
        return type(self)(reference=self.reference, candidates=[self._profiles[pair[1]]],
                          policy=self.policy, rubric=self.rubric, workload_scope=self.workload_scope,
                          workload_kind=self.workload_kind, use_bundled_evidence=self._use_bundled_evidence)

    async def quote(self, workloads, *, ledger, session_id, upper_bound, cache_write_prices=None):
        """Estimate unexecuted maximum exposure without authorizing inference."""
        from .optimization_calibration import quote_calibration
        cases = self._batch(workloads)
        quote = await quote_calibration(cases, self.catalog.models,
                                       known=self._known({c.case_id for c in cases}), ledger=ledger,
                                       session_id=session_id, rubric=self._namespace, configuration_scopes=self._identities,
                                       pricing_scopes=self._tariffs, upper_bound=upper_bound)
        guidance = self.calibration_comparison(cache_write_prices=cache_write_prices)
        if "population" in guidance:
            return replace(quote, historical_comparison=guidance)
        return quote

    async def calibrate(self, workloads, *, execute, validate, upper_bound, ledger,
                        session_id, budget_microusd, order_seed=0):
        """Authorize a bounded, restartable calibration. Costs are integer micro-USD."""
        if self._active:
            raise RuntimeError("calibration is in progress")
        cases = self._batch(workloads)
        known = self._known({case.case_id for case in cases})
        self._active = True
        try:
            result = await run_calibration(
                cases, self.catalog.models, known=known, ledger=ledger, session_id=session_id,
                budget_microusd=budget_microusd, order_seed=order_seed, rubric=self._namespace,
                configuration_scopes=self._identities, pricing_scopes=self._tariffs,
                upper_bound=upper_bound, execute=execute, validate=validate,
            )
            self._merge(cases, result.observations, self.evidence_header(), session_id)
            return result
        finally:
            try:
                try:
                    balance = await _ledger_call(ledger.balance, session_id)
                except KeyError:
                    pass
                else:
                    previous = self._economic_policy()
                    self._accounts[session_id] = asdict(balance)
                    if self._economic_policy() != previous:
                        self._fit = self._build(self._cases, self._rows)
                        if self._study.frozen is not None:
                            self._study.invalidate("calibration_expenditure_changed")
            finally:
                self._active = False

    def _historical_candidate(self, request, session):
        if self.policy.adoption_mode != "best_effort":
            return None
        prior = self._prior
        if (not prior.get("recommendation") or self._active or self._invalid or self._cases or
                self._accounts or self._study.frozen is not None or self._prior_paused):
            return None
        if (request.required or request.output_contract is not None or
                (request.cache_read_tokens and session is None) or
                (request.task is not None and request.task.value != "implementation")):
            return None
        if ((request.input_tokens is not None and request.input_tokens > prior["max_observed_input"]) or
                (request.max_output_tokens is not None and request.max_output_tokens < prior["max_observed_output"])):
            return None
        return prior["recommendation"]

    def select(self, request: Request, *, workflow=None, embedding=None, session=None,
               max_cost_microusd=None, maintenance_language=None):
        """Return a recommendation. A session is a pinned (config ID, revision) tuple."""
        if not isinstance(request, Request):
            raise TypeError("provide a Request with the host's contract and token envelope")
        if workflow is not None:
            label(workflow, "workflow")
        if maintenance_language is not None:
            label(maintenance_language, "maintenance language")
        if max_cost_microusd is not None:
            integer(max_cost_microusd, "request ceiling")
        decision_policy = self._economic_policy() if self._fit["strategy"] == "knn" else self.policy
        key, reason = local_choice(self._fit, self.reference.id, decision_policy, self._cases,
                                   self._rows, workflow, embedding)
        reference = self.reference.id
        allowed = self._downgrade_allowed()
        options = [(key, reason), (self._fit["default"], "calibrated_default"),
                   (reference, "reference_fallback")]
        novel = self._fit["strategy"] == "knn" and reason in {"insufficient_neighbors", "insufficient_local_evidence"}
        if novel:
            options = [(reference, "reference_for_unsupported_neighborhood")]
        prior_id = self._historical_candidate(request, session)
        if prior_id is not None:
            options.insert(0, (prior_id, "historical_prior"))
        pretrained_id = None
        if (self._utility_profiles and not self._active and not self._cases and not self._accounts and
                not self._invalid and self._study.frozen is None and not self._recovery_paths):
            chosen = select_pretrained(self, request, maintenance_language, max_cost_microusd)
            if chosen is not None:
                pretrained_id, _ = chosen
                options.insert(0, chosen)
        if session is not None:
            config_id, revision = session
            if config_id not in self._profiles or self._profiles[config_id].revision != revision:
                raise PolicyUnsatisfied("pinned revision is unavailable; host migration required")
            options = [(config_id, "session_affinity")]
        scoped = self._fit["workflow_alternatives"].get(workflow)
        strict = self.policy.require_workflow_quality
        conservative = self.policy.adoption_mode in ("conservative", "best_effort")
        for config_id, why in options:
            if config_id is None or config_id in self._invalid:
                continue
            metrics = (self._fit["alternatives"] if scoped is None else scoped).get(config_id, {})
            if config_id != reference and config_id not in (prior_id, pretrained_id):
                if novel or not allowed or (conservative and config_id != key):
                    continue
                # A fallback or a pinned alternative needs its own scope-specific admission.
                if (config_id != key or strict) and not metrics.get("eligible"):
                    continue
                if strict and scoped is None:
                    continue
            validation = self._validation
            if conservative and validation.get("status") == "independently_validated":
                role = "reference" if config_id == reference else "selected"
                by_flow = validation["workflow_metrics"].get(workflow)
                verified = (by_flow or validation["aggregate"]).get(role, {})
                if config_id != reference and strict and (not by_flow or not verified.get("eligible")):
                    continue
                if self.policy.max_latency_ms is not None:
                    if workflow is not None and (scoped is not None or strict) and by_flow is None:
                        continue
                    metrics = verified
            profile = self._profiles[config_id]
            if not _eligible(profile, request):
                continue
            if config_id in self._recovery_paths and (
                    self.reference.id in self._invalid or not _eligible(self.reference, request)):
                continue
            contextual = self._fit["strategy"] == "knn" and embedding is not None
            if self.policy.max_latency_ms is not None:
                if strict and scoped is None:
                    continue
                p95 = metrics.get("p95_latency_ms")
                if metrics.get("samples", 0) < self.policy.min_cases or p95 is None or p95 + (self.policy.knn_overhead_ms if contextual else 0) > self.policy.max_latency_ms:
                    continue
            bound = _cost(profile, request.input_tokens, request.max_output_tokens, upper_bound=True)
            if config_id in self._recovery_paths:
                retry = _cost(self.reference, request.input_tokens, request.max_output_tokens, upper_bound=True)
                bound = None if retry is None or bound is None else bound + retry
            if bound is not None and contextual:
                bound += self.policy.knn_overhead_microusd
            if max_cost_microusd is not None and (bound is None or bound > max_cost_microusd):
                continue
            if config_id == prior_id:
                why = "historical_prior:" + self._prior["study"] + ":unverified_locally"
            if why == "default":
                why = self._fit["rationale"]
            return OptimizationDecision(profile, why, workflow, self._scope, bound)
        raise PolicyUnsatisfied("no qualified configuration satisfies the request constraints")

    def recovery(self, decision, request, *, accepted, attempts_left, remaining_ms,
                 next_attempt_ms, available_microusd, side_effecting=None,
                 repeat_authorized=False, idempotency_guaranteed=False):
        """Recommend a verified retry on the reference. The host reserves and dispatches."""
        if decision.scope != self._scope:
            raise ValueError("foreign decision")
        profile = self.reference
        if not accepted and decision.profile.id not in self._recovery_paths:
            return RecoveryDecision("abstain", "no_recovery_path"), None
        if not accepted and (profile.id in self._invalid or not _eligible(profile, request)):
            raise PolicyUnsatisfied("reference unavailable for recovery")
        bound = _cost(profile, request.input_tokens, request.max_output_tokens, upper_bound=True)
        advice = after_validation(
            accepted=accepted, attempts_left=attempts_left, remaining_ms=remaining_ms,
            next_attempt_ms=next_attempt_ms, available_microusd=available_microusd,
            next_bound_microusd=bound, same_config=decision.profile.id == profile.id,
            side_effecting=side_effecting, repeat_authorized=repeat_authorized,
            idempotency_guaranteed=idempotency_guaranteed,
        )
        target = (OptimizationDecision(profile, advice.reason, decision.workflow, self._scope, bound)
                  if advice.action in {"repair", "escalate"} else None)
        return advice, target

    def observe(self, decision, *, request_id, accepted, cost_microusd, elapsed_ms,
                outstanding_microusd=None, actual_config=None, failure_category=None,
                recovery_actions=(), usage=()):
        """Record one completed request, including all attempts and any unresolved charge."""
        if decision.scope != self._scope:
            raise ValueError("foreign decision")
        selected = decision.profile
        config_id, revision = actual_config if actual_config is not None else (selected.id, selected.revision)
        changed = (config_id, revision) != (selected.id, selected.revision)
        obs = ServingObservation(request_id, decision.workflow, config_id, revision, accepted,
                                 cost_microusd, elapsed_ms, outstanding_microusd,
                                 failure_category, recovery_actions, changed, usage)
        previous = self._served.setdefault(request_id, obs)
        if previous != obs:
            updated = replace(previous, cost_microusd=obs.cost_microusd,
                              outstanding_microusd=obs.outstanding_microusd)
            if ((previous.cost_microusd is not None and not previous.outstanding_microusd)
                    or obs.cost_microusd is None or obs.outstanding_microusd
                    or obs.cost_microusd < (previous.cost_microusd or 0) or updated != obs):
                raise ValueError("conflicting receipt for request ID")
            self._served[request_id] = obs
        if not accepted and decision.reason.startswith("historical_prior:"):
            self._prior_paused = True
        if changed:
            self._invalid.add(selected.id)
            self._study.invalidate("served_identity_changed")
        return obs

    def report(self, *, projection_submissions=0, text=False, include_history=False, cache_write_prices=None):
        """Optionally include offline reference studies alongside application measurements."""
        if type(include_history) is not bool:
            raise ValueError("include_history must be boolean")
        # Exclude each query's own neighbors when estimating an adaptive policy on its evidence.
        selected = {}
        fitted_policy = self._economic_policy()
        for c, case in self._cases.items():
            cases = self._cases
            if self._fit["strategy"] == "knn" and case.embedding:
                cases = {k: v for k, v in cases.items() if k != c and
                         (case.cluster_id is None or v.cluster_id != case.cluster_id)}
            selection, reason = local_choice(self._fit, self.reference.id, fitted_policy,
                                             cases, self._rows, case.workflow, case.embedding)
            selected[c] = (self.reference.id if reason in {"insufficient_neighbors", "insufficient_local_evidence"}
                           else selection)
        overhead = ((self.policy.knn_overhead_microusd, self.policy.knn_overhead_ms)
                    if self._fit["strategy"] == "knn" else (0, 0))
        costs = dict(contextual_overhead=overhead, penalty_ms=self.policy.failure_penalty_ms,
                     setup_microusd=self.policy.setup_microusd,
                     extra_per_submission_microusd=self.policy.extra_per_submission_microusd)
        def evaluate(cases, rows, choices):
            return economics(self.reference.id, cases, rows, choices, self._served.values(),
                             deepcopy(self._accounts), projection_submissions, **costs)
        economics_report = evaluate(self._cases, self._rows, selected)
        holdout = self._holdout_evidence()
        economics_report["headline_basis"] = "calibration"
        if holdout:
            independent = evaluate(*holdout)
            independent["paired_holdout"] = independent.pop("paired_calibration")
            independent["paired_holdout"]["estimate"] = "frozen_holdout"
            independent["serving"]["counterfactual_basis"] = "holdout_workflow_means"
            independent["headline_basis"] = "holdout"
            economics_report.update(independent)
        flags = []
        if self._invalid:
            flags.append("served_identity_changed")
        for config_id, metric in self._fit["alternatives"].items():
            observed = [s for s in self._served.values() if s.config_id == config_id and not s.identity_changed]
            rate = metric.get("acceptance_rate")
            if (len(observed) >= self.policy.min_cases and rate is not None and
                    sum(s.accepted for s in observed) / len(observed) + self.policy.max_quality_loss < rate):
                flags.append("review_observed_quality:" + config_id)
        report = dict(reference=self.reference.id, plan=self.plan, policy=asdict(self.policy),
                      confidence=self.policy.confidence, max_quality_loss=self.policy.max_quality_loss,
                      evidence_sources=sorted(self._sources),
                      qualification=("exploratory" if self.policy.confidence == 0 or self._fit["strategy"] == "knn"
                                     else self._validation["status"]),
                      revalidate=flags, failure_categories=dict(Counter(
                          s.failure_category for s in self._served.values() if s.failure_category)),
                      recovery_actions=dict(Counter(a for s in self._served.values() for a in s.recovery_actions)),
                      **economics_report)
        if include_history:
            report["history"] = history_report(
                deepcopy(self._bundled_evidence), self.reference, self.catalog, self._recovery_paths)
            maintenance = self.calibration_comparison(cache_write_prices=cache_write_prices)
            if maintenance["reason"] not in {"workload_not_declared", "opt_out"}:
                report["history"]["maintenance"] = maintenance
        return format_report(report) if text else report

    def export_evidence(self):
        return dict(header=self.evidence_header(), sources=sorted(self._sources),
                    workloads=[asdict(case) for case in self._cases.values()],
                    outcomes={c: {m: asdict(o) for m, o in rows.items()} for c, rows in self._rows.items()})

    def import_evidence(self, pack, *, source):
        cases = []
        for row in pack["workloads"]:
            values = dict(row)
            if values.get("embedding") is not None:
                values["embedding"] = Embedding(**values["embedding"])
            cases.append(Workload(**values))
        observations = {(c, m): Outcome(**o) for c, row in pack["outcomes"].items() for m, o in row.items()}
        return self.add_evidence(cases, observations, header=pack["header"], source=source)

    def serving_records(self):
        """Export the current reporting window to host storage, with no implicit deletion."""
        return [asdict(s) for s in self._served.values()]

    def save_plan(self, path, *, include_serving=True):
        """Atomically replace a local plan snapshot. Use host access controls for embeddings."""
        if self._active:
            raise RuntimeError("cannot snapshot an active calibration")
        document = dict(schema=2, validation_study=self._study.snapshot(), scope=self._scope, reference=self.reference.id,
                        catalog=[json.loads(_entry(m)) for m in self.catalog.models],
                        policy=asdict(self.policy), plan=self.plan, evidence=self.export_evidence(),
                        accounts=self._accounts, recovery_paths=sorted(self._recovery_paths), invalid=sorted(self._invalid),
                        serving=self.serving_records() if include_serving else [])
        path = Path(path)
        if self.policy.adoption_mode == "best_effort":
            document["historical_prior_paused"] = self._prior_paused
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as f:
            temp = Path(f.name)
            try:
                json.dump(document, f, allow_nan=False, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)

    def load_plan(self, path):
        """Validate against today's host catalog and policy before activating a snapshot."""
        if self._active or self._served or self._cases or self._accounts:
            raise ValueError("load into a fresh optimizer")
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if (d["schema"] != 2 or d["scope"] != self._scope or d["policy"] != asdict(self.policy) or
                d["reference"] != self.reference.id or d["recovery_paths"] != sorted(self._recovery_paths) or
                d["evidence"]["header"] != self.evidence_header()):
            raise ValueError("incompatible plan schema, catalog, policy, rubric or workload scope")
        fresh = type(self)(reference=self.reference, candidates=self.catalog.models[1:],
                           policy=None if self.pretrained else self.policy, pretrained=self.pretrained,
                           rubric=self.rubric, workload_scope=self.workload_scope,
                           recovery_paths=self._recovery_paths,
                           use_bundled_evidence=self._use_bundled_evidence, workload_kind=self.workload_kind)
        for name, account in d["accounts"].items():
            label(name, "calibration run")
            for field in ("limit", "spent", "reserved"):
                integer(account[field], field)
        fresh._accounts = d["accounts"]
        fresh.import_evidence(d["evidence"], source="saved_plan")
        fresh._study.restore(fresh, d["validation_study"])
        fresh._invalid = set(d["invalid"])
        if fresh.plan != d["plan"]:
            raise ValueError("saved decisions disagree with calibration or holdout evidence")
        obs = [ServingObservation(**s) for s in d["serving"]]
        served = {s.request_id: s for s in obs}
        if len(served) != len(obs) or not set(d["invalid"]) <= self._profiles.keys():
            raise ValueError("invalid serving records")
        paused = d.get("historical_prior_paused", False)
        if type(paused) is not bool:
            raise ValueError("invalid prior state")
        self._prior_paused = paused
        self._cases, self._rows, self._fit = fresh._cases, fresh._rows, fresh._fit
        self._sources = set(d["evidence"]["sources"])
        self._study = fresh._study
        self._served, self._invalid, self._accounts = served, set(d["invalid"]), d["accounts"]
        return self.plan
