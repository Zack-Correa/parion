"""Frozen maintenance observations for local calibration planning and tariff scenarios."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
import gzip
import json

from .flows import _quality_upper
from .knowledge import _read
from .optimization_policy import _improves, _winner
from .profiles import integer

_DIGEST = "38531d6137d5babeff0aa432ca1ff1a0ea938c13f075117d8181d6c9f0d03483"
_POPULATIONS = {"software_maintenance": "development", "maintenance_repair": "maintenance_repair",
                "regression_fixture": "regression_fixture"}
_ARMS = ("high", "medium", "low")


@lru_cache(maxsize=1)
def _resource():
    raw = _read("maintenance-v1.json.gz", _DIGEST)
    study = json.loads(gzip.decompress(raw))
    if (study["schema"] != 1 or study["role"] != "calibration_planning" or
            study["qualification"]["execution_approved"] is not False):
        raise ValueError("unsupported maintenance resource")
    return study


def maintenance_evidence():
    """Return a fresh copy of the native study, with partition and measurement definitions."""
    return deepcopy(_resource())


def _write_rate(prices, profile):
    return prices.get(profile.id) if isinstance(prices, Mapping) else prices


def _bill(tokens, profiles, write_prices):
    amount = 0
    priced = True
    for arm, (ordinary, read, write, generated, _) in tokens.items():
        profile = profiles.get(arm)
        rates = ((profile.input_price, profile.cache_read_price, _write_rate(write_prices, profile),
                  profile.output_price) if profile else (None,) * 4)
        # Reasoning is already included in generated output.
        for count, rate in zip((ordinary, read, write, generated), rates):
            if count and rate is None:
                priced = False
            else:
                amount += count * (rate or 0)
    return amount / 1_000_000, priced


def _comparison(row, profiles, write_prices):
    cost, priced = _bill(row["metered_tokens"], profiles, write_prices)
    failed, failed_priced = _bill(row["metered_failed_tokens"], profiles, write_prices)
    complete = priced and row["missing"] == 0
    return dict(submitted=row["n"], accepted=row["accepted"], losses=row["losses"], gains=row["gains"],
                missing_receipts=row["missing"], selected=deepcopy(row["selected"]), effort_echoes=row["effort_echoes"],
                p95_seconds=row["p95_s"], failure_penalized_p95_seconds=row["penalized_p95_s"],
                reconstructed_total_microusd=cost if complete else None,
                known_components_lower_microusd=cost, upper_microusd=cost if complete else None,
                reconstructed_per_accept_microusd=cost/row["accepted"] if complete and row["accepted"] else None,
                metered_failures_microusd=failed if failed_priced else None)


def _profiles(optimizer, method):
    scopes = defaultdict(list)
    reference = optimizer.reference
    cfg = reference.execution
    if (cfg is None or cfg.provider != "openai" or cfg.effort_value != "high" or cfg.effort_key != method["effort_key"] or
            cfg.deployment != method["requested_model"] or reference.revision != cfg.deployment or
            dict(cfg.generation_parameters) != {"max_output_tokens": method["output_limit_including_reasoning"]}):
        return {}
    for profile in optimizer.catalog.models:
        other = profile.execution
        if (profile.id in optimizer._recovery_paths or other is None or profile.revision != reference.revision or
                (other.provider, other.deployment, other.effort_key, other.generation_parameters) !=
                (cfg.provider, cfg.deployment, cfg.effort_key, cfg.generation_parameters)):
            continue
        if other.effort_value in _ARMS:
            scopes[other.effort_value].append(profile)
    return {arm: values[0] for arm, values in scopes.items() if len(values) == 1}


def _nominate(optimizer, rows, profiles, comparisons):
    """Use the SDK's fixed objective and gain comparison to nominate a local calibration pair."""
    policy = optimizer.policy
    # More elaborate contracts require application data. The projection contains fixed-arm
    # usage and paired family statistics, without serving envelopes or priced recoveries.
    if (policy.require_workflow_quality or
            policy.max_latency_ms is not None or policy.setup_microusd or policy.extra_per_submission_microusd
            or policy.objective == "envelope" or (policy.objective == "latency" and policy.failure_penalty_ms != 95_000)):
        return None, "local_contract_evidence_required"
    metrics = {}
    for arm in profiles:
        row = rows[arm]
        comparison = comparisons[arm]
        upper = 0.0
        if arm != "high":
            if policy.confidence:
                upper = _quality_upper(row["families_with_loss"], row["families_all_gain"], row["families"],
                                       policy.confidence, max(1, len(profiles) - 1))
            else:
                upper = (row["losses"] - row["gains"]) / row["n"]
        comparison["upper_paired_loss_for_planning"] = upper
        cpa = comparison["reconstructed_per_accept_microusd"]
        value = cpa
        if policy.objective == "cost" and cpa is not None:
            value = comparison["reconstructed_total_microusd"] / row["n"]
        elif policy.objective == "reasoning_tokens":
            value = sum(v[4] for v in row["metered_tokens"].values()) / row["n"]
        elif policy.objective == "latency":
            value = row["penalized_mean_ms"]
        supported = (row["n"] >= policy.min_cases and
                     (not policy.confidence or row["families"] >= policy.min_cases))
        eligible = supported and upper <= policy.max_quality_loss and value is not None
        metrics[arm] = dict(objective_value=value, amortized_cost_per_accept_microusd=cpa, eligible=eligible)
    for arm, metric in metrics.items():
        if arm != "high":
            metric["eligible"] = _improves(metric, metrics["high"], policy.min_relative_gain)
    winner = _winner(metrics, "high", "high")
    if winner == "high":
        return None, "no_supported_economic_gain_under_planning_constraints"
    return (profiles["high"].id, profiles[winner].id), "compare_locally_before_adoption"


def calibration_comparison(optimizer, *, cache_write_prices=None, population=None):
    """Scope an offline tariff scenario. Only development data can nominate calibration candidates."""
    if cache_write_prices is not None:
        rates = cache_write_prices.values() if isinstance(cache_write_prices, Mapping) else (cache_write_prices,)
        for value in rates:
            integer(value, "cache write rate per million tokens")
    result = dict(role="calibration_planning", execution_authorized=False, calibration_pair=None,
                  primary_baseline="high", comparisons={})
    if not optimizer._use_bundled_evidence:
        return dict(result, reason="opt_out")
    planning = _POPULATIONS.get(optimizer.workload_kind)
    if not planning:
        return dict(result, reason="workload_not_declared")
    try:
        study = _resource()
    except (OSError, ValueError, KeyError, TypeError, EOFError):
        return dict(result, reason="bundled_resource_rejected")
    profiles = _profiles(optimizer, study["method"])
    if profiles.get("high") is not optimizer.reference:
        return dict(result, reason="reference_request_description_mismatch")
    selected = planning if population is None else population
    if not isinstance(selected, str) or selected not in study["panels"]:
        raise ValueError("unknown maintenance population")
    rows = study["panels"][selected]
    comparisons = {name: _comparison(row, profiles, cache_write_prices) for name, row in rows.items()}
    high = comparisons["high"]["reconstructed_per_accept_microusd"]
    for item in comparisons.values():
        candidate = item["reconstructed_per_accept_microusd"]
        item["relative_saving_vs_high"] = (1 - candidate/high) if high and candidate is not None else None
    result.update(population=selected, requested_model=study["method"]["requested_model"],
                  identity_level="requested_name_only", source_schema=1, source_sha256=_DIGEST,
                  profiles={k:v.id for k,v in profiles.items()}, comparisons=comparisons)
    if selected != planning:
        return dict(result, reason="descriptive_population_only")
    if (optimizer._cases or optimizer._served or optimizer._active or optimizer._study.frozen is not None or
            optimizer._invalid or optimizer._accounts or optimizer._prior_paused or optimizer._recovery_paths):
        return dict(result, reason="application_evidence_takes_precedence")
    match, reason = _nominate(optimizer, rows, profiles, comparisons)
    return dict(result, calibration_pair=match, reason=reason)
