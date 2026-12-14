"""Offline empirical priors and access to the deidentified research panel."""
from __future__ import annotations

import gzip
import hashlib
import json
from copy import deepcopy
from functools import lru_cache
from importlib.resources import files

_INDEX_DIGEST = "8302242062df83dea44283c12bcd5c4f3c326a3183b594ddf887f9e5c9a22da5"
_WORKLOADS = {
    "python_patch": ("personal-codex", "private-real-code-token-units-v1", "historical-upstream-tests-v1"),
    "exact_json": ("codex-chatgpt", "synthetic-six-flows-v1", "exact-json-v1"),
}


def _read(name, digest):
    data = files("parion").joinpath("data", name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("bundled knowledge checksum mismatch")
    return data


@lru_cache(maxsize=1)
def _index():
    index = json.loads(_read("knowledge-v2.json", _INDEX_DIGEST))
    if index["schema"] != 2:
        raise ValueError("unsupported knowledge schema")
    return index


def historical_studies():
    """Return study-level coverage, counts and classifier accuracy by measured axis."""
    return deepcopy(_index()["studies"])


def historical_observations():
    """Decode a fresh copy of the research panel. Never called during selection."""
    data = _read("observations-v2.json.gz", _index()["archive_sha256"])
    return json.loads(gzip.decompress(data))


def _value(cell, profile, policy):
    if policy.objective == "latency":
        return cell["p95_ms"]
    if policy.objective == "reasoning_tokens":
        return cell["reasoning"] / cell["accepted"]
    return _tariff_value(cell, profile)


def _tariff_value(cell, profile):
    if not cell["accepted"] or None in (profile.input_price, profile.output_price):
        return None
    if cell["cached"] and profile.cache_read_price is None:
        return None
    weighted_tokens = ((cell["input"] - cell["cached"]) * profile.input_price +
                       cell["cached"] * (profile.cache_read_price or 0) +
                       cell["output"] * profile.output_price)
    # Rates are per million tokens. Keep the RC1 scale in decision arithmetic.
    return weighted_tokens / cell["accepted"]


def _low_profiles(catalog, provider, cfg, recovery_paths):
    return [m for m in catalog.models if m.id not in recovery_paths and m.execution and
                  m.execution.provider == provider and m.execution.deployment == cfg.deployment and
                  m.revision == cfg.deployment and m.execution.effort_key == cfg.effort_key and
                  m.execution.effort_value == "low" and not m.execution.generation_parameters]


def empirical_prior(catalog, reference, policy, rubric, scope, kind, recovery_paths):
    """Evaluate only requested configurations represented in the recorded registration pairs."""
    exact = next((k for k, (_, s, r) in _WORKLOADS.items() if (s, r) == (scope, rubric)), None)
    kind = kind or exact
    status = dict(schema=2, workload=kind, applicability="none", recommendation=None,
                  reason="unsupported_workload", revision_attested=False)
    if kind not in _WORKLOADS or (exact is not None and exact != kind):
        return status
    provider = _WORKLOADS[kind][0]
    cfg = reference.execution
    if (cfg is None or cfg.provider != provider or cfg.effort_key != "model_reasoning_effort" or
            cfg.effort_value != "high" or cfg.generation_parameters or reference.revision != cfg.deployment):
        return dict(status, reason="reference_identity_mismatch")
    try:
        prior = next((p for p in _index()["priors"] if p["workload"] == kind and
                      p["model"] == cfg.deployment), None)
    except (OSError, ValueError, KeyError, TypeError):
        return dict(status, reason="bundled_resource_rejected")
    if prior is None:
        return dict(status, reason="unknown_requested_model")
    status.update(study=prior["study"], applicability="exact_request_description" if exact else
                  "host_declared_workload_similarity", cases=prior["cases"], losses=prior["losses"],
                  gains=prior["gains"], project_or_template_groups=prior["project_or_template_groups"],
                  objective=policy.objective, evidence_role="empirical_prior", partition="calibration")
    candidates = _low_profiles(catalog, provider, cfg, recovery_paths)
    if len(candidates) != 1:
        return dict(status, reason="missing_or_ambiguous_candidate")
    if prior["cases"] < policy.min_cases:
        return dict(status, reason="insufficient_pairs")
    if prior["losses"] or prior["low"]["accepted"] != prior["cases"]:
        return dict(status, reason="observed_quality_loss")
    if (policy.require_workflow_quality or policy.max_latency_ms is not None or
            policy.extra_per_submission_microusd or policy.setup_microusd):
        return dict(status, reason="local_economic_or_quality_evidence_required")
    if kind == "exact_json":
        return dict(status, reason="historical_reference_retained")
    new = _value(prior["low"], candidates[0], policy)
    old = _value(prior["high"], reference, policy)
    if new is None or not old:
        return dict(status, reason="unknown_objective_economics")
    gain = (old - new) / old
    if gain <= 0 or gain < policy.min_relative_gain:
        return dict(status, reason="insufficient_objective_gain", observed_relative_gain=gain)
    return dict(status, recommendation=candidates[0].id, observed_relative_gain=gain,
                max_observed_input=prior["low"]["max_input"], max_observed_output=prior["low"]["max_output"],
                reason="paired_registration_gain_unverified_locally")


def _local_report():
    """Read an optional local installation resource only on an explicit report request."""
    root = files("parion").joinpath("data")
    manifest = root.joinpath("local-report-v1.sha256")
    payload = root.joinpath("local-report-v1.json")
    try:
        if not manifest.is_file() and not payload.is_file():
            return {"status": "absent"}
        digest = manifest.read_text(encoding="ascii").strip()
        pack = json.loads(_read("local-report-v1.json", digest))
        if (type(pack["schema"]) is not int or pack["schema"] != 1 or
                pack["classification"] != "private" or pack["role"] != "report_only" or
                not isinstance(pack["sections"], dict) or not isinstance(pack["summary"], list) or
                not all(isinstance(line, str) for line in pack["summary"])):
            raise ValueError("unsupported report resource")
        return {"status": "available", "sha256": digest, "catalog": pack}
    except (OSError, KeyError, ValueError, TypeError):
        return {"status": "invalid", "reason": "local_report_rejected"}


def history_report(diagnostic, reference, catalog, recovery_paths):
    """Look up registration facts without adding application outcomes or projections."""
    prior = diagnostic["empirical_prior"]
    result = {"catalog_match": diagnostic, "registration": None}
    if diagnostic["status"] == "disabled":
        return dict(result, local_report={"status": "disabled"})
    result["local_report"] = _local_report()
    if "study" not in prior:
        return result
    cfg = reference.execution
    try:
        pair = next(p for p in _index()["priors"]
                    if (p["study"], p["model"]) == (prior["study"], cfg.deployment))
    except (OSError, ValueError, TypeError, KeyError, StopIteration):
        return dict(result, registration_error="bundled_resource_rejected")
    low = _low_profiles(catalog, cfg.provider, cfg, recovery_paths)
    cells = {}
    for arm, profile in (("high", reference), ("low", low[0] if len(low) == 1 else None)):
        cell = pair[arm]
        price = _tariff_value(cell, profile) if profile else None
        cells[arm] = dict(cell, host_profile=profile.id if profile else None,
                          estimated_microusd_per_accept=None if price is None else price / 1_000_000)
    result["registration"] = dict(
        study=pair["study"], requested_model=pair["model"], partition="calibration",
        cases=pair["cases"], groups=pair["project_or_template_groups"], losses=pair["losses"],
        gains=pair["gains"], applicability=prior["applicability"], revision_attested=False,
        source_sha256=_INDEX_DIGEST, arms=cells)
    return result
