"""Read-only, informational evidence distributed with Parion."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from importlib import resources

_DIGEST = "f654450fc5bb2112d80ac7ae3b70d24a0c1f0b92a4843f9a5b2c7fe0749516aa"


@lru_cache(maxsize=1)
def _manifest():
    raw = resources.files("parion").joinpath("data", "base-evidence-v1.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        raise ValueError("digest_mismatch")
    pack = json.loads(raw)
    if (type(pack["schema"]) is not int or pack["schema"] != 1 or
            pack["version"] != "1" or pack["classification"] != "exploratory" or
            pack["qualification"] != "informational_only" or pack["revision_attested"] is not False):
        raise ValueError("unsupported_manifest")
    seen_scopes = set()
    for study in pack["studies"]:
        scope = (study["scope"], study["rubric"])
        if scope in seen_scopes:
            raise ValueError("duplicate_study")
        seen_scopes.add(scope)
        cells = set()
        for cell in study["cells"]:
            key = (cell["model"], cell["effort"], cell["split"])
            if key in cells or key[2] not in ("calibration", "holdout"):
                raise ValueError("invalid_study_cell")
            cells.add(key)
            for field in ("submitted", "accepted", "known_usage", "input_tokens",
                          "output_tokens", "cached_input_tokens", "reasoning_output_tokens", "p95_ms"):
                if type(cell[field]) is not int or cell[field] < 0:
                    raise ValueError("invalid_measurement")
            if (cell["accepted"] > cell["submitted"] or cell["known_usage"] > cell["submitted"] or
                    cell["cached_input_tokens"] > cell["input_tokens"] or
                    cell["reasoning_output_tokens"] > cell["output_tokens"]):
                raise ValueError("inconsistent_measurement")
    return pack


def inspect_catalog(catalog, reference, rubric, scope, recovery_paths, *, enabled):
    """Match requested execution settings. Never create outcomes from aggregate cells."""
    diagnostic = dict(version=None, status="disabled", reason="opt_out", study=None,
                      compatible_requests=[], historical_recommendation=None, measurements=[])
    if not enabled:
        return diagnostic
    try:
        pack = _manifest()
    except (OSError, KeyError, ValueError, TypeError):
        return dict(diagnostic, status="invalid", reason="bundled_resource_rejected")

    diagnostic["version"] = pack["version"]
    study = next((s for s in pack["studies"] if s["rubric"] == rubric and s["scope"] == scope), None)
    if study is None:
        return dict(diagnostic, status="incompatible", reason="scope_or_rubric_mismatch")

    available = {(c["model"], c["effort"]) for c in study["cells"]}
    matches = {}
    for profile in catalog.models:
        cfg = profile.execution
        if (profile.id in recovery_paths or cfg is None or cfg.provider != study["provider"] or
                cfg.effort_key != study["effort_key"] or cfg.generation_parameters or
                profile.revision != cfg.deployment):
            continue
        setting = (cfg.deployment, cfg.effort_value)
        if setting in available:
            matches.setdefault(setting, []).append(profile.id)
    diagnostic.update(study=study["id"], compatible_requests=sorted(
        profile_id for ids in matches.values() for profile_id in ids))
    if not matches:
        return dict(diagnostic, status="incompatible", reason="execution_identity_mismatch")
    diagnostic.update(status="informational", reason="backend_revision_unattested", measurements=[
        c for c in study["cells"] if (c["model"], c["effort"]) in matches])
    candidates = matches.get(tuple(study["historical_choice"]), [])
    if reference.id in matches.get(tuple(study["reference"]), []) and len(candidates) == 1:
        diagnostic["historical_recommendation"] = candidates[0]
    return diagnostic
