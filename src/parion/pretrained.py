"""Packaged evidence: measured agent workflows a clean install can calibrate on, with no measurement campaign.

The pack holds, per task, an anonymous project, a decision-model feature vector and, per measured
configuration, acceptance, inference calls, provider seconds and token counts. It holds no task text and no
prices: costs are recomputed from tokens with the host's own tariffs.
"""

from __future__ import annotations

import gzip
import json
from functools import lru_cache

from .contextual import ContextualEvidence, Embedding, Observation, PairedCase
from .general_evidence import _read
from .profiles import InferenceConfig

PACK = "agentic-coding-v1.json.gz"
_DIGEST = "3f526106d8f54b3e047f70908517b1ff735e51cf1e7f590b5bbf9ecd85122d08"


@lru_cache(maxsize=1)
def _pack():
    data = json.loads(gzip.decompress(_read(PACK, _DIGEST)))
    if data.get("schema") != 1:
        raise ValueError("unsupported evidence pack schema")
    return data


def pack_info():
    """What the packaged evidence covers: description, feature space and measured configurations."""
    data = _pack()
    return {
        "id": data["id"],
        "description": data["description"],
        "space": data["space"],
        "tasks": len(data["cases"]),
        "projects": len({c["project"] for c in data["cases"]}),
        "configurations": {k: InferenceConfig(**v) for k, v in data["configurations"].items()},
        "notes": data["notes"],
    }


def _identity_key(identity):
    return identity.deployment, identity.effort_key, identity.effort_value, identity.generation_parameters


def packaged_evidence(deployments, reference, **options):
    """Packaged evidence for your catalog: measured configurations matched to your deployments by exact
    identity (deployment, native effort, generation parameters), renamed to your profile IDs and repriced
    with your tariffs. Deployments without a measured identity get no packaged evidence."""
    data = _pack()
    measured = {k: InferenceConfig(**v) for k, v in data["configurations"].items()}
    by_identity = {_identity_key(v): k for k, v in measured.items()}
    mapping = {}
    for deployment in deployments:
        execution = deployment.profile.execution
        config = None if execution is None else by_identity.get(_identity_key(execution))
        if config is None:
            continue
        if config in mapping:
            raise ValueError(f"two deployments match the measured configuration {config}")
        mapping[config] = deployment.profile.id
    reference_config = next((k for k, v in mapping.items() if v == reference), None)
    if reference_config is None:
        raise ValueError(f"the reference {reference!r} matches no configuration in the packaged evidence")
    cases = [
        PairedCase(c["id"], c["project"], None, {
            k: Observation(o["accepted"], None, o["seconds"], o["calls"], output_tokens=o["output_tokens"],
                           input_tokens=o["input_tokens"], cache_read_tokens=o["cache_read_tokens"],
                           cache_write_tokens=o["cache_write_tokens"])
            for k, o in c["outcomes"].items()})
        for c in data["cases"]
    ]
    vectors = {c["id"]: Embedding(data["space"], tuple(c["vector"])) for c in data["cases"]}
    evidence = ContextualEvidence(cases, reference_config, vectors, identities=measured, **options).rename(mapping)
    tariffs = {d.profile.id: d for d in deployments if d.profile.id in mapping.values()}
    return evidence.reprice(tariffs)
