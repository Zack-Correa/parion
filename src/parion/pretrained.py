"""Evidence packs: measured workflows an engine can calibrate on, with no measurement campaign of its own.

A pack holds, per task, a cluster (an anonymous project or a task template), optionally a decision-model
feature vector and, per measured configuration, acceptance, inference calls, provider seconds and token
counts. It holds no prices: costs are recomputed from tokens with the host's own tariffs.

Parion ships several versioned packs (``available_packs``), each for one kind of work; ``read_pack`` loads
others, such as packs you measure yourself. Packs marked experimental are never loaded unless asked for.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

from .contextual import ContextualEvidence, Embedding, Observation, PairedCase
from .general_evidence import _read
from .profiles import InferenceConfig


@dataclass(frozen=True)
class _Packaged:
    file: str
    digest: str
    status: str            # "stable" or "experimental"
    tools: bool | None     # the calls the pack describes: with tools, without, or either (None)
    multi_turn: bool | None


# Every packaged pack, pinned by digest. Versions are part of the ID: a pack is never changed in place.
PACKAGED = MappingProxyType({
    "agentic-coding-v1": _Packaged(
        "agentic-coding-v1.json.gz", "3f526106d8f54b3e047f70908517b1ff735e51cf1e7f590b5bbf9ecd85122d08",
        "stable", True, None),
    "single-turn-verifiable-v1": _Packaged(
        "single-turn-verifiable-v1.json.gz", "dfa93a20b9723f9f64ff845c65b1bc15f484972a99ab7cbee65f6d0c36b58998",
        "stable", False, False),
    "agentic-workflows-v1": _Packaged(
        "agentic-workflows-v1.json.gz", "0b50dee673eae6f744d469bb23268cee39e5bc075757d3094b0f486cede04cfa",
        "experimental", True, None),
    "open-ended-judged-v1": _Packaged(
        "open-ended-judged-v1.json.gz", "161f92e480f188a5fe3fb40871fa0073c3ac2ce1dba4e65143422cc132a12132",
        "experimental", False, False),
})
DEFAULT_PACK = "agentic-coding-v1"
PACK = PACKAGED[DEFAULT_PACK].file          # 0.3.0 names, kept for compatibility
_DIGEST = PACKAGED[DEFAULT_PACK].digest
NO_FEATURES = "parion-no-features-v1"   # the space of packs without vectors: only global policies can use them
_OUTCOME_FIELDS = ("accepted", "seconds", "calls", "output_tokens", "input_tokens", "cache_read_tokens",
                   "cache_write_tokens")
_STATUSES = ("stable", "experimental")


@lru_cache(maxsize=None)
def _load_packaged(pack_id):
    spec = PACKAGED[pack_id]
    data = _validated(json.loads(gzip.decompress(_read(spec.file, spec.digest))))
    if data["id"] != pack_id:
        raise ValueError(f"packaged file {spec.file} holds pack {data['id']!r}, not {pack_id!r}")
    return data


def _packaged():
    return _load_packaged(DEFAULT_PACK)


def _validated(data):
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise ValueError("unsupported evidence pack schema")
    for key in ("id", "configurations", "cases"):
        if key not in data:
            raise ValueError(f"evidence pack has no {key!r}")
    configs = data["configurations"]
    if not isinstance(configs, dict) or not configs:
        raise ValueError("evidence pack lists no configurations")
    for name, identity in configs.items():
        _config(identity)
    if data.get("status", "stable") not in _STATUSES:
        raise ValueError(f"unknown pack status {data.get('status')!r}")
    applies = data.get("applies_to")
    if applies is not None and (not isinstance(applies, dict) or set(applies) - {"tools", "multi_turn"}
                                or any(v not in (True, False, None) for v in applies.values())):
        raise ValueError("'applies_to' maps 'tools' and 'multi_turn' to true, false or null")
    has_space = data.get("space") is not None
    for case in data["cases"]:
        where = case.get("id", "?")
        if not isinstance(case.get("project"), str):
            raise ValueError(f"{where}: case has no cluster ('project')")
        if has_space and not isinstance(case.get("vector"), list):
            raise ValueError(f"{where}: the pack declares a feature space but the case has no vector")
        for name, outcome in case.get("outcomes", {}).items():
            if name not in configs:
                raise ValueError(f"{where}: outcome for unknown configuration {name!r}")
            missing = [f for f in _OUTCOME_FIELDS if f not in outcome]
            if missing:
                raise ValueError(f"{where}/{name}: outcome missing {', '.join(missing)}")
    return data


def _config(identity):
    identity = dict(identity)
    if "generation_parameters" in identity:
        identity["generation_parameters"] = tuple(tuple(p) for p in identity["generation_parameters"])
    return InferenceConfig(**identity)


def read_pack(source):
    """Load and check an evidence pack: a packaged pack ID, a path (``.json`` or ``.json.gz``) or a dict."""
    if isinstance(source, dict):
        return _validated(source)
    if isinstance(source, str) and source in PACKAGED:
        return _load_packaged(source)
    raw = Path(source).read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return _validated(json.loads(raw))


def _data(pack):
    return _packaged() if pack is None else read_pack(pack)


def _status(data):
    spec = PACKAGED.get(data["id"])
    return spec.status if spec is not None and _load_packaged(data["id"]) is data else data.get("status", "stable")


def _applies(data):
    spec = PACKAGED.get(data["id"])
    if spec is not None and _load_packaged(data["id"]) is data:
        return {"tools": spec.tools, "multi_turn": spec.multi_turn}
    applies = data.get("applies_to") or {}
    return {"tools": applies.get("tools"), "multi_turn": applies.get("multi_turn")}


def pack_info(pack=None):
    """What a pack covers (the default packaged one when ``pack`` is None): description, status, the calls it
    describes, feature space, configurations and how much of the pack each configuration was measured on."""
    data = _data(pack)
    cases = data["cases"]
    return {
        "id": data["id"],
        "status": _status(data),
        "applies_to": _applies(data),
        "description": data.get("description", ""),
        "space": data.get("space"),
        "tasks": len(cases),
        "projects": len({c["project"] for c in cases}),
        "configurations": {k: _config(v) for k, v in data["configurations"].items()},
        "coverage": {k: sum(k in c["outcomes"] for c in cases) / len(cases) for k in data["configurations"]},
        "default_references": dict(data.get("default_references", {})),
        "notes": data.get("notes", ""),
    }


def available_packs(*, experimental=False):
    """The packaged packs, by ID: stable ones, and experimental ones too when asked for."""
    return {k: pack_info(k) for k, v in PACKAGED.items() if experimental or v.status == "stable"}


def _identity_key(identity):
    return identity.deployment, identity.effort_key, identity.effort_value, identity.generation_parameters


@dataclass(frozen=True)
class PackMatch:
    """How a pack covers a catalog: which deployments it measured, on how many tasks, and what it leaves out.

    ``configurations`` maps the pack's configuration names to your profile IDs (the ones the evidence keeps).
    ``sparse`` lists matched profiles left out because keeping them would pair fewer observations (they were
    measured on too few of the pack's tasks); ``unmatched`` lists profiles the pack never measured."""

    pack: str
    status: str
    applies_to: dict
    reference_matched: bool
    configurations: dict
    sparse: tuple
    unmatched: tuple
    tasks: int
    clusters: int

    @property
    def usable(self):
        """The pack can calibrate this catalog: the reference is measured, with at least one alternative."""
        return self.reference_matched and len(self.configurations) >= 2 and self.clusters >= 4


def _equivalences(equivalences):
    from .portability import Equivalence
    out = {}
    for e in equivalences or ():
        if not isinstance(e, Equivalence):
            raise ValueError("equivalences must be Equivalence values (see parion.portability)")
        if e.profile_id in out:
            raise ValueError(f"two equivalences for {e.profile_id}")
        out[e.profile_id] = e
    return out


def _match(data, deployments, reference, equivalences=()):
    """Measured identities, measured name -> profile ID, unmatched profile IDs, and measured name -> the
    Equivalence that matched it (only for deployments that do not match exactly)."""
    measured = {k: _config(v) for k, v in data["configurations"].items()}
    by_identity = {}
    for name, identity in measured.items():
        if _identity_key(identity) in by_identity:
            raise ValueError(f"the pack measures the same identity twice: {by_identity[_identity_key(identity)]}, {name}")
        by_identity[_identity_key(identity)] = name
    declared = _equivalences(equivalences)
    mapping, unmatched, ported = {}, [], {}
    for deployment in deployments:
        execution = deployment.profile.execution
        config = by_identity.get(_identity_key(execution))
        if config is None and deployment.profile.id in declared:
            e = declared[deployment.profile.id]
            if _identity_key(e.native) != _identity_key(execution):
                raise ValueError(f"{deployment.profile.id}: the equivalence was checked for another native identity")
            config = by_identity.get(_identity_key(e.measured))
            if config is not None:
                ported[config] = e
        if config is None:
            unmatched.append(deployment.profile.id)
            continue
        if config in mapping:
            raise ValueError(f"two deployments match measured configuration {config}")
        mapping[config] = deployment.profile.id
    return measured, mapping, tuple(unmatched), ported


def _paired_population(cases, names, reference, required=()):
    """The configurations to keep and the tasks measured on all of them.

    A configuration measured on only part of the pack (for example, added to the measurement campaign later)
    would otherwise be compared to the reference on a different population than the others. Every kept
    configuration is measured on every kept task: configurations are dropped, one at a time and only while it
    increases the number of paired observations (tasks x configurations); ``required`` ones are never dropped.
    The choice never looks at outcomes, only at which pairs were measured."""
    order = sorted(names)
    bit = {k: 1 << i for i, k in enumerate(order)}
    masks = [sum(bit[k] for k in c["outcomes"] if k in bit) for c in cases]

    def size(keep):
        return sum(m & keep == keep for m in masks)

    keep = sum(bit.values())
    while True:
        here = size(keep) * bin(keep).count("1")
        best = None
        for k in order:
            if k == reference or k in required or not keep & bit[k]:
                continue
            trial = keep & ~bit[k]
            value = size(trial) * bin(trial).count("1")
            if value > here and (best is None or value > best[0]):
                best = (value, trial)
        if best is None:
            break
        keep = best[1]
    kept = {k for k in order if keep & bit[k]}
    return kept, [c for c, m in zip(cases, masks) if m & keep == keep]


def _required(mapping, keep):
    keep = set(keep or ())
    unknown = keep - set(mapping.values())
    if unknown:
        raise ValueError(f"cannot keep {sorted(unknown)}: not measured in this pack")
    return {k for k, v in mapping.items() if v in keep}


def match_pack(deployments, reference, pack=None, *, keep=(), equivalences=()):
    """How ``pack`` (the default packaged one when None) covers your catalog, without building evidence.
    ``keep`` lists profile IDs whose evidence must be kept even if that pairs fewer tasks; ``equivalences``
    lists demonstrated ``parion.portability.Equivalence`` values for deployments reached another way."""
    data = _data(pack)
    _, mapping, unmatched, _ = _match(data, tuple(deployments), reference, equivalences)
    reference_config = next((k for k, v in mapping.items() if v == reference), None)
    if reference_config is None:
        kept, cases = set(mapping), []
    else:
        kept, cases = _paired_population([c for c in data["cases"] if reference_config in c["outcomes"]],
                                         set(mapping), reference_config, _required(mapping, keep))
    return PackMatch(
        pack=data["id"], status=_status(data), applies_to=_applies(data),
        reference_matched=reference_config is not None,
        configurations={k: mapping[k] for k in sorted(kept)},
        sparse=tuple(sorted(mapping[k] for k in set(mapping) - kept)), unmatched=unmatched,
        tasks=len(cases), clusters=len({c["project"] for c in cases}))


def compatible_packs(deployments, reference, *, experimental=False, keep=(), equivalences=()):
    """Every packaged pack that can calibrate your catalog against ``reference``, by ID (see ``PackMatch``)."""
    deployments = tuple(deployments)
    out = {}
    for pack_id, spec in PACKAGED.items():
        if spec.status == "experimental" and not experimental:
            continue
        try:
            found = match_pack(deployments, reference, pack_id, keep=keep, equivalences=equivalences)
        except ValueError:   # a profile to keep that this pack never measured
            continue
        if found.usable:
            out[pack_id] = found
    return out


def packaged_evidence(deployments, reference, *, pack=None, vectors=None, keep=(), equivalences=(), **options):
    """Evidence for your catalog from a pack (the default packaged one when ``pack`` is None).

    ``pack`` is a packaged pack ID (``available_packs``), a path or a dict (``read_pack``). Measured
    configurations are matched to your deployments by exact identity (deployment, native effort, generation
    parameters), renamed to your profile IDs and repriced with your tariffs; deployments without a measured
    identity get no evidence. When some matched configurations were measured on only part of the pack, the
    evidence keeps the largest paired population (``match_pack`` reports what it leaves out); ``keep`` lists
    profile IDs that must stay, at the price of fewer paired tasks. ``vectors``
    (case ID to ``Embedding``) supplies features for a pack that has none, or replaces the pack's own, e.g.
    after encoding the pack's task texts with your decision model. A pack with no features at all supports
    only the reference and one global rule. ``equivalences`` (``parion.portability.Equivalence``) let a deployment
    that sends another native identity use a measured configuration's evidence, once a probe check demonstrated
    the equivalence; its measured seconds are rescaled by the probes unless the host accepted them unchanged."""
    data = _data(pack)
    deployments = tuple(deployments)
    measured, mapping, _, ported = _match(data, deployments, reference, equivalences)
    reference_config = next((k for k, v in mapping.items() if v == reference), None)
    if reference_config is None:
        raise ValueError(f"the reference {reference!r} matches no configuration in the evidence pack")
    kept, population = _paired_population([c for c in data["cases"] if reference_config in c["outcomes"]],
                                          set(mapping), reference_config, _required(mapping, keep))
    mapping = {k: v for k, v in mapping.items() if k in kept}
    factor = {k: e.seconds_factor for k, e in ported.items()}
    measured = {k: (ported[k].native if k in ported else v) for k, v in measured.items()}
    cases = [
        PairedCase(c["id"], c["project"], c.get("text"), {
            k: Observation(o["accepted"], None, o["seconds"] * factor.get(k, 1.0), o["calls"], output_tokens=o["output_tokens"],
                           input_tokens=o["input_tokens"], cache_read_tokens=o["cache_read_tokens"],
                           cache_write_tokens=o["cache_write_tokens"])
            for k, o in c["outcomes"].items() if k in kept})
        for c in population
    ]
    if vectors is not None:
        vectors = dict(vectors)
        missing = [c.case_id for c in cases if c.case_id not in vectors]
        if missing:
            raise ValueError(f"no vector for {len(missing)} cases, e.g. {missing[0]}")
    elif data.get("space") is not None:
        vectors = {c["id"]: Embedding(data["space"], tuple(c["vector"])) for c in population}
    else:
        vectors = {c.case_id: Embedding(NO_FEATURES, (1.0,)) for c in cases}
    evidence = ContextualEvidence(cases, reference_config, vectors, identities=measured, **options).rename(mapping)
    tariffs = {d.profile.id: d for d in deployments if d.profile.id in mapping.values()}
    return evidence.reprice(tariffs)
