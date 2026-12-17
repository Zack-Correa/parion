"""Hybrid estimates from sanitized task neighborhoods, requested identities and host evidence."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib.resources import files
import json
import math
import re
from statistics import mean

from .profiles import integer, number
from .requirements import distance

_DIGEST = "8bcbf1809ba424fe3f1b56b2f01cb8a01f09b61ab0e6d1d5c7a250cc9fca1d80"


_PANELS_DIGEST = "cad7062747833e0eefd69580c094bfa620eaa75be1dc4ed138ca3df275e04f17"


def _read(name, digest):
    data = files("parion").joinpath("data", name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("bundled evidence checksum mismatch")
    return data


@lru_cache(maxsize=1)
def knowledge():
    return json.loads(_read("generalist-v1.json", _DIGEST))


@lru_cache(maxsize=1)
def panels():
    """Packaged single-turn maintenance panels used for scoped transfer."""
    model = json.loads(_read("utility-v1.json", _PANELS_DIGEST))
    if model["schema"] != 1:
        raise ValueError("unsupported panel schema")
    return model["panels"]


@dataclass(frozen=True)
class Signal:
    """Host-supplied estimates for this profile or an explicitly attested compatible family."""

    quality: float
    seconds: float
    output_tokens: int
    example: str = ""
    source: str = "host"
    samples: int = 1

    def __post_init__(self):
        number(self.quality, "probability of functional acceptance", 1)
        number(self.seconds, "mean elapsed seconds")
        integer(self.output_tokens, "expected total output including reasoning")
        integer(self.samples, "sample size")
        if not self.samples or self.source not in {"host", "family", "local"}:
            raise ValueError("invalid performance evidence")


@dataclass(frozen=True)
class Estimate:
    quality: float
    seconds: float | None
    cost: float
    evidence: str
    uncertainty: float
    gross: float | None = None
    net_upper: float | None = None
    input_tokens: float | None = None
    output_tokens: float | None = None
    consumption_source: str = "unavailable"


def neighborhood(req, priors):
    # Balance studies before blending local neighborhoods with a broader task prior.
    by_study = {}
    for row in priors:
        by_study.setdefault(row["study"], []).append((distance(req.vector, row["vector"]), row))
    quality, loss, times = [], [], []
    for rows in by_study.values():
        nearby = sorted(rows, key=lambda pair: pair[0])[:3]
        weights = [min(12, r["n"]) / (0.08 + d) ** 2 for d, r in nearby]

        def smooth(key):
            local = sum(w * r[key] for w, (_, r) in zip(weights, nearby)) / sum(weights)
            return 0.75 * local + 0.25 * mean(r[key] for _, r in rows)

        quality.append(smooth("quality"))
        loss.append(smooth("gross"))
        measured = [
            (w, r["seconds"]) for w, (_, r) in zip(weights, nearby) if r.get("seconds") is not None
        ]
        if measured:
            times.append(sum(w * t for w, t in measured) / sum(w for w, t in measured))
    return mean(quality), mean(loss), mean(times) if times else None


def _specialized(profile, call, req, limit, panels):
    cfg = profile.execution
    if (
        cfg.provider != "openai"
        or cfg.deployment != "gpt-5.6-luna"
        or profile.revision != cfg.deployment
        or cfg.effort_key != "reasoning.effort"
        or limit != 1600
        or call.history
        or call.native
        or call.required
        or dict(cfg.generation_parameters) not in ({}, {"max_output_tokens": limit})
    ):
        return None
    text = call.prompt.lower()
    code_context = req.language or re.search(
        r"\b(code|source|function|module|implementation|query|xpath|fixture inputs)\b", text
    )
    if not code_context:
        return None
    if re.search(r"\b(regression fixture|fixture inputs|expected[- ]value.{0,40}fixture)\b", text):
        kind = "regression"
    elif "construction" in req.axes and re.search(r"\b(fix|repair|bug|corrected|maintenance)\b", text):
        kind = "repair"
    else:
        return None
    language = {
        "javascript": "JavaScript",
        "sqlite": "SQLite",
        "python": "Python",
        "xpath": "XPath",
    }.get(req.language)
    panel = panels.get(f"{kind}/{language}", panels.get(kind))
    return panel["arms"].get(cfg.effort_value) if panel else None


def estimate(
    binding, call, req, prepared, limit, prior, *, cache, paired_reference, bank, panels, anchor_role
):
    p, cfg = binding.profile, binding.profile.execution
    n = prepared.input_tokens

    def cost(inputs, outputs, reads=0, writes=0):
        # Use the host's maximum fee in the estimate when no expected fee is known.
        ordinary = inputs - reads - writes
        return (
            ordinary * p.input_price
            + reads * (p.cache_read_price or 0)
            + writes * (binding.cache_write_price or 0)
            + outputs * p.output_price
        ) / 1e6 + prepared.extra_fee_bound

    row = _specialized(p, call, req, limit, panels)
    if row:
        ordinary, reads, writes, out = row["mean_tokens"]
        if (reads and p.cache_read_price is None) or (writes and binding.cache_write_price is None):
            return Estimate(prior[0], None, cost(n, limit), "incomplete_specialized_tariff", 1.0)
        if ordinary + reads + writes <= n and out <= limit:
            return Estimate(
                row["ok"],
                row["seconds"],
                cost(ordinary + reads + writes, out, reads, writes),
                "maintenance_cohort",
                0.0,
                row["gross_upper"] if paired_reference else None,
                row["loss_upper"] if paired_reference else None,
                ordinary + reads + writes,
                out,
                "cohort_metered_means",
            )
    # Host observations can replace transferred task-level expectations. Rank on shared
    # requirements, then shrink sampled rates toward the historical task prior.
    matches = []
    for sig, vec in binding.signals:
        d = distance(req.vector, vec) if vec else 0.0
        if vec and d > 0.48:
            continue
        relevance = (1 - d) ** 4
        weight = (
            min(100, sig.samples) * relevance * {"local": 1.0, "family": 0.3, "host": 0.65}[sig.source]
        )
        matches.append((weight, sig))
    if matches:
        best = sorted(matches, key=lambda pair: -pair[0])[:5]
        w = sum(x for x, _ in best)
        q = sum(x * s.quality for x, s in best)
        # One broad pseudo-observation, never a synthetic provider outcome.
        seconds = sum(x * s.seconds for x, s in best) / w
        output = sum(x * s.output_tokens for x, s in best) / w
        return Estimate(
            (q + prior[0]) / (w + 1),
            seconds,
            cost(n, min(limit, output), cache),
            "+".join(sorted({s.source for _, s in best})) + "_estimate",
            min(0.2, 0.10 / math.sqrt(w)),
            input_tokens=n,
            output_tokens=min(limit, output),
            consumption_source="host_input_bound_and_signal_output",
        )
    for a in bank["arms"]:
        if (
            cfg.provider != a["provider"]
            or cfg.deployment != a["model"]
            or p.revision != cfg.deployment
            or cfg.effort_key != "model_reasoning_effort"
            or cfg.effort_value != a["effort"]
            or cfg.generation_parameters
            or call.native
            or call.required
            or call.history
        ):
            continue
        d = distance(req.vector, a["vector"])
        if (
            d > 0.46
            or (a["study"] == "python" and "construction" not in req.axes)
            or (a["study"] == "structured" and "precision" not in req.axes)
        ):
            continue
        observed_input, reads, out = a["tokens"]
        if observed_input > n or out > limit:
            continue
        if reads and p.cache_read_price is None:
            return Estimate(prior[0], None, cost(n, limit), "incomplete_historical_tariff", 1.0)
        weight = a["n"] * (1 - d)
        q = (weight * a["quality"] + prior[0]) / (weight + 1)
        return Estimate(
            q,
            a["seconds"],
            cost(observed_input, out, reads),
            "requested_identity_neighborhood",
            0.025 + 0.04 / math.sqrt(a["groups"]),
            a["gross"] if paired_reference else None,
            input_tokens=observed_input,
            output_tokens=out,
            consumption_source="metered_neighborhood_means",
        )
    if (
        binding.compute_role
        and anchor_role == "full-reasoning"
        and not call.native
        and not call.required
    ):
        # Native efforts have no cross-provider ordinal meaning. Roles exist only
        # when explicitly declared by the host for this concrete configuration.
        matches = sorted(
            ((distance(req.vector, c["vector"]), i, c) for i, c in enumerate(bank["roles"])),
            key=lambda item: (item[0], item[1]),
        )
        if matches and matches[0][0] <= 0.40:
            cells = [
                (c["n"] / (0.10 + d) ** 2, c["arms"][binding.compute_role]) for d, _, c in matches[:3]
            ]
            total = sum(w for w, _ in cells)

            def pooled(key):
                nearby = sum(w * r[key] for w, r in cells) / total
                global_mean = sum(
                    c["n"] * c["arms"][binding.compute_role][key] for c in bank["roles"]
                ) / sum(c["n"] for c in bank["roles"])
                return 0.75 * nearby + 0.25 * global_mean

            return Estimate(
                pooled("q"),
                pooled("t"),
                cost(n, min(limit, pooled("out")), cache),
                "compute_role_transfer",
                0.04 + 0.05 * matches[0][0],
                pooled("gross"),
                input_tokens=n,
                output_tokens=min(limit, pooled("out")),
                consumption_source="host_input_bound_and_transferred_output",
            )
    if binding.peer_group:
        timed = binding.typical_seconds is not None
        return Estimate(
            prior[0],
            binding.typical_seconds if timed else prior[2],
            cost(n, limit, cache),
            "declared_peer_with_task_prior" if timed else "declared_peer_with_pooled_time",
            0.06,
            prior[1],
            input_tokens=n,
            output_tokens=limit,
            consumption_source="host_token_envelope",
        )
    return Estimate(prior[0], None, cost(n, limit, cache), "insufficient_configuration_evidence", 1.0)
