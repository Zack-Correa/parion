"""Portable evidence: using a pack measured through one transport for a deployment reached through another.

Evidence is matched to deployments by exact identity: deployment (model), native effort key and value, and
generation parameters. A pack measured through a chat-completions endpoint with ``reasoning_effort=low`` does not
match a host that calls the provider's native API with its own effort field, even for the same model, because
nothing proves that the two settings mean the same thing: the endpoint translates the effort, may pin another
revision, and adds its own latency.

This module lets a host demonstrate equivalence instead of assuming it. An identity has separate parts, checked
separately:

- **model and revision**: the deployment names must be identical; a different name is never treated as the
  same model, however similar. A host revision pin (``ModelProfile.revision``) that differs from the deployment
  name is reported and must be confirmed by the probes;
- **generation parameters**: must be identical; nothing demonstrates that a different temperature or output
  format behaves alike;
- **effort semantics**: the native effort the host sends and the measured one may use different keys and
  values; they are equivalent only if the probes show the same output-token behaviour;
- **transport**: latency measured behind another endpoint does not transfer; with probes the measured seconds
  are rescaled by the observed ratio, otherwise the host must state that it accepts them unchanged;
- **provider features**: prompt caching and usage reporting differ by provider; the probes compare reported
  output tokens only, and repricing uses the host's tariffs as always.

A probe is one task run on both sides: the measured configuration's observation (from the pack or the host's
own measurements of it) and the host's native deployment's observation of the same task. ``check_equivalence``
runs a two one-sided test (TOST) on the log ratio of output tokens, cluster-free because probes are distinct
tasks, and, if both sides were graded, an acceptance agreement check. Only a passing check can be used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist

from .contextual import Observation
from .profiles import InferenceConfig, label, number


@dataclass(frozen=True)
class EquivalenceCheck:
    """The result of comparing a measured configuration with a native deployment on the same probe tasks."""

    passed: bool
    probes: int
    token_ratio: float              # geometric mean of native / measured output tokens
    token_interval: tuple           # 90% interval of that ratio (TOST at 5% each side)
    seconds_ratio: float | None     # geometric mean of native / measured seconds (None without seconds)
    acceptance_agreement: float | None  # share of graded probes with the same verdict on both sides
    reasons: tuple = ()             # why it failed


@dataclass(frozen=True)
class Equivalence:
    """A host's demonstrated equivalence between a measured configuration and one of its deployments.

    ``measured`` is the measured identity, ``native`` the identity the host deployment ``profile_id`` sends (both
    ``InferenceConfig``), ``check`` a passing ``EquivalenceCheck`` between them. ``latency`` says how measured seconds transfer: "rescale" by the
    probes' seconds ratio (the default; needs probe seconds), or "unchanged" when the host accepts them as they
    are."""

    measured: InferenceConfig
    native: InferenceConfig
    profile_id: str
    check: EquivalenceCheck
    latency: str = "rescale"
    notes: tuple = field(default=())

    def __post_init__(self):
        label(self.profile_id, "profile ID")
        if not isinstance(self.measured, InferenceConfig) or not isinstance(self.native, InferenceConfig):
            raise ValueError("measured and native must be InferenceConfig identities")
        diffs = identity_differences(self.measured, self.native)
        if "model" in diffs or "generation_parameters" in diffs:
            raise ValueError(f"not the same model and parameters ({', '.join(diffs)}): no check can make them equivalent")
        if not isinstance(self.check, EquivalenceCheck) or not self.check.passed:
            raise ValueError("an equivalence needs a passing EquivalenceCheck")
        if self.latency not in {"rescale", "unchanged"}:
            raise ValueError("latency must be 'rescale' or 'unchanged'")
        if self.latency == "rescale" and self.check.seconds_ratio is None:
            raise ValueError("rescaling latency needs probe seconds on both sides")

    @property
    def seconds_factor(self):
        return 1.0 if self.latency == "unchanged" else self.check.seconds_ratio


def identity_differences(measured, native, revision=None):
    """How a native identity differs from a measured one, part by part (empty when identical)."""
    out = []
    if measured.deployment != native.deployment:
        out.append("model")
    if revision is not None and revision != native.deployment:
        out.append("revision")
    if (measured.effort_key, measured.effort_value) != (native.effort_key, native.effort_value):
        out.append("effort")
    if measured.generation_parameters != native.generation_parameters:
        out.append("generation_parameters")
    if measured.provider != native.provider:
        out.append("transport")
    return tuple(out)


def check_equivalence(measured, native, probes, *, measured_outcomes, native_outcomes, revision=None,
                      token_margin=1.25, min_probes=20, min_agreement=0.9):
    """Whether ``native`` (the host's InferenceConfig) can stand for ``measured`` on the evidence.

    ``probes`` lists task IDs run on both sides; ``measured_outcomes`` and ``native_outcomes`` map each to an
    ``Observation``. Equivalence of effort semantics requires the 90% interval of the native/measured output-token
    ratio to lie within ``[1/token_margin, token_margin]``. When both sides carry grades, the acceptance verdicts
    must agree on at least ``min_agreement`` of the probes. Different models or generation parameters fail
    outright: probes cannot make them the same identity."""
    number(token_margin, "token margin")
    if token_margin <= 1:
        raise ValueError("the token margin must exceed 1")
    reasons = []
    diffs = identity_differences(measured, native, revision)
    if "model" in diffs:
        reasons.append(f"different model: {measured.deployment!r} vs {native.deployment!r}")
    if "generation_parameters" in diffs:
        reasons.append("different generation parameters")
    probes = [p for p in probes if p in measured_outcomes and p in native_outcomes]
    pairs = []
    for p in probes:
        a, b = measured_outcomes[p], native_outcomes[p]
        if not isinstance(a, Observation) or not isinstance(b, Observation):
            raise ValueError("probe outcomes must be Observation")
        if a.output_tokens and b.output_tokens:
            pairs.append((a, b))
    if len(pairs) < min_probes:
        reasons.append(f"{len(pairs)} probes with reported output tokens on both sides; {min_probes} needed")
    logs = [math.log(b.output_tokens / a.output_tokens) for a, b in pairs]
    ratio, interval = float("nan"), (float("nan"), float("nan"))
    if len(logs) >= 2:
        mean = sum(logs) / len(logs)
        sd = math.sqrt(sum((x - mean) ** 2 for x in logs) / (len(logs) - 1))
        half = NormalDist().inv_cdf(0.95) * sd / math.sqrt(len(logs))
        ratio, interval = math.exp(mean), (math.exp(mean - half), math.exp(mean + half))
        if interval[0] < 1 / token_margin or interval[1] > token_margin:
            reasons.append(f"output-token ratio {ratio:.2f} (90% interval {interval[0]:.2f}-{interval[1]:.2f}) "
                           f"is not within 1/{token_margin} to {token_margin}: the efforts may not mean the same")
    secs = [math.log(b.seconds / a.seconds) for a, b in pairs if a.seconds > 0 and b.seconds > 0]
    seconds_ratio = math.exp(sum(secs) / len(secs)) if len(secs) >= min(min_probes, len(pairs)) and secs else None
    graded = [(a.accepted, b.accepted) for a, b in pairs]
    agreement = sum(x == y for x, y in graded) / len(graded) if graded else None
    if agreement is not None and agreement < min_agreement:
        reasons.append(f"acceptance agrees on {agreement:.0%} of probes; {min_agreement:.0%} needed")
    return EquivalenceCheck(passed=not reasons, probes=len(pairs), token_ratio=ratio, token_interval=interval,
                            seconds_ratio=seconds_ratio, acceptance_agreement=agreement, reasons=tuple(reasons))


__all__ = ["Equivalence", "EquivalenceCheck", "check_equivalence", "identity_differences"]
