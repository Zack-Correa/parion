"""Portable catalog types. Prices use integer micro-US dollars per million tokens."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType


class Task(StrEnum):
    BRAINSTORM = "brainstorm"
    IMPLEMENTATION = "implementation"
    ANALYSIS = "analysis"
    GENERAL = "general"


_PATTERNS = {
    Task.BRAINSTORM: re.compile(r"\b(?:brainstorm\w*|ideias?|ideas?|alternativ\w*|ideation)\b"),
    Task.IMPLEMENTATION: re.compile(r"\b(?:implement\w*|refactor\w*|refator\w*|debug\w*|"
                                    r"corrij\w*|corrigir|fix|patch|cod(?:e|ing|igo))\b"),
    Task.ANALYSIS: re.compile(r"\b(?:analy[sz]\w*|analis\w*|compar\w*|investig\w*|"
                              r"diagnos\w*|trade-?offs?)\b"),
}


# These rules apply to user instructions only. Model descriptions keep their broader
# vocabulary because "implementation" in a capability statement is useful evidence.
_INLINE_REFERENCE = re.compile(r'`{3}.*?(?:`{3}|$)|`[^`\n]*`|"[^"\n]*"|“[^”\n]*”', re.DOTALL)
_NEGATED_ACTION = re.compile(
    r"\b(?:do not|don't|never|without|nao|sem)\s+(?:implement\w*|refactor\w*|"
    r"refator\w*|cod(?:e|ing|ificar)|debug\w*|analy[sz]\w*|analis\w*|compar\w*|brainstorm\w*)\b"
)
_DELIVERABLES = {
    Task.IMPLEMENTATION: re.compile(r"\b(?:write|create|generate|escreva|crie|gere)\s+"
                                    r"(?:(?:a|an|the|um|uma|o)\s+)?(?:sql query|unit test|"
                                    r"python function|consulta sql|teste unitario|funcao python)\b"),
    Task.ANALYSIS: re.compile(r"\b(?:calculate|calcule|estime|quantify|quantifique)\b"),
    Task.BRAINSTORM: re.compile(r"\b(?:suggest|sugira|proponha|propose)\s+"
                                r"(?:(?:some|new|novos|novas|\d+)\s+)?"
                                r"(?:names|nomes|titles|titulos|temas|themes|options|opcoes)\b"),
}


def _normalize(text: str) -> str:
    if text.isascii():
        return text.lower()
    normalized = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in normalized if not unicodedata.combining(c))


def matching_tasks(text: str) -> frozenset[Task]:
    plain = _normalize(text)
    return frozenset(task for task, pattern in _PATTERNS.items() if pattern.search(plain))


def instruction_tasks(text: str) -> frozenset[Task]:
    plain = _normalize(_INLINE_REFERENCE.sub(" ", text))
    plain = _NEGATED_ACTION.sub(" ", plain)
    return frozenset(task for task, pattern in _PATTERNS.items()
                     if pattern.search(plain) or _DELIVERABLES[task].search(plain))


def integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def number(value, name, upper=math.inf):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= upper:
        raise ValueError(f"invalid {name}")


def label(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} requires a nonempty string")


def labels(values):
    if isinstance(values, str):
        raise ValueError("expected a collection of capability names")
    result = frozenset(values)
    for name in result:
        label(name, "capability")
    return result


def scores(values):
    result = {Task(key): value for key, value in values.items()}
    for value in result.values():
        number(value, "task score", 1)
    return MappingProxyType(result)


@dataclass(frozen=True)
class InferenceConfig:
    """Provider-native effort for a catalog entry. The host maps it to its transport."""
    provider: str
    deployment: str
    effort_key: str | None = None
    effort_value: str | int | None = None

    generation_parameters: tuple[tuple[str, str | int | float | bool], ...] = field(
        default=(), kw_only=True
    )

    def __post_init__(self):
        # Canonical, immutable scalar settings participate in revision compatibility.
        pairs = self.generation_parameters
        if isinstance(pairs, Mapping):
            pairs = pairs.items()
        params = {}
        for key, value in pairs:
            label(key, "generation parameter")
            if key == self.effort_key or key in params:
                raise ValueError("duplicate generation parameter")
            if type(value) not in (str, int, float, bool) or (
                isinstance(value, float) and not math.isfinite(value)
            ):
                raise ValueError("generation parameters require finite JSON scalars")
            params[key] = value
        object.__setattr__(self, "generation_parameters", tuple(sorted(params.items())))
        label(self.provider, "provider")
        label(self.deployment, "deployment")
        if (self.effort_key is None) != (self.effort_value is None):
            raise ValueError("supply both the native effort key and value")
        if self.effort_key is not None:
            label(self.effort_key, "effort parameter")
            if isinstance(self.effort_value, str):
                label(self.effort_value, "native effort")
            else:
                integer(self.effort_value, "native thinking budget")


@dataclass(frozen=True)
class Measurement:
    suite: str
    quality: float
    samples: int
    total_ms: float | None = None
    first_token_ms: float | None = None
    mean_reasoning_tokens: float | None = field(default=None, kw_only=True)
    penalized_mean_ms: float | None = field(default=None, kw_only=True)
    penalty_deadline_ms: float | None = field(default=None, kw_only=True)

    def __post_init__(self):
        label(self.suite, "suite")
        integer(self.samples, "samples")
        if not self.samples:
            raise ValueError("a measurement requires at least one graded sample")
        number(self.quality, "quality", 1)
        if self.mean_reasoning_tokens is not None:
            number(self.mean_reasoning_tokens, "mean reasoning tokens")
        if (self.penalized_mean_ms is None) != (self.penalty_deadline_ms is None):
            raise ValueError("supply both penalized time and deadline")
        if self.penalty_deadline_ms is not None:
            number(self.penalty_deadline_ms, "penalty deadline")
            if self.penalty_deadline_ms == 0:
                raise ValueError("positive penalty deadline required")
            number(self.penalized_mean_ms, "penalized mean", self.penalty_deadline_ms)
        for ms in (self.total_ms, self.first_token_ms):
            if ms is not None:
                number(ms, "latency")
        if self.total_ms is not None and self.first_token_ms is not None and self.first_token_ms > self.total_ms:
            raise ValueError("first token exceeds total duration")


@dataclass(frozen=True)
class ModelProfile:
    id: str
    revision: str = "1"
    capabilities: frozenset[str] = frozenset()
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    context_window: int | None = None
    description: str = ""
    strengths: Mapping[Task, float] = field(default_factory=dict)
    input_price: int | None = None
    output_price: int | None = None
    measurements: Mapping[Task, Measurement] = field(default_factory=dict)
    max_input_price: int | None = field(default=None, kw_only=True)
    cache_read_price: int | None = field(default=None, kw_only=True)
    execution: InferenceConfig | None = field(default=None, kw_only=True)
    inferred: frozenset[Task] = field(init=False, repr=False)

    def __post_init__(self):
        if self.execution is not None and not isinstance(self.execution, InferenceConfig):
            raise ValueError("expected an inference configuration")
        label(self.id, "model ID")
        label(self.revision, "revision")
        for key in ("max_input_tokens", "max_output_tokens", "context_window", "input_price",
                    "output_price", "max_input_price", "cache_read_price"):
            value = getattr(self, key)
            if value is not None:
                integer(value, key)
        if self.max_input_price is not None and self.input_price is not None and self.max_input_price < self.input_price:
            raise ValueError("max_input_price must cover the ordinary input price")
        if self.cache_read_price is not None and (self.input_price is None or self.cache_read_price > self.input_price):
            raise ValueError("cache_read_price requires an ordinary input price at least as high")
        if not isinstance(self.description, str):
            raise ValueError("description must be text")
        object.__setattr__(self, "inferred", matching_tasks(self.description))
        object.__setattr__(self, "capabilities", labels(self.capabilities))
        object.__setattr__(self, "strengths", scores(self.strengths))
        metrics = {Task(key): val for key, val in self.measurements.items()}
        if not all(isinstance(val, Measurement) for val in metrics.values()):
            raise ValueError("invalid measurement")
        object.__setattr__(self, "measurements", MappingProxyType(metrics))


@dataclass(frozen=True)
class Catalog:
    models: tuple[ModelProfile, ...]

    _revisions: Mapping[tuple[str, str], ModelProfile] = field(init=False, repr=False)

    def __init__(self, models: Iterable[ModelProfile], *, retained: Iterable[ModelProfile] = ()):
        """Select new routes from models and allow existing sessions to use retained revisions."""
        entries = tuple(models)
        if len({m.id for m in entries}) != len(entries):
            raise ValueError("duplicate model ID")
        revisions = {(m.id, m.revision): m for m in entries}
        for m in retained:
            key = (m.id, m.revision)
            if key in revisions:
                raise ValueError("duplicate model revision")
            revisions[key] = m
        object.__setattr__(self, "models", entries)
        object.__setattr__(self, "_revisions", MappingProxyType(revisions))

    @property
    def retained(self) -> tuple[ModelProfile, ...]:
        """Historical revisions available only to already-bound sessions."""
        active = {(m.id, m.revision) for m in self.models}
        return tuple(m for key, m in self._revisions.items() if key not in active)

    def resolve_revision(self, model_id: str, revision: str) -> ModelProfile | None:
        return self._revisions.get((model_id, revision))

    @classmethod
    def from_json(cls, text: str) -> Catalog:
        document = json.loads(text)
        if not isinstance(document, dict) or not isinstance(document.get("models"), list):
            raise ValueError("expected an object with a models array")
        return cls(_read_profile(entry) for entry in document["models"])


def _read_profile(entry):
    data = dict(entry)
    data["measurements"] = {k: Measurement(**v) for k, v in data.get("measurements", {}).items()}
    if data.get("execution") is not None:
        data["execution"] = InferenceConfig(**data["execution"])
    return ModelProfile(**data)
