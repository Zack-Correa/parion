"""Catalog entries for the engine. Prices are integer micro-US dollars per million tokens."""
from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field


def _normalize(text: str) -> str:
    if text.isascii():
        return text.lower()
    normalized = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in normalized if not unicodedata.combining(c))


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
class ModelProfile:
    """One authorized configuration: model revision, native effort, limits and tariffs."""

    id: str
    revision: str = "1"
    capabilities: frozenset[str] = frozenset()
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    context_window: int | None = None
    input_price: int | None = None
    output_price: int | None = None
    max_input_price: int | None = field(default=None, kw_only=True)
    cache_read_price: int | None = field(default=None, kw_only=True)
    execution: InferenceConfig | None = field(default=None, kw_only=True)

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
        object.__setattr__(self, "capabilities", labels(self.capabilities))


def _fits(profile, required, input_tokens, max_output_tokens):
    """Capabilities, input, output and context limits all admit the request."""
    return (required <= profile.capabilities
            and input_tokens <= (profile.max_input_tokens or 0)
            and max_output_tokens <= (profile.max_output_tokens or 0)
            and (profile.context_window is None or input_tokens + max_output_tokens <= profile.context_window))


def _cost(profile, inputs, outputs, *, upper_bound=False):
    """Charge in micro-USD rounded up; ``None`` when a tariff is missing."""
    price = profile.max_input_price if upper_bound and profile.max_input_price is not None else profile.input_price
    if None in (price, profile.output_price, inputs, outputs):
        return None
    return (price * inputs + profile.output_price * outputs + 999_999) // 1_000_000
