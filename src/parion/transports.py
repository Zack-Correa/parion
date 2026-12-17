"""Host-owned async clients and lossless, provider-specific request preparation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace

from .profiles import ModelProfile, integer, labels


@dataclass(frozen=True)
class ServingReceipt:
    """What the provider returned and charged for one dispatch."""

    value: object
    cost_microusd: int | None
    actual_config: tuple[str, str] | None = None
    # True when the provider stopped at the output cap; None when not reported.
    output_exhausted: bool | None = None


def _get(obj, name):
    """A response field from an SDK object or an already decoded mapping."""
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


class Unsupported(ValueError):
    """This provider cannot represent the entire request."""


@dataclass(frozen=True)
class Invocation:
    prompt: str
    history: tuple[tuple[str, str], ...] = ()
    required: frozenset[str] = frozenset()
    # For rich input the host supplies complete equivalent wire inputs per provider.
    native: Mapping[str, dict] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("a nonempty current user instruction is required")
        if any(
            role not in {"user", "assistant", "system"} or not isinstance(content, str)
            for role, content in self.history
        ):
            raise ValueError("text history requires role and content pairs")
        object.__setattr__(self, "required", labels(self.required))
        if self.native and self.history:
            raise ValueError("supply complete native transcripts or portable history")
        if self.native and not self.required:
            raise ValueError("declare the capabilities of the native request")


@dataclass(frozen=True)
class NativeAdapter:
    """One binding per authorized provider. The host owns tokenization, retries and billing."""

    dialect: str
    create: Callable
    receipt: Callable
    input_bound: Callable
    efforts: Mapping[str, tuple]
    parameters: frozenset[str] = frozenset()
    # Only explicit per-provider fields are supported for native transcripts.
    native_fields: frozenset[str] = frozenset()
    extra_fee_bound: int = 0
    # Explicit mapping to a pinned host revision for providers that return snapshots.
    model_aliases: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self):
        if self.dialect not in {"responses", "messages"}:
            raise ValueError("use a custom prepare/execute adapter for another wire format")
        integer(self.extra_fee_bound, "maximum extra provider fees")

    def prepare(self, profile: ModelProfile, call: Invocation, limit: int):
        config = profile.execution
        responses = self.dialect == "responses"
        input_key, limit_key = (
            ("input", "max_output_tokens") if responses else ("messages", "max_tokens")
        )
        if "streaming" in call.required:
            raise Unsupported("streaming requires a receipt-aware custom adapter")
        if call.native:
            original = call.native.get(config.provider)
            if original is None or input_key not in original:
                raise Unsupported("missing complete native transcript for this provider")
            if set(original) - ({input_key} | self.native_fields):
                raise Unsupported("unsupported native input fields")
            if "tools" in call.required and not original.get("tools"):
                raise Unsupported("missing native tool definitions")
            schema_key = "text" if responses else "output_config"
            formatting = original.get(schema_key, {})
            if not isinstance(formatting, Mapping) or "effort" in formatting:
                raise Unsupported("native formatting cannot override the reasoning configuration")
            if "structured" in call.required and not formatting.get("format"):
                raise Unsupported("missing native output contract")
            if "tools" in original and "tools" not in call.required:
                raise Unsupported("undeclared tool contract")
            if "multimodal" in call.required:
                media = {"input_image", "input_file", "input_audio", "image", "document", "audio"}
                contents = original[input_key]
                blocks = (
                    part
                    for message in contents
                    if isinstance(message, dict)
                    for part in (message.get("content") or ())
                    if isinstance(part, dict)
                )
                if not any(part.get("type") in media for part in blocks):
                    raise Unsupported("missing native media content")
            body = deepcopy(dict(original))
        else:
            if call.required.intersection({"tools", "structured", "multimodal", "streaming"}):
                raise Unsupported("rich capabilities require a complete native transcript")
            messages = [dict(role=r, content=t) for r, t in (*call.history, ("user", call.prompt))]
            if not responses and any(m["role"] == "system" for m in messages):
                raise Unsupported("messages system content requires an explicit native transcript")
            body = {input_key: messages}
        reserved = {
            "model",
            "stream",
            "extra_body",
            "extra_query",
            "extra_headers",
            "max_tokens",
            "max_output_tokens",
            "reasoning",
            "thinking",
        }
        if "truncation" in body or reserved.intersection(body):
            raise Unsupported("native inputs cannot override execution controls")
        for key, value in config.generation_parameters:
            if key == limit_key and value == limit:
                continue
            if key == "truncation" and value != "disabled":
                raise Unsupported("automatic context truncation is disabled")
            if (
                key not in self.parameters
                or key in reserved
                or key in body
                or key in {"input", "messages"}
            ):
                raise Unsupported("unforwardable generation parameter: " + key)
            body[key] = value
        if config.effort_key is not None:
            key, value = config.effort_key, config.effort_value
            if value not in self.efforts.get(key, ()):
                raise Unsupported("unsupported native reasoning setting")
            if responses and key == "reasoning.effort" and isinstance(value, str):
                body["reasoning"] = {"effort": value}
            elif not responses and key == "output_config.effort" and isinstance(value, str):
                body["thinking"] = {"type": "adaptive"}
                body.setdefault("output_config", {})["effort"] = value
            elif (
                not responses
                and key == "thinking.budget_tokens"
                and type(value) is int
                and 1024 <= value < limit
            ):
                body["thinking"] = {"type": "enabled", "budget_tokens": value}
            else:
                raise Unsupported("reasoning setting incompatible with wire format or output cap")
        body.update(model=config.deployment)
        body[limit_key] = limit
        bound = self.input_bound(profile, deepcopy(body))
        integer(bound, "full prepared input token bound")
        return Prepared(body, bound, self.extra_fee_bound)

    async def execute(self, prepared, profile, attempt_id):
        response = await self.create(**prepared.payload)
        receipt = self.receipt(response, profile)
        if not isinstance(receipt, ServingReceipt):
            raise ValueError("host must return the original response and its billing receipt")
        if receipt.output_exhausted is None:
            receipt = replace(receipt, output_exhausted=self._exhausted(response))
        reported = _get(response, "model")
        cfg = profile.execution
        if (
            reported is not None
            and reported != cfg.deployment
            and reported not in self.model_aliases.get(profile.revision, ())
        ):
            return replace(receipt, actual_config=(str(reported), "unrecognized"))
        if cfg.effort_key == "reasoning.effort":
            effort = _get(_get(response, "reasoning"), "effort")
            if effort is not None and effort != cfg.effort_value:
                return replace(receipt, actual_config=(str(reported), str(effort)))
        return receipt

    def _exhausted(self, response):
        """Whether the provider reports stopping at the output cap (None if unknown)."""

        get = _get
        if self.dialect == "messages":
            stop = get(response, "stop_reason")
            return None if stop is None else stop == "max_tokens"
        status = get(response, "status")
        if status is None:
            return None
        details = get(response, "incomplete_details")
        return status == "incomplete" and get(details, "reason") == "max_output_tokens"


@dataclass(frozen=True)
class Prepared:
    payload: object
    input_tokens: int
    extra_fee_bound: int = 0

    def __post_init__(self):
        integer(self.input_tokens, "full input token bound")
        integer(self.extra_fee_bound, "maximum extra fees")
