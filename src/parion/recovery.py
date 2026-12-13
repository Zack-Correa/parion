"""Host-driven advice after validation. This module never dispatches an attempt."""

from dataclasses import dataclass

from .profiles import integer, number


@dataclass(frozen=True)
class RecoveryDecision:
    action: str
    reason: str


def _repeat_permitted(side_effecting, repeat_authorized, idempotency_guaranteed):
    if side_effecting is not None and type(side_effecting) is not bool:
        raise ValueError("side_effecting must be boolean or unknown")
    if type(repeat_authorized) is not bool or type(idempotency_guaranteed) is not bool:
        raise ValueError("replay authorization and idempotency flags must be boolean")
    return side_effecting is False or (repeat_authorized and idempotency_guaranteed)


def after_validation(
    *,
    accepted: bool,
    attempts_left: int,
    same_config: bool,
    remaining_ms: float,
    next_attempt_ms: float | None,
    available_microusd: int,
    next_bound_microusd: int | None,
    side_effecting: bool | None = None,
    repeat_authorized: bool = False,
    idempotency_guaranteed: bool = False,
) -> RecoveryDecision:
    """Compare an already eligible recovery candidate against remaining resources.

    The host includes validation, context reconstruction and cache costs in the
    supplied estimates. It enforces the actual deadline and atomically reserves
    before dispatch. A latency estimate carries no deadline guarantee.
    """
    if type(accepted) is not bool or type(same_config) is not bool:
        raise ValueError("validation and configuration flags must be boolean")
    safe = _repeat_permitted(side_effecting, repeat_authorized, idempotency_guaranteed)
    integer(attempts_left, "remaining attempts")
    integer(available_microusd, "available budget")
    number(remaining_ms, "remaining time")
    if next_bound_microusd is not None:
        integer(next_bound_microusd, "next attempt bound")
    if next_attempt_ms is not None:
        number(next_attempt_ms, "next attempt time")
    if accepted:
        return RecoveryDecision("accept", "validator_passed")
    if not attempts_left:
        return RecoveryDecision("abstain", "attempt_limit")
    if not safe:
        return RecoveryDecision("abstain", "unsafe_to_repeat")
    if next_bound_microusd is None or next_bound_microusd > available_microusd:
        return RecoveryDecision("abstain", "insufficient_budget_evidence")
    if next_attempt_ms is None or remaining_ms <= 0 or next_attempt_ms > remaining_ms:
        return RecoveryDecision("abstain", "insufficient_time")
    return RecoveryDecision("repair" if same_config else "escalate", "validator_failed")
