"""Transactional, execution for host-owned inference clients."""
from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

from .budget import SessionBudgetLedger, _ledger_call
from .optimizer import InferenceOptimizer, OptimizationDecision
from .profiles import integer
from .recovery import _repeat_permitted
from .routing import PolicyUnsatisfied, Request


@dataclass(frozen=True)
class ServingReceipt:
    value: object
    cost_microusd: int | None
    actual_config: tuple[str, str] | None = None
    # True when the provider stopped at the output cap; None when not reported.
    output_exhausted: bool | None = None


async def serve_budgeted(
    optimizer: InferenceOptimizer, request: Request, *, ledger: SessionBudgetLedger,
    session_id: str, attempt_id: str,
    execute: Callable[[OptimizationDecision, Request, str], Awaitable[ServingReceipt]],
    whole_path_bound: Callable[[OptimizationDecision, Request], int | None] | None = None,
    side_effecting: bool | None = None,
    repeat_authorized: bool = False,
    idempotency_guaranteed: bool = False,
    **selection_constraints,
) -> tuple[OptimizationDecision, ServingReceipt]:
    """Select and reserve the full token/tariff bound before one host dispatch.

    Create the session beforehand. Use a durable attempt ID per authorized
    execution. A duplicate ID prevents another handoff. Reconcile an existing
    attempt under its original ID. The host may group attempts by submission.
    The transport must enforce the token envelope, disable implicit retries
    and return authoritative cost (None for unknown). After executor invocation,
    unknown usage and cancellation retain the bound until reconciliation.

    A selected experimental recovery path needs explicit replay safety and a
    pure whole_path_bound quote covering all attempts, context and fees. Its
    executor implements the evaluated policy, uses a distinct provider key per
    sub-attempt, and returns a single authoritative total (None if incomplete).
    The bound is held once for the complete path. A fixed configuration may
    also supply a whole-path quote for host-specific fees beyond token pricing.
    """
    decision = optimizer.select(request, **selection_constraints)
    bound = decision.cost_bound_microusd
    if decision.profile.id in optimizer._recovery_paths:
        if not _repeat_permitted(side_effecting, repeat_authorized, idempotency_guaranteed):
            raise PolicyUnsatisfied("composite execution requires explicit replay safety")
        if whole_path_bound is None:
            raise PolicyUnsatisfied("composite execution requires a whole-path budget bound")
    if whole_path_bound is not None:
        quoted = whole_path_bound(decision, request)
        if quoted is not None:
            integer(quoted, "whole-path upper bound")
            if bound is not None and quoted < bound:
                raise PolicyUnsatisfied("whole-path quote understates the token envelope")
            ceiling = selection_constraints.get("max_cost_microusd")
            if ceiling is not None and quoted > ceiling:
                raise PolicyUnsatisfied("whole-path quote exceeds request ceiling")
        bound = quoted
        decision = replace(decision, cost_bound_microusd=bound)
    if bound is None:
        raise PolicyUnsatisfied("a hard budget requires a bounded configuration")
    key = (session_id, attempt_id)
    await _ledger_call(ledger.reserve, *key, bound, on_cancel=lambda: ledger.release(*key))
    try:
        # Only the successful claimant reaches this callback. Cancellation here
        # prevents this coroutine from invoking execute, proving zero liability.
        await _ledger_call(ledger.begin_dispatch, *key,
                           on_cancel=lambda: ledger.settle(*key, inference_cost=0))
    except PolicyUnsatisfied:
        await _ledger_call(ledger.release, *key)
        raise
    receipt = await execute(decision, request, attempt_id)
    if not isinstance(receipt, ServingReceipt):
        raise ValueError("execution must return a ServingReceipt")
    await _ledger_call(ledger.settle, *key, inference_cost=receipt.cost_microusd)
    return decision, receipt


async def serve_maintenance_response(optimizer, request, *, create, charge, ledger,
                                     session_id, attempt_id, **constraints):
    """Execute a single native Responses call with the selected maintenance configuration.

    Supply an async responses.create using a client with retries disabled and a synchronous
    charge(response, profile) returning authoritative total micro-USD or None. The host
    supplies a conservative input-token bound including framing. The returned receipt
    retains the original response object. This adapter supports single-user text only.
    """
    if request.reference or request.routing_context or request.required or request.output_contract:
        raise ValueError("this maintenance adapter supports a single plain-text input")
    def quote(decision, submitted):
        config = decision.profile.execution
        if (config is None or config.provider != "openai" or config.effort_key != "reasoning.effort" or
                config.effort_value not in ("high", "medium", "low") or
                decision.profile.id in optimizer._recovery_paths or
                dict(config.generation_parameters) != {"max_output_tokens": submitted.max_output_tokens}):
            raise ValueError("incompatible native maintenance execution configuration")
        return decision.cost_bound_microusd

    async def execute(decision, submitted, key):
        config = decision.profile.execution
        response = await create(model=config.deployment, reasoning={"effort": config.effort_value},
                                input=submitted.prompt, max_output_tokens=submitted.max_output_tokens)
        actual = None
        returned_model = getattr(response, "model", None)
        returned_effort = getattr(getattr(response, "reasoning", None), "effort", None)
        if returned_model and returned_effort:
            actual = next(((p.id, p.revision) for p in optimizer.catalog.models
                           if p.execution and p.execution.provider == config.provider and
                           p.execution.deployment == returned_model and p.execution.effort_key == config.effort_key
                           and p.execution.effort_value == returned_effort and
                           p.execution.generation_parameters == config.generation_parameters),
                          (str(returned_model), str(returned_effort)))
        elif ((returned_model and returned_model != config.deployment) or
              (returned_effort and returned_effort != config.effort_value)):
            actual = (str(returned_model), str(returned_effort))
        return ServingReceipt(response, charge(response, decision.profile), actual)

    return await serve_budgeted(optimizer, request, ledger=ledger, session_id=session_id,
                                attempt_id=attempt_id, execute=execute, whole_path_bound=quote, **constraints)
