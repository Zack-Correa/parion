# Serving and budget

Parion decides locally. Your host owns credentials, transport, deadlines and authoritative billing.
`GeneralistEngine.serve` connects the two through a durable budget ledger so a purse is never overspent by
the engine, even with many workers.

## The ledger

`SessionBudgetLedger(path)` is a SQLite database in WAL mode on a local filesystem. All workers that share a
purse must open the same file on the same host. For several machines, put an accounting service in front of
the providers instead.

```python
from parion import SessionBudgetLedger

ledger = SessionBudgetLedger("parion-budget.sqlite")
ledger.create_session("team-a/2026-12", limit_microusd=50_000_000)   # idempotent; the ceiling is immutable
ledger.balance("team-a/2026-12")      # BudgetBalance(limit, spent, reserved); .available
```

## One authorized call

`serve` does, in order:

1. Read the session balance and decide within it (and within `budget=` if you pass one).
2. Reserve the chosen configuration's **worst-case** charge under a durable attempt ID. The check and the
   claim are one transaction across processes; an attempt ID can be claimed once.
3. Call your adapter once. If the task is cancelled after the claim but before dispatch, the reservation is
   released at zero.
4. Settle the receipt: a known charge replaces the reservation; `None` keeps the full reservation outstanding.
5. Verify the billed identity and return `(choice, receipt, next_session)`.

Disable automatic retries in your provider client. A retry is another billable attempt and needs its own
attempt ID and reservation.

## Attempt IDs

Give each logical request a stable submission ID in your application, and each authorized provider execution
a unique, durable attempt ID such as `job-1842/attempt-2`. Reusing an attempt ID raises `TurnConflict`.
After a timeout you may not know whether the provider received the request: reconcile before authorizing a
new attempt, and pass the provider's idempotency key when it has one.

## Reconciliation

```python
ledger.unresolved_turns(session_id)     # attempts with an outstanding reservation or unknown charge
ledger.settle(session_id, attempt_id, inference_cost=confirmed_total_microusd)
ledger.overages(session_id)             # (attempt, component, reserved bound, actual charge)
```

- Settling the same amount twice is safe; a different amount raises `TurnConflict`.
- Unknown usage, a transport failure or cancellation after dispatch keeps the full bound reserved until you
  settle it from the provider's records.
- A charge above the reserved bound is recorded and **freezes** the purse: further reservations raise
  `PolicyUnsatisfied`. Fix the tariff or adapter, reconcile, and authorize a new purse.
- `reserve`, `begin_dispatch` and `release` support two-phase hosts that hold funds before deciding whether
  to dispatch.

## Costs you must bound

The reservation is only as good as the quote. Make the adapter's input bound cover the entire prepared body
(system prompt, tools, history, framing), set `max_input_price` for input billed above the ordinary rate,
declare `extra_fee_bound` for per-request fees, and keep the output cap enforced by the provider.

## Decision-model calls

The decision model that produces task features is called by your host, not by the engine, and the engine's
reservations do not include it. To keep it inside the same purse, reserve and settle it as its own attempt:

```python
ledger.reserve_dispatch(session_id, f"{attempt_id}/decision", decision_bound_microusd)
features = await featurizer.features(task_text)
ledger.settle(session_id, f"{attempt_id}/decision", inference_cost=decision_charge_microusd)
```

Pass its per-task price to `calibrate` (or `pretrained`) so calibration only chooses per-task routing when it
pays for itself. With the default pretrained policy no decision model is called at all.

## Side effects

The engine never executes tools. A tool call can change state even when the response or receipt is lost, so
repeating a side-effecting step requires your own authorization and idempotency guarantees.

[Security policy](../SECURITY.md) · [Decision engine](decision-engine.md)
