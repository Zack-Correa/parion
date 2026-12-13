# Serving with a shared budget

Parion selects configurations locally. Your host handles transport and must enforce the request's bounds for every billable component. Catalog prices are integer micro-USD per **million tokens**. Request ceilings, ledger balances and receipts are integer micro-USD for the **whole attempt**. Durations are milliseconds.

## Before a provider call

Use a single `SessionBudgetLedger` database on a supported local filesystem for workers sharing a purse. The ledger uses SQLite WAL with a bounded busy timeout. SQLite WAL requires same-host shared memory and filesystem locking. Use a host-managed accounting service when coordinating multiple machines. Give each purse a stable session ID and ceiling and each attempt a unique, durable ID.

`serve_budgeted` selects within the request constraints, reserves the full calculated bound and claims the attempt before calling `execute(decision, request, attempt_id)`. The helper blocks a second provider handoff with the same attempt ID. If a process times out, you may not know whether the provider received the request. Check the journal and reconcile before starting another attempt. By default, the helper covers one fixed call. For a separately qualified composite path, supply `whole_path_bound(decision, request)` covering both attempts, context reconstruction and fees. Explicitly attest `side_effecting=False` for a safe path, or provide both `repeat_authorized=True` and `idempotency_guaranteed=True`. The host executes the evaluated policy, uses unique provider sub-attempt keys and returns one authoritative total receipt for the shared reservation. [Complete offline host example](../examples/optimizer_host.py)

## Receipts and reconciliation

The executor returns a `ServingReceipt` with the result, billable charge or `None`, and the actual served configuration identity when verified. Disable opaque automatic retries. Compute token counts, set output caps, ensure the tariff covers the transport, and enforce any deadline in the host. Neither the request envelope nor an observed p95 can stop a remote request. The host must enforce the deadline.

- A known actual charge settles against the reservation. Repeating the same receipt is idempotent.
- Unknown usage, transport failure or cancellation after dispatch retains exposure. Inspect `ledger.unresolved_turns(session_id)` and use the attempt ID to find the authoritative provider receipt.
- Reconcile known costs with `ledger.settle(session_id, attempt_id, inference_cost=actual_charge)`. Record the final receipt on the original observation as applicable. Release a reservation only when non-dispatch is established.
- An authoritative bill above the quote remains recorded. `ledger.overages(session_id)` lists the affected attempts. Further spending on this purse freezes. Resolve the pricing or provider defect before authorizing new spending.

Use `optimizer.observe` to record one validated end-to-end request, including failure category, recovery actions, total charges and elapsed time where known. Count failed and canceled work and retain the upper bound on outstanding liabilities. A provider identity mismatch disables the affected recommendation. Review the receipt and use the revalidation procedure before restoring a downgrade. [Revision compatibility](../COMPATIBILITY.md)

## Replay and side effects

Calibrate only isolated, read-only or explicitly replay-safe workloads. Execute callbacks must honor their finite bound, and keep case IDs, revision fingerprints, seed and ledger stable across a restart. The calibration journal preserves committed dispatch order and available provider telemetry. Optional cache, response-reuse and effective-reasoning fields can remain unknown. When comparing elapsed time, distinguish prompt-cache hits from reused responses.

Recover only after a failed validation, with an eligible target, enough time and budget, and authorization to repeat the operation safely. A tool call can change state even if the model response or receipt is lost. The host must explicitly authorize the repeat of a side-effecting action and guarantee idempotency before such a recovery.
