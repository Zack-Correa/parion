# Decision engine

`GeneralistEngine` chooses one configuration for a request. It never calls a network service to decide: the
decision uses the evidence you gave it, packaged priors, and the request itself.

## The decision, step by step

1. **Prepare.** Each authorized deployment's adapter prepares the full request locally. A configuration is
   excluded, with a reason, when it is not authorized, lacks a required capability, cannot represent the
   request, misses a tariff, exceeds a context or output limit, or its worst-case charge exceeds the request
   budget or the session balance.
2. **Estimate.** Every remaining candidate, the reference included, gets an expected acceptance rate, cost,
   time and bounds on loss against the reference.
   - With calibrated **contextual evidence**, packaged (`GeneralistEngine.pretrained`) or your own, estimates
     come from paired outcomes of measured workflows in the calibrated neighborhood: one rule for every task,
     or the most similar tasks. Cost and time are means per workflow, with costs recomputed from tokens at your
     tariffs when available. [Contextual evidence](contextual-evidence.md)
   - Otherwise estimates are **transferred** from small packaged priors and from what the host declares:
     comparable compute roles, capability peer groups, `Signal` measurements and `PairedRisk` records. Weak
     transfer usually keeps the reference with an explicit abstention.
3. **Gate.** A candidate must satisfy the quality contract against the reference:
   - the upper bound on net loss, `acceptance(reference) − acceptance(candidate)`, is at most
     `max_net_loss` (default 0.06);
   - the upper bound on individual regressions, tasks the reference passes and the candidate fails, is at
     most `max_individual_loss` (default 0.16);
   - its expected cost does not exceed the reference's plus the authorized `premium_microusd`.
4. **Choose.** Among candidates on the Pareto frontier of failure probability, cost and time, the engine
   minimizes

   ```text
   expected cost (µUSD) + value of time (µUSD/s) × expected seconds + failure value (µUSD) × failure probability
   ```

   A tie favors the reference.
5. **Execute** (`serve` only). Reserve the worst-case charge in the ledger, dispatch once, settle the real
   charge, and verify the billed identity.

## Preferences

```python
Preferences(mode="savings")                                    # time is free, no expected premium
Preferences(mode="balanced")                                   # 200 µUSD per second, no expected premium
Preferences(mode="speed", premium_microusd=500)                # 1,000 µUSD per second, up to 500 µUSD more per call
Preferences(mode="savings", max_net_loss=0.05, failure_value=50_000)
```

`failure_value` (default 5,000 µUSD) is what a failed result costs you. Raise it when failures are expensive
to redo. A stricter `max_net_loss` keeps the premium more often when evidence is thin.

## Reading a decision

`decide` and `serve` return a `Choice`:

| Field | Meaning |
| --- | --- |
| `profile` | the chosen configuration |
| `reason` | `maximum_expected_utility`, `reference_under_utility`, `reference_only_eligible`, `abstained_insufficient_evidence` |
| `estimates` | every evaluated candidate: quality, cost, seconds, bounds, evidence source |
| `excluded` / `reasons` | the first and all blocking reasons per excluded configuration |
| `frontier` | the Pareto-efficient candidates |
| `cost_bound_microusd` | the hard reservation for this call |
| `expected_utility_gain` | utility saved against the reference |
| `warnings` | diagnostics that never change the choice, such as an exhausted output cap |

Common exclusion reasons: `unauthorized`, `required_capability`, `context_or_output_capacity`,
`incomplete_tariff`, `reservation_exceeds_budget`, `estimated_quality_risk`, `expected_premium_limit`,
`insufficient_contextual_evidence`, `calibration_kept_reference`, `previous_failure_on_session`,
`identity_mismatch`.

## Sessions

Carry the returned `Session` to the next dependent turn. It records the attested configuration of the last
turn and whether it failed validation (pass `accepted=` to `serve`).

- A warm configuration can bill a host-confirmed reusable prefix (`cache_tokens=`) at the cache-read tariff.
- A switch can add a declared handoff time and fee (`switch_seconds`, `switch_fee_microusd`).
- After a failed turn, the failed non-reference configuration is excluded on the next one.
- With contextual evidence, pass the same `features` on every turn of a task and authorize only the chosen
  configuration and the reference: the evidence describes whole workflows, not mid-task switches.

## Identity and safety

A profile ID names a configuration; its revision names the deployment or immutable model version. When a
provider bills a different identity than the one selected, the engine settles the charge, raises
`IdentityMismatch`, and quarantines that deployment for the rest of the engine's life. A missing identity
cannot establish a warm session. The engine returns the provider response untouched and never executes tools.

## Limits

- Decisions are myopic and sequential. The engine does not plan parallel workflows.
- Transferred estimates are weak by design. Without measured evidence, expect the reference.
- Bounds are cluster-robust and conservative with few clusters, but they describe the population you measured,
  not a guarantee on another one.

[Runtime implementation](../src/parion/generalist.py) · [Serving and budget](serving-and-budget.md)
