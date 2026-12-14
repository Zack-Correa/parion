# Qualifying an inference plan

## Start with the decision you need to make

Choose a reference your host can execute. Register only eligible alternatives. Specify the case population, versioned output validator, maximum allowed loss in acceptance and optimization objective before examining the comparison. A quality margin of `0.05` means five **percentage points** of absolute acceptance loss.

| Adoption mode | Serving behavior |
| --- | --- |
| `conservative` (default) | Keep the eligible reference until the frozen downgrade qualifies on an independent holdout. |
| `report_only` | Inspect the proposed strategy and quality and economic evidence while serving the eligible reference. |
| `best_effort` | On explicit opt-in, a compatible historical prior can serve on cold start. Local calibration takes precedence and follows conservative admission. |
| `exploratory` | Allow a calibration-qualified choice to serve without independent confirmation. With `confidence=0`, quality admission uses the observed paired loss. |

If an eligible reference cannot satisfy a hard constraint, selection can abstain. Examine `optimizer.plan` for the proposed configuration and activation state. Independently conservative activation covers fixed configurations. The separate experimental policies require exploratory adoption even after holdout evaluation. Serving observations record operations and can signal drift, but they do not form an independent validation cohort.

## Form independent clusters

Give each immutable case a stable ID. Put related prompts, retellings, turns from one conversation, or variants of one problem into the same `cluster_id`. Split by cluster *before* calibrating. Assigning a unique string to every row does not make the underlying tasks independent. They must have been sampled independently. Keep the workload mix, tools, prompt construction, history and validator consistent with the declared population.

For each case, compare the reference and candidate under the same validator. A loss means only the reference passed. A gain means only the candidate passed. Equal acceptance totals can conceal different failures. The loss and gain counts tell you how often this happens. Missing pairs remain unknown. Do not substitute an identical aggregate pass count for paired outcomes.

At positive confidence, the optimizer takes the **largest paired loss within each family**. It bounds the probability that a family has any loss from above and the probability that every member gains from below, using one-sided exact binomial bounds with an error allowance split across both tails and the declared comparisons. Their difference bounds expected paired loss for an equally weighted independent family, assuming representative, independent and identically sampled families. Raw acceptance and observed paired loss still use submitted cases as their denominator. Unequally sized families can make those two summaries differ.

The default qualification scope is the declared workload mix. To require evidence for each registered workflow, use `require_workflow_quality=True` and include those workflows in validation. A sparse workflow may leave the plan unqualified. The lower-level `FlowPolicy` also supports exact binomial admission and exposes `bound_method="hoeffding"` for callers that need its older bound.

## Plan sample size

`parion.validation.required_independent_clusters` computes the *best-case* count when there are **zero discordances**. At 95% confidence it gives the following counts.

| Maximum loss | One comparison | Four comparisons |
| --- | ---: | ---: |
| 5 percentage points | 72 independent clusters | 99 independent clusters |
| 10 percentage points | 36 independent clusters | 49 independent clusters |

The calculation uses `ceil(log((1 − confidence)/(2 × comparisons)) / log(1 − margin))`. Qualification also depends on discordant outcomes, missing pairs, workflow coverage and minimum gain. For a power analysis, you need an assumed alternative, a joint outcome model and a desired probability of passing. A zero tolerance has no finite zero-discordance threshold at positive confidence.

## Freeze before opening the holdout

1. Calibrate with a finite bound per call, or import compatible recorded pairs along with their original evidence header. Include unsuccessful submissions and unknown charges. Only mark a calibration workload `replay_safe=True` if your host can safely execute it across alternatives.
2. Reserve an independent holdout with `optimizer.freeze_plan(holdout_cases)`. This binds configuration choices, policy, rubric and manifest before the grades are available. Collect the reference and selected outcomes for every registered case.
3. Import the holdout grades with `await optimizer.validate_plan(observations, header=header, source=source)`. Examine the status, aggregate and workflow metrics. Incomplete pairs or unidentified clusters can prevent conservative qualification. Incompatible identities invalidate the comparison.
4. Serve under the chosen adoption mode. Recalibration after changing the plan needs fresh holdout clusters. The policy's `max_validation_looks` defaults to one. Register a budget for additional confirmatory looks in advance. The correction accounts for those looks and their prespecified scopes. Repeated unplanned looks give exploratory results. The host must retain a split and look manifest across fresh optimizers, processes and workload scopes, including after a revision change. Converting a previously inspected holdout into the next confirmation set would invalidate its independent interpretation.

The conservative example exercises the complete sequence, including reference retention before validation. [Runnable independent holdout](../examples/conservative.py)

## Economic admission

The fixed strategy must meet the minimum relative gain against the reference on the policy objective **and** amortized cost per accepted output. `min_relative_gain` defaults to 0.02. Cost, cost per acceptance, time to validation, cost under an observed p95 ceiling and comparable native reasoning-token measurements are available objectives. A hard per-request deadline requires a host clock.

Use `setup_microusd` and `extra_per_submission_microusd` to account for application costs that do not appear in receipts. Set `expected_submissions` to a realistic positive volume to amortize setup. Incurred calibration and outstanding exposure affect admission. Zero acceptances, unknown prices or incomplete evidence can leave the reference as the only eligible strategy. [Economic examples and denominators](../PUBLICATION.md)
