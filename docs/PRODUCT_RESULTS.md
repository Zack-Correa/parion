# Product results

The general serving API changed reasoning settings in three historical populations. On the 56 held-out single-turn software tasks it saved about six cumulative minutes and lost one accepted result. In the 18-entry historical catalog, the original registration split preserved the reference on all 16 evaluation prompts. A separate four-fold evaluation excluding whole task categories changed models on 18 of 30 requests. Cost and time fell, with two individual losses and one gain. At the default value of a failed result, realized net utility on those 30 requests was slightly negative.

## Historical outcomes

Each row compares the executable balanced policy, with zero authorized expected premium, against a fixed reference. Costs use the same illustrative rates across configurations, $1 per million ordinary input tokens, $0.10 for reads, $1 for writes and $3 for output. All reported provider attempts count, including failures. Raw elapsed seconds include the recorded execution path and, for Parion, local selection time. SQLite dispatch and network execution were not repeated in this replay. Figures are rounded after calculations.

| Population | Calls | Accepted ref → SDK | Loss / gain | Model / effort changed | Total USD ref → SDK | Cumulative s ref → SDK | Net time |
|---|---|---|---|---|---|---|---|
| Maintenance | 1086 | 926 → 955 | 27 / 56 | 0 / 441 | 3.04467–3.10963 → 2.53419–2.59916 | 7,262.59 → 5,719.78 | -21.24% |
| Exact output | 21 | 21 → 21 | 0 / 0 | 0 / 21 | 0.05686 → 0.05690 | 110.50 → 104.32 | -5.60% |
| Graded software | 56 | 48 → 47 | 1 / 0 | 0 / 56 | 0.19353 → 0.12416 | 636.32 → 279.03 | -56.15% |
| Python patches | 12 | 11 → 11 | 0 / 0 | 0 / 0 | 0.10594 → 0.10594 | 467.11 → 467.12 | +0.00% |
| Heterogeneous catalog | 16 | 14 → 14 | 0 / 0 | 0 / 0 | 0.03214 → 0.03214 | 104.16 → 104.17 | +0.01% |
| Domain questions | 12 | 4 → 4 | 0 / 0 | 0 / 0 | 0.00567 → 0.00567 | 17.27 → 17.27 | +0.01% |
| Catalog, group-excluded | 30 | 26 → 25 | 2 / 1 | 18 / 0 | 0.05324 → 0.05037 | 173.32 → 168.70 | -2.66% |

A loss is a task passed only by the reference. A gain is a task passed only by Parion. The two measures retain differences that cancel in aggregate acceptance. Time is cumulative, so concurrent wall-clock savings cannot be inferred.

| Population | USD per accepted ref → SDK | Median s ref → SDK | P95 s ref → SDK | Seconds / acceptance ref → SDK | Acceptance Δ pp | Decision p95 µs |
|---|---|---|---|---|---|---|
| Maintenance | 0.003288–0.003358 → 0.002654–0.002722 | 5.57 → 4.71 | 14.81 → 9.93 | 7.84 → 5.99 | +2.67 | 691 |
| Exact output | 0.002708 → 0.002710 | 5.09 → 4.80 | 7.45 → 6.80 | 5.26 → 4.97 | +0.00 | 174 |
| Graded software | 0.004032 → 0.002642 | 5.75 → 3.53 | 34.11 → 13.27 | 13.26 → 5.94 | -1.79 | 1758 |
| Python patches | 0.009631 → 0.009631 | 19.70 → 19.70 | 127.56 → 127.56 | 42.46 → 42.47 | +0.00 | 600 |
| Heterogeneous catalog | 0.002296 → 0.002296 | 2.10 → 2.10 | 30.99 → 30.99 | 7.44 → 7.44 | +0.00 | 423 |
| Domain questions | 0.001419 → 0.001419 | 1.37 → 1.37 | 1.89 → 1.89 | 4.32 → 4.32 | +0.00 | 271 |
| Catalog, group-excluded | 0.002048 → 0.002015 | 1.87 → 1.51 | 16.86 → 16.86 | 6.67 → 6.75 | -3.33 | 423 |

Seconds per acceptance divides total elapsed time over all attempts by accepted results. It includes failed attempts. It does not forecast the time to a successful user retry. None of these policies dispatched an automatic recovery. Unknown charges on the same five maintenance High calls cancel in the paired difference. The displayed intervals assign those calls zero through their full envelope.

## Consumer value per 1,000 comparable submissions

| Population | Time saved, s | Spend saved, USD | Spend Δ vs reference | Changes | Realized utility gain, USD equivalent |
|---|---|---|---|---|---|
| Maintenance | +1420.63 | +0.47005 | -16.77% to -16.42% | 406 | +0.8877 |
| Exact output | +294.58 | -0.00197 | +0.07% | 1000 | +0.0569 |
| Graded software | +6380.15 | +1.23882 | -35.85% | 1000 | +2.4256 |
| Python patches | -0.47 | +0.00000 | -0.00% | 0 | -0.0001 |
| Heterogeneous catalog | -0.36 | +0.00000 | -0.00% | 0 | -0.0001 |
| Domain questions | -0.20 | +0.00000 | -0.00% | 0 | -0.0000 |
| Catalog, group-excluded | +153.92 | +0.09597 | -5.41% | 600 | -0.0399 |

Utility uses the default $0.0002 per second and $0.005 for an accepted result. It is a valuation under that preference, distinct from a bill. A realized premium can occur despite a zero *expected* premium at selection time. Projection assumes the same task mix and illustrative tariffs.

| Population | Changed | Lower spend | Shorter time | Both | Faster at extra cost | Favorable single-dimension trade-offs¹ | Negative realized utility |
|---|---|---|---|---|---|---|---|
| Maintenance | 441 | 432 | 408 | 407 | 0 | 21 | 39 |
| Exact output | 21 | 11 | 14 | 9 | 3 | 2 | 8 |
| Graded software | 56 | 55 | 55 | 55 | 0 | 0 | 1 |
| Python patches | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Heterogeneous catalog | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Domain questions | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Catalog, group-excluded | 18 | 18 | 14 | 14 | 0 | 3 | 3 |

¹ Opposite cost and latency directions with positive realized utility. Utility includes changed acceptance. Counts use changed calls with priced receipts.

## Populations and comparators

- **Maintenance.** Five folds kept related projects and generation ancestry together across 1,086 eligible tasks and 513 groups. The new API inferred the cohort from each original instruction and priced the chosen recorded arm. Fold-specific coefficients were fitted on the other groups. The reference was one lower-tier model on High. This comparison cannot establish value over a consumer’s strongest available model.
- **Exact output.** Leave-one-flow-out across six structured data transformations, restricted to the 21 prompts with both Sol arms. The requests were run on a single requested Sol model in the original personal environment. The three missing matching Low arms were excluded before scoring. Each configuration was measured once per task.
- **Graded software.** Four blinded requested configurations, a larger model on High, Medium and Low, and a smaller direct model. Native effort was requested but generally unconfirmed in the receipts. The eligible original single-turn population had 21 registration-side cases and 56 previously held-out cases across seven workflows. Role centroids used only the registration-side cases. The task prior excluded the entire graded study during scoring. The SDK chose a reduced effort across this evaluation. The historical elapsed measure includes verification. Multi-phase sessions are outside this comparison.
- **Python patches.** Leave-one-project-out on two repositories, 12 tasks, four Sol/Luna requested configurations. The comparator was Sol High. Insufficient comparable quality evidence or the expected premium limit excluded every alternative. Requested deployment and effort are observable. Provider revision attestation and actual bills are unavailable.
- **Heterogeneous catalog.** The pre-existing study recorded 14 registration and 16 distinct evaluation prompts per executor. Registration yielded 18 distinct, stable returned identities out of 24 requested entries. Freeze one alias per returned identity, use comparable prior prompts for local estimates and paired registration outcomes for risk, then select before reading test outcomes. Every chosen returned identity matched registration. The primary comparator was the flagship family named in the original protocol, using provider-default reasoning. The record does not establish a maximum-effort configuration. The same reference won all 16 under both balanced and speed with a $0.001 authorized premium. A preliminary exact-name-only replay also preserved the reference throughout.

- **Catalog, group-excluded.** Pool the original 14 registration and 16 evaluation prompts, then exclude one entire task category before fitting identity bindings, local signals and paired risk. The same SDK, prices, risk tolerances and baseline were used. The 18 changed requests were all non-code tasks. The 12 implementation requests kept the reference. This sensitivity analysis was added after inspecting the original split and overlaps its cases. Do not pool their counts. Lower cost and elapsed time came with one fewer acceptance. The ex-post default utility difference was about −$0.0012 across all 30 requests.
- **Domain questions.** Business, economics and mathematics, four test questions per domain. The host registered two stable configurations using the original twelve calibration questions. The reference was the larger available model at provider-default reasoning. Paired outcomes came from the original grade records. The six science smoke questions did not enter registration or evaluation. This assesses routing with domain-local observations, not unmeasured cross-domain transfer.

On maintenance, a paired percentile bootstrap resampling the 513 groups 3,000 times (seed 42) gave a descriptive 95% interval of +1.04 to +4.47 percentage points for the acceptance difference. This conditions on the observed predictions and omits model-fitting and design-selection uncertainty. The smaller populations are reported as observed counts.

Earlier studies informed the architecture and policy, including previously held-out examples. These retrospective evaluations isolate fitted coefficients or host registration rows as described. They are not independent prospective tests of the product design.

### Fixed alternatives on matched tasks

| Population | Policy | Accepted | Lost / gained | USD | Cumulative s |
|---|---|---|---|---|---|
| Python patches | gpt-5.6-sol/high | 11 | 0 / 0 | 0.10594 | 467.11 |
| Python patches | gpt-5.6-sol/low | 11 | 0 / 0 | 0.06849 | 259.71 |
| Python patches | gpt-5.6-luna/high | 11 | 0 / 0 | 0.11357–0.17757 | 651.44 |
| Python patches | gpt-5.6-luna/low | 9 | 2 / 0 | 0.07276 | 221.90 |
| Exact output | gpt-5.6-sol/low | 21 | 0 / 0 | 0.05690 | 104.32 |
| Exact output | gpt-5.6-sol/high | 21 | 0 / 0 | 0.05686 | 110.50 |
| Maintenance | gpt-5.6-luna/high | 926 | 0 / 0 | 3.04467–3.10963 | 7262.59 |
| Maintenance | gpt-5.6-luna/low | 903 | 119 / 96 | 2.22359 | 4753.78 |
| Maintenance | gpt-5.6-luna/medium | 926 | 85 / 85 | 2.52600 | 5642.41 |
| Graded software | high | 48 | 0 / 0 | 0.19353 | 636.32 |
| Graded software | medium | 48 | 0 / 0 | 0.12882 | 302.88 |
| Graded software | low | 47 | 1 / 0 | 0.11431 | 234.00 |
| Graded software | small | 37 | 11 / 0 | 0.40604–0.52073 | 954.58 known only |
| Domain questions | compact | 1 | 3 / 0 | 0.00604 | 11.33 |

Fixed alternatives can match or beat the SDK. In particular a constant effort reproduced the selected actions in the exact-output and graded software comparisons. These results support automated configuration choice for those populations. They do not isolate a benefit from per-prompt adaptation.

### Within-population breakdown

| Population / task | Calls | Switches | Accepted ref → SDK | Lost / gained | Spend saved USD | Seconds saved |
|---|---|---|---|---|---|---|
| Maintenance / regression | 551 | 0 | 497 → 497 | 0 / 0 | +0.00000 | -0.29 |
| Maintenance / repair | 535 | 441 | 429 → 458 | 27 / 56 | +0.51048 | +1543.09 |
| Exact output / code trace | 4 | 4 | 4 → 4 | 0 / 0 | +0.00118 | +1.42 |
| Exact output / dependencies | 4 | 4 | 4 → 4 | 0 / 0 | -0.00219 | -0.98 |
| Exact output / events | 3 | 3 | 3 → 3 | 0 / 0 | +0.00226 | +0.26 |
| Exact output / intervals | 4 | 4 | 4 → 4 | 0 / 0 | -0.00170 | +3.56 |
| Exact output / left join | 2 | 2 | 2 → 2 | 0 / 0 | -0.00204 | -0.31 |
| Exact output / purse | 4 | 4 | 4 → 4 | 0 / 0 | +0.00244 | +2.24 |
| Graded software / bug repair | 8 | 8 | 8 → 8 | 0 / 0 | +0.00462 | +29.82 |
| Graded software / context analysis | 8 | 8 | 8 → 8 | 0 / 0 | +0.01157 | +67.61 |
| Graded software / implementation | 8 | 8 | 8 → 8 | 0 / 0 | +0.00245 | +14.87 |
| Graded software / multi file | 8 | 8 | 0 → 0 | 0 / 0 | +0.01544 | +79.46 |
| Graded software / refactor | 8 | 8 | 8 → 8 | 0 / 0 | +0.00220 | +14.77 |
| Graded software / review | 8 | 8 | 8 → 8 | 0 / 0 | +0.00201 | +7.98 |
| Graded software / test generation | 8 | 8 | 8 → 7 | 1 / 0 | +0.03109 | +142.78 |
| Python patches / Repository B | 6 | 0 | 6 → 6 | 0 / 0 | +0.00000 | -0.00 |
| Python patches / Repository A | 6 | 0 | 5 → 5 | 0 / 0 | +0.00000 | -0.00 |
| Heterogeneous catalog / analysis | 3 | 0 | 3 → 3 | 0 / 0 | +0.00000 | -0.00 |
| Heterogeneous catalog / brainstorm | 3 | 0 | 2 → 2 | 0 / 0 | +0.00000 | -0.00 |
| Heterogeneous catalog / general | 3 | 0 | 3 → 3 | 0 / 0 | +0.00000 | -0.00 |
| Heterogeneous catalog / implementation | 7 | 0 | 6 → 6 | 0 / 0 | +0.00000 | -0.00 |
| Domain questions / business | 4 | 0 | 1 → 1 | 0 / 0 | +0.00000 | -0.00 |
| Domain questions / economics | 4 | 0 | 2 → 2 | 0 / 0 | +0.00000 | -0.00 |
| Domain questions / math | 4 | 0 | 1 → 1 | 0 / 0 | +0.00000 | -0.00 |
| Catalog, group-excluded / analysis | 6 | 6 | 6 → 5 | 1 / 0 | +0.00086 | +1.60 |
| Catalog, group-excluded / brainstorm | 6 | 6 | 4 → 3 | 1 / 0 | +0.00107 | +2.22 |
| Catalog, group-excluded / general | 6 | 6 | 5 → 6 | 0 / 1 | +0.00095 | +0.80 |
| Catalog, group-excluded / implementation | 12 | 0 | 11 → 11 | 0 / 0 | +0.00000 | -0.00 |

## Final distributed resource and workflow evidence

Direct inspection of the installed final resource on the original maintenance prompts selected Low on 440 repairs, Medium on one and High on 94. It retained High on all 551 regression fixtures. It selected Sol Low on all 12 original Python patch prompts and 24 exact-output prompts. These are in-sample selection counts. For example, both project-excluded Python fits kept Sol High on every evaluation request.

On 350 local calls across seven ordinary prompts and three configurations, median / p95 feature extraction took 14.1 / 17.1 µs. Full local choice including features took 145.1 / 160.9 µs. With SQLite reservation, a recording client and settlement the same host took 2.07 / 2.32 ms. These are single-host observations. No classifier model or embedding service ran.

The installed workflow harness dispatched model and effort changes, retained a warm configuration, and billed an explicit failed attempt and follow-up separately. It used simulated provider responses. Historical single-turn counterfactuals cannot determine the subsequent conversation after a different model responds. End-to-end workflow quality, elapsed time, cache hit rates and recovery benefit on live agents remain unmeasured. No prospective provider call was made. [Installed acceptance scenarios](GENERALIST_ACCEPTANCE.md)

The earlier specialized RC4 grouped replay projected about **7 minutes 10 seconds of cumulative execution time saved per 1,000 comparable maintenance calls**. Its 18 losses and 20 gains occurred with 215 changes. Fixed Medium lost and gained 85 results while changing every call. Different switching exposure explains part of the difference. [Historical comparator and limits](release-review.md)
