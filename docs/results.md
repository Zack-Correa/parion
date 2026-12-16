# Results

Parion's claim is narrow and testable: against a user who always runs the premium configuration, it should
keep the accepted work and spend less money and time, and it should find out by itself whether the best path
is per-task routing, one cheaper configuration for everything, or the premium. This page reports what was
measured, how, and what it does not establish.

## The experiment

| | |
| --- | --- |
| Tasks | 196 new software tasks in 14 project families (14 per family), written for this evaluation |
| Task types | defects, multi-defect debugging, features, feature plus data integration, feature plus fix, combined features, multi-file API, code review with regression test, refactoring, test engineering |
| Agent | one tool-using coding agent harness, identical for every configuration (read, edit, run tests) |
| Acceptance | hidden tests run after the agent finishes |
| Configurations | Claude Opus 5.5 at max and medium effort, Claude Sonnet 5.5 at medium; GPT-6.2 Sol at extra-high and medium, GPT-5.6 Luna at low |
| Premiums | Opus 5.5 max and Sol extra-high, the configurations a cautious user would leave on |
| Design | fully paired: every task on every configuration, 1,176 of 1,176 workflows completed |
| Analysis | preregistered before collection: non-inferiority with a 5-point margin, family-cluster percentile bootstrap (20,000 draws), exact McNemar as a secondary test |
| Output cap | 64,000 tokens per call |

Each project family is the unit of independence: its tasks share a codebase and its defects, so bounds are
clustered by family. The effective sample size is therefore closer to 14 than to 196.

## Every configuration

| Configuration | Accepted | Difference vs premium (95% CI) | Losses / gains vs premium | Cost vs premium | Median model time per workflow |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Opus 5.5 max** (premium) | 190 / 196 (96.9%) | | | | 146 s |
| Opus 5.5 medium | 189 / 196 (96.4%) | −0.5 pp (−4.1 to +2.0) | 3 / 2 | **−95%** | 10 s |
| Sonnet 5.5 medium | 186 / 196 (94.9%) | −2.0 pp (−5.6 to +0.5) | 6 / 2 | −98% | 6 s |
| **Sol extra-high** (premium) | 185 / 196 (94.4%) | | | | 9 s |
| Sol medium | 182 / 196 (92.9%) | −1.5 pp (−4.1 to +1.0) | 4 / 1 | **−38%** | 6 s |
| Luna low | 178 / 196 (90.8%) | −3.6 pp (−6.6 to −1.0) | 8 / 1 | −92% | 8 s |

Opus medium and Sol medium met the 5-point margin; Sonnet medium and Luna low did not. Costs are the known
provider charges per workflow, relative to the premium of the same provider. Model time is the time spent
waiting for the provider, summed over the calls of one workflow.

Most of the Opus saving comes from avoiding overthinking: at max effort Opus produced a median of 2,661 output
tokens per call (p90 16,137), against 236 at medium, for one more accepted task out of 196.

## What Parion learned by itself

The replay uses the workflows above as evidence. For each of the 14 families, Parion sees only the other 13:

1. Every task is described once by a decision model through the library's `SystemOneClient` and
   `DecisionFeaturizer`, using the `SOFTWARE_TASKS_V1` questionnaire (196 of 196 calls succeeded, median
   0.49 s, about 4,600 input tokens each).
2. `GeneralistEngine.calibrate` chooses the policy on the 13 training families, deciding each of their tasks
   with the production code path while holding out one family at a time.
3. `GeneralistEngine.decide` chooses a configuration for each task of the held-out family.
4. The choice is scored with what that configuration really did on that task.

Costs include the decision model whenever the calibrated policy uses it, priced at a public System One list
price of US$ 0.042 per million input tokens (about US$ 0.0002 per task). `Preferences(mode="savings")`.

| Premium | Contract | Policies chosen over 14 folds | Accepted vs premium (95% CI) | Losses / gains | Net cost | Mean model time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Opus 5.5 max | 6 pp (default), t bounds | one rule in 14 (Opus medium 79%, Sonnet medium 21%) | −1.5 pp (−5.6 to +1.5) | 5 / 2 | **−96%** | 232 s → 10 s |
| Opus 5.5 max | 5 pp, t bounds | premium in 12, one rule in 1, per task in 1 | −2.0 pp (−5.6 to 0.0) | 4 / 0 | −13% | 232 s → 202 s |
| Opus 5.5 max | 5 pp, z bounds | one rule in 14 (Opus medium 93%) | −0.5 pp (−4.1 to +2.0) | 3 / 2 | −95% | 232 s → 10 s |
| Sol extra-high | 5 pp, t bounds | per task in 12, one rule in 2 | −2.6 pp (−4.6 to −1.0) | 5 / 0 | **−40%** | 12 s → 10 s |
| Sol extra-high | 5 pp, z bounds | per task in 12, one rule in 2 | −2.6 pp (−4.6 to −1.0) | 5 / 0 | −44% | 12 s → 10 s |

Mean model time is shown here because policies mix configurations; the premium means are 232 s (Opus max) and
12 s (Sol extra-high).

### Reading the Opus rows

All three Opus-medium losses come from a single family. With that family in the training set, the realized
net loss of the one-rule policy in calibration is 5.2 points under Student t bounds, just above a 5-point
margin, so Parion keeps the premium. With the library's 6-point default, or with large-sample z bounds, it
settles on Opus medium for every task. The difference between those rows is the risk contract, not the
method. Only more project families narrow the bound.

### Price of the decision model

Per-task routing pays for the decision model; one rule and the premium do not. On the Sol side, calibration
kept per-task routing up to about US$ 0.25 per million input tokens and switched by itself to one rule (Sol
medium) or to the premium from about US$ 1 per million.

| Decision model, US$ per million input tokens | 0 | 0.042 | 0.25 | 1 | 3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sol extra-high: net cost | −41% | −40% | −34% | −34% | −34% |
| Policy in most folds | per task | per task | per task | one rule | one rule |

## Sensitivity of the primary comparison

| Alternative vs premium | Preregistered bootstrap, lower bound | Bonferroni over 4 comparisons | t with 13 df | Wild cluster bootstrap (Webb), one-sided p vs −5 pp | Without the most influential family |
| --- | ---: | ---: | ---: | ---: | ---: |
| Opus medium | −4.1 | −5.6 | −4.3 | 0.012 | +1.1 pp |
| Sonnet medium | −5.6 | −7.1 | −5.8 | 0.056 | −0.6 pp |
| Sol medium | −4.1 | −5.1 | −4.4 | 0.012 | −0.6 pp |
| Luna low | −6.6 | −7.1 | −6.7 | 0.168 | −2.8 pp |

The wild cluster bootstrap keeps Opus medium and Sol medium non-inferior. A Bonferroni correction over the
four comparisons does not; no multiplicity strategy was preregistered.

## Limits

- **Synthetic, mostly easy tasks.** Acceptance is between 91% and 97%, with 6 to 18 failures per
  configuration. There is little signal about which tasks need the strongest configuration.
- **Few families.** Fourteen independent units. Losses concentrate in a few families.
- **Tuned on the same population.** The questionnaire, margin, neighborhood grid and selection rule were
  chosen while analyzing these tasks. Only a frozen policy on new tasks gives an unbiased estimate.
- **Replay, not live.** Decisions are real; outcomes come from a completed round. Parion has not yet decided
  live on a new workload.
- **One agent, one tool set.** Results may not transfer to other agents, prompts or task mixes.
- **Three tasks with a suspect oracle.** All six configurations failed the same hidden tests on three tasks of
  one family, which points to broken or ambiguous tests. They do not change paired differences.
- **Prices.** Relative costs reflect the tariffs in effect during the round; absolute prices are not published.

Measure on your own workload before relying on these numbers. The evidence format in
[contextual evidence](contextual-evidence.md) is the same one your measurements would use.
