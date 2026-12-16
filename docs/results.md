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

The measurements above ship with the library. `examples/pretrained_replay.py` reproduces this section from the
installed package:

1. Every task carries a feature vector from the Jev System One model (`jev-1.14.0`) answering the
   `SOFTWARE_TASKS_V1` questionnaire: 196 of 196 calls succeeded, median 0.19 s, about 820 input tokens each
   (about US$ 0.00003 per task at the US$ 0.042 per million list price).
2. For each of the 14 projects, `GeneralistEngine.calibrate` chooses the policy on the other 13, deciding each
   of their tasks with the production code path while holding out one project at a time.
3. `GeneralistEngine.decide` chooses a configuration for each task of the held-out project.
4. The choice is scored with what that configuration really did on that task.

Costs are recomputed from measured tokens with the illustrative tariffs in the example; same-model effort
comparisons are essentially independent of them. Model time is summed over all workflows, and the saving per
1,000 premium calls divides the total time saved, decision model included, by the premium's total calls.
`Preferences(mode="savings")`, Student t bounds.

### One rule or the premium (no decision model)

| Premium | Contract | Policies over 14 folds | Choices | Accepted vs premium (95% CI) | Cost | Provider time | Saved per 1,000 premium calls |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Opus 5.5 max | 6 pp (default) | one rule 14 | Opus medium 79%, Sonnet medium 21% | −1.5 pp (−5.6 to +1.5) | **−96%** | 45,429 s → 1,882 s | **868 min** |
| Opus 5.5 max | 5 pp | premium 13, one rule 1 | Opus max 93%, Sonnet medium 7% | −1.5 pp (−4.6 to 0.0) | −10% | 45,429 s → 40,984 s | 89 min |
| Sol extra-high | 5 pp | one rule 12, premium 2 | Sol medium 86%, Sol extra-high 14% | −2.0 pp (−4.6 to 0.0) | **−40%** | 2,301 s → 1,295 s | 21 min |
| Sol extra-high | 6 pp (default) | one rule 9, premium 5 | Sol medium 64%, Sol extra-high 36% | −1.0 pp (−2.6 to 0.0) | −29% | 2,301 s → 1,587 s | 15 min |

### Per-task policies allowed to compete (Jev features)

| Premium | Contract | Policies over 14 folds | Accepted vs premium (95% CI) | Cost | Saved per 1,000 premium calls |
| --- | --- | --- | ---: | ---: | ---: |
| Opus 5.5 max | 5 pp | per task 11, one rule 1, premium 2 | −2.0 pp (−5.6 to 0.0) | −45% | 392 min |
| Opus 5.5 max | 6 pp | one rule 14 | −1.5 pp (−5.6 to +1.5) | −96% | 868 min |
| Sol extra-high | 5 pp | per task 12, one rule 2 | −3.1 pp (−5.6 to −1.0) | −39% | 12 min |
| Sol extra-high | 6 pp | one rule 9, per task 5 | −2.6 pp (−5.1 to −0.5) | −42% | 18 min |

### Reading the results

- **One rule carries the value.** Per-task routing with Jev features did not beat one rule on these tasks.
  Where it was chosen, its lower confidence bound fell below a 5-point margin. With these features, per-task
  routing is an option the calibration can choose, not the source of the savings.
- **The Opus result depends on the contract.** All three Opus-medium losses come from one project. With that
  project in training, the held-out loss of the one-rule policy is just above 5 points under Student t
  bounds, so a strict 5-point contract keeps the premium. The library's 6-point default settles on one rule.
  The difference is the risk contract, not the method; only more projects narrow the bound.
- **A looser contract is not always cheaper.** At 6 points a cheaper, riskier configuration enters the rule in
  some folds, and the held-out check rejects that rule more often (Sol: premium kept in 5 folds instead of 2).

### Repricing

Costs in the pack are recomputed from token counts. With the round's own tariffs, token repricing reproduced
the recorded charges within 0.03% for the Anthropic configurations and within 7% for the OpenAI ones (median
0% to 5%); two max-effort workflows include failed calls whose usage was not reported, which slightly
understates the premium's cost.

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
- **Coverage of the pack.** Six configurations of four models on one agent harness. Other models, efforts or
  workloads need your own measurements.
- **Transfer to your workload.** The default pretrained policy applies one rule to every task without reading
  the prompt. Its evidence comes from mostly routine tasks; harder tasks, other domains or other agents may
  behave differently.
- **Separate catalogs.** Results are reported per provider family. A single catalog mixing all six
  configurations was not evaluated, although the pack supports it.
- **One agent, one tool set.** Results may not transfer to other agents, prompts or task mixes.
- **Three tasks with a suspect oracle.** All six configurations failed the same hidden tests on three tasks of
  one family, which points to broken or ambiguous tests. They do not change paired differences.
- **Prices.** Relative costs reflect the tariffs in effect during the round; absolute prices are not published.

Measure on your own workload before relying on these numbers. The evidence format in
[contextual evidence](contextual-evidence.md) is the same one your measurements would use.
