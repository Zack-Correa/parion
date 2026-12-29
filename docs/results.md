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

## Evidence packs (0.3.1)

0.3.1 adds three packs measured with a second, independent method: synthetic task templates run on 29
configurations of models from six providers through one OpenAI-compatible endpoint, graded by code, by the final
state of simulated services, or by a three-judge panel. See [evidence packs](evidence-packs.md) for what each
pack covers.

**Design.** 486 tasks (304 single-turn verifiable, 51 tool-using workflows, 72 open-ended, 59 multi-turn
conversations from MultiChallenge, Scale AI, CC BY 4.0, which no shipped pack describes), on the 25
configurations measured on every one of them. The reference is Claude Opus 5.5 at its default effort. Folds hold
out one task template (68 folds) or one whole family (12 folds); every learned policy sees only the other folds.
Intervals are 95% template-cluster bootstrap intervals of the acceptance difference. Templates repeated across
measurement rounds are held out together, and identical tasks were merged. Templates reserved for a final
validation were never opened.

**Router variants against the reference, by quality contract** (`max_net_loss`; balanced mode):

| Contract | Hold out | Router, defaults | Pack named per application | `experimental=True, pool=True` |
| --- | --- | --- | --- | --- |
| 1 pp | template | reference kept | reference kept | −0.2 pp, 1 regression, −1% cost |
| 3 pp | template | reference kept | +0.0 pp, 6 reg., −41% cost, −6% time | +0.6 pp, 4 reg., −80% cost, −22% time |
| 6 pp (default) | template | −1.2 pp, 6 reg., −2% cost | +0.0 pp, 6 reg., −46% cost, −16% time | **+0.8 pp, 2 reg., −55% cost, −11% time** |
| 3 pp | family | reference kept | +0.6 pp, 2 reg., −17% cost | +0.4 pp, 4 reg., −39% cost |
| 6 pp (default) | family | −1.4 pp, 7 reg., −17% cost, −11% time | +0.0 pp, 6 reg., −41% cost, −12% time | +0.4 pp, 4 reg., −39% cost |

Every acceptance interval of the router variants includes zero; the widest lower bound is −4.1 pp (defaults,
family hold-out, 6 pp). The savings and speed modes give the same picture: with `pool=True`, from −8% to −72% cost.

**Fixed policies.** The fastest configuration within the contract on the training folds lost 4.1 pp (−7.7 to
−0.4) at 6 pp, with 33 regressions. Opus 5.5 at max effort lost 11.9 pp at fifteen times the time (p95 1,250 s
against 50 s), because many long answers ran out of time or tokens. The hindsight best per task would accept
every task at −91% cost: an optimistic bound, not a policy.

**Single domain.** On the single-turn verifiable tasks alone, naming the pack gave +0.0 pp (−2.9 to +3.7) at
−94% cost and −36% time (6 pp contract).

**Compatibility with 0.3.0.** 0.3.0 cannot calibrate this catalog: its pack measures other identities, so it keeps
the reference. On its own pack, 0.3.1 decides exactly as 0.3.0 did: same policy, same scores and every held-out
decision identical across eight catalog × preference settings.

**Limits of this benchmark.**

- The router's guard and pooling were designed after a first look at these folds, so these numbers are not an
  unbiased estimate. The frozen validation on new templates is
  [below](#031-frozen-validation-on-new-templates).
- Templates are synthetic. Many are easy for strong configurations, open-ended work is saturated at the top,
  and the workflow pack has only 5 templates.
- Multi-turn conversations have no shipped pack (4 axes are too few clusters to calibrate), so the router keeps
  the reference on them.
- Costs use illustrative list-price tiers. Seconds include one endpoint's overhead.
- Open-ended acceptance comes from model judges. A sample of 60 of their verdicts was re-checked by a separate
  panel of three models, which agreed on 51 (85%) and was stricter on most disagreements; the judging has not
  been audited by people.

## 0.3.1rc2: the decision mechanism

Same population, catalog, tariffs and folds as the 0.3.1 section above, plus folds that hold out one whole pack
or one measurement round. Everything here is offline and was obtained on the population the changes were
studied on; it is not a substitute for the [frozen validation on new templates](#031-frozen-validation-on-new-templates).

**Why 0.3.1rc1 kept the reference.** Calibrated on all its evidence, the pooled rule's evidence pointed to one
configuration with a net-loss bound of 1.4 pp, but the held-out check of the selection procedure failed at
6.5 pp against a 6 pp contract: in 2 of 64 folds, leaving out the template where a cheaper configuration fails
made that configuration look safe, it was chosen, and it failed on the held-out template. Under a cluster
bootstrap of the calibration data the rc1 rule served the reference in 19% of resamples and four different
configurations in the rest. With simultaneous bounds the served configuration is the same in 76% of resamples
and the reference in 0.3%.

**Router, balanced, 6 pp contract** (acceptance vs reference, 95% interval, individual regressions, cost):

| Hold out | Defaults rc1 | Defaults rc2 | `experimental=True, pool=True` rc1 | `experimental=True, pool=True` rc2 |
| --- | --- | --- | --- | --- |
| template | −1.2 (−3.8 to 0.0), 6, −2% | −0.8 (−4.1 to +2.0), 10, −56% | +0.8 (−0.4 to +2.8), 2, −55% | +0.6 (−1.0 to +2.6), 4, −80% |
| family | −1.4 (−4.1 to 0.0), 7, −17% | −1.0 (−4.3 to +1.9), 11, −54% | +0.4 (−1.1 to +2.4), 4, −39% | +0.4 (−1.1 to +2.4), 4, −39% |
| pack | −1.4 (−4.1 to 0.0), 7, −17% | −1.4 (−4.1 to 0.0), 7, −17% | +0.4 (−1.1 to +2.4), 4, −39% | +0.4 (−1.1 to +2.4), 4, −39% |
| measurement round | −1.0 (−2.9 to 0.0), 5, −10% | −0.8 (−2.8 to +0.6), 6, −21% | −0.6 (−3.0 to +1.9), 9, −61% | −0.2 (−2.1 to +2.0), 8, −80% |

With a stricter 2 pp contract (and 8 pp individual), rc2 with `pool=True` stays between +0.4 and +0.6 pp with 2 to
4 regressions and −25% to −39% cost; its defaults keep the reference on nearly every call.

**What did not add value.** Each of these was compared with the simultaneous global rule under the same folds,
with every threshold chosen inside the training folds:

- per-request nearest neighbours, on local lexical or structural features or on a decision model's features,
  chose locally cheaper configurations and had more regressions in every fold;
- learned segments with their own rules matched the global rule once the number of segments was chosen inside
  the training folds, and were unstable across seeds when it was fixed;
- a selective layer that deviates from the global rule only where local evidence is strong never chose to
  deviate when validated inside the training folds, and lost quality when forced to;
- selective routing at fixed coverage was safe only up to about 25% of requests and was dominated by the
  global rule at every coverage.

**Reasoning effort, one model at a time** (reference: the highest non-max effort, balanced; template folds):

| Model | Global rule | Hindsight bound |
| --- | --- | --- |
| Claude Opus 5.5: default → low | −1.2 pp (−3.1 to +0.9), −20% cost, −28% time | +2.3 pp, −9% |
| GPT-6.1 Sol: extra-high → low | −1.4 pp (−2.6 to −0.4), −53% cost, −66% time | +0.6 pp, −51% |
| Gemini 3.1 Pro: medium → low | −0.4 pp (−1.9 to +1.0), −24% cost | +2.2 pp, −23% |
| Gemini 3.8 Flash: medium → low | −0.4 pp (−2.7 to +1.8), −37% cost | +2.4 pp, −32% |
| Coding pack, Opus 5.5: max → medium | −0.5 pp (−4.1 to +2.0), −95% cost | +1.0 pp, −87% |
| Coding pack, GPT-6.2 Sol: extra-high → medium | −1.5 pp (−4.1 to +1.0), −45% cost | +0.5 pp, −35% |

Claude Sonnet 5.5 and GPT-6.1 Terra lose 2.6 to 4.5 pp at their low effort; GPT-6 Luna keeps medium. Max effort
never paid off: Opus 5.5 at max lost 13.8 pp. Choosing the effort per request from local features helped on two
models (Sonnet, from −4.5 pp to 0.0 pp at −14% cost; Luna, raising effort only where it pays: +3.2 pp at +6%
cost against +7.4 pp at +108% for always raising), but its gains depended on the feature representation, so it
is not part of this release. Raising effort above the reference requires `premium_microusd` above zero.

**Cost of the changes.** Import 54 ms, calibration of the coding pack 0.27 s and a decision 0.7 ms (as in
0.3.1rc1); a router decision 2.9 ms (2.3 ms in rc1) because a veto now looks for an alternative; `preflight()`
0.17 s on the pooled router.

## 0.3.1: frozen validation on new templates

We froze the policies before collecting responses for 360 tasks from 90 new task templates. The evaluation covered
240 verifiable single-turn tasks, 60 tool workflows and 60 open-ended tasks assessed by model judges (never from
the candidate's own model family). Each task ran on seven configurations. We scored the frozen choices against
recorded outcomes. None of these templates had been used to design or calibrate Parion. The sections above are offline replays on the development population; this one is the new validation.

| Policy | Accepted | Acceptance difference vs. reference (95% CI) | Gains / regressions | Estimated cost change | Response time change | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Claude Opus 5.5, default effort | 338/360 | Reference | — | — | — | 75.0 s |
| Default router | 341/360 | +0.8 pp (−2.8 to +4.7) | 12 / 9 | −37% | −12% | 73.7 s |
| Experimental pooled router | 344/360 | +1.7 pp (−2.5 to +5.8) | 17 / 11 | −93% | −23% | 53.0 s |
| Fixed comparator selected on training data | 293/360 | −12.5 pp (−17.8 to −7.8) | 5 / 50 | −54% | −43% | 42.6 s |

Intervals are 95% bootstrap intervals clustered by task template. Gains are tasks the reference missed and the
policy accepted; regressions are the reverse. Response time is the recorded end-to-end time of each task (the
whole workflow for tool tasks) and excludes the router's own decision time, about 3 ms per decision.

Both router policies met the five-percentage-point non-inferiority margin overall. The confidence intervals
include zero, so the study does not establish higher acceptance. The default router used a lower-cost
configuration for single-turn tasks and retained the reference for tool workflows. The experimental pooled
router chose one configuration for all 360 tasks. It recovered 17 reference failures and introduced 11
regressions. This result supports the calibrated global choice in this catalog. The study did not establish an
additional benefit from semantic routing per request.

**By kind of task** (experimental pooled router, net tasks against the reference): verifiable −2 tasks of 240
(−0.8 pp, −5.4 to +3.8), tool workflows +3 of 60 (+5.0 pp, −6.7 to +16.7), open-ended +5 of 60 (+8.3 pp, 0.0
to +21.7). The point estimates stay within the margin in every kind, but the lower bounds for verifiable tasks
and workflows fall below −5 pp, so non-inferiority is established overall, not within each kind.

**The fixed comparator.** The fastest configuration within six points of the reference on the shipped packs was
fixed before the evaluation. On the new templates it lost 12.5 pp. Selection with simultaneous bounds is what
avoided that configuration; the formal test that the pooled router has lower utility than this comparator passed,
partly because the comparator degraded.

**Agentic coding, separately.** 80 new coding tasks in 20 new projects ran on the six configurations of the
coding pack (one workflow of 480 was interrupted by the endpoint and excluded, as preregistered). Opus 5.5 at
medium effort against max: 97.5% vs 96.2% accepted (+1.3 pp, −2.6 to +5.2). GPT-6.2 Sol at medium effort against
extra-high: 100.0% vs 98.8% (+1.2 pp, 0.0 to +3.8). Both met the 5-point margin. GPT-5.6 Luna at low effort was
not shown non-inferior (−5.0 pp, −10.0 to 0.0). Parion's coding decisions are identical to 0.3.0's.

**Limits.** Costs use illustrative tariffs. The tasks were synthetic and measurements came from one endpoint.
The workflow estimate has a wide interval, and the open-ended results rely on model judges. Results may change
with provider, prices or task mix.
