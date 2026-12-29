# Contextual paired evidence

Parion can decide each task from the measured outcomes of the most similar tasks. The host describes a
task with a fixed questionnaire answered by any decision model. The answer probabilities form the
task's feature vector. The engine finds measured neighbors in that vector space and compares every
configuration with the habitual reference on those neighbors.

The policy is not told whether to switch per task, to settle on one configuration or to keep the
reference. Before serving, the engine calibrates itself: it decides held-out clusters of the evidence with
its own decision procedure and keeps the simplest policy that does as well. A fixed configuration, or
the reference, is a legitimate outcome discovered from data.

## Flow

```text
task text ──► DecisionFeaturizer ──► Embedding("<questionnaire>@<provider>")
                 (any decision model)                │
measured tasks ──► ContextualEvidence ◄──────────────┘  neighborhood: local, shrunk or global
                         │
                         ▼
GeneralistEngine.calibrate ──► policy (reference | global | local) ──► needs_features?
                         │
                         ▼
GeneralistEngine.decide / serve(features=...) ──► quality gates ──► utility ──► configuration
```

1. **Questionnaire.** `Questionnaire` holds up to 16 bounded questions: yes/no statements (`noul`),
   pick-one (`choice`) and ordered scales (`score`). `SOFTWARE_TASKS_V1` covers work type, number of
   changes, files touched, difficulty, interacting changes, edge cases, data handling, specification
   precision, test work and expected model need. Change the ID whenever any question or option changes.
2. **Featurizer.** `DecisionFeaturizer(client, provider=...)` sends the task text and the questionnaire to
   a decision model and returns an `Embedding` in space `"<questionnaire id>@<provider>"`.
   `SystemOneClient` speaks the System One contract (`state` plus questions keyed by name), which System One models such
   as Jev accept. Any other provider plugs in by implementing
   `async answers(state, questions) -> (answers, usage)`. The client:
   - retries 408, 429 and 5xx responses and transport errors with backoff;
   - honors `Retry-After`, in seconds or as a date;
   - refreshes credentials once after a 401, when a retry remains;
   - validates every probability.

   A failed task cancels the other requests of its batch. The library never opens a network connection
   itself: the host passes the HTTP client and credentials.
3. **Evidence.** `PairedCase` records one task's cluster (tasks from the same project are not
   independent), an `Observation` per configuration (acceptance, charged cost, elapsed seconds, inference
   calls and token counts for the whole workflow) and, optionally, its text. `identities` states the exact
   `InferenceConfig` each configuration was measured on; the engine refuses evidence whose identity differs
   from the registered deployment. With token counts, `reprice(tariffs)` recomputes every cost with your
   tariffs, and `rename(mapping)` maps configuration IDs to your profile IDs. The text is needed only to
   re-encode the case with another provider: `ContextualEvidence.encode(cases, featurizer,
   reference=...)` re-encodes the reference tasks once with the host's own decision model, so the same
   evidence serves any current or future provider. Evidence distributed with vectors for one space can
   omit texts. Vectors from different spaces are never compared.
4. **Assessment.** `ContextualEvidence.assess(features, neighborhood)` reports, per configuration:
   - acceptance rate;
   - an upper bound on the net paired loss against the reference, `acceptance(reference) − acceptance(config)`;
   - an upper bound on the rate of tasks the reference passes and the configuration fails;
   - mean charged cost and elapsed seconds per workflow, and seconds and output tokens per call.

   A `Neighborhood` says which cases describe the task. `Neighborhood()` uses every case: one rule for all
   tasks, which needs no features. `Neighborhood(k)` uses the `k` nearest cases by cosine similarity after
   standardizing each dimension (with a floor on its spread). `Neighborhood(k, prior)` shrinks that local
   estimate toward the global one with weight `prior / (covered + prior)`. All estimates are weighted means
   of paired outcomes. Bounds use a cluster-robust variance and a Student t multiplier for the effective
   number of clusters, `1 / Σ (cluster weight)²`, never below `z = 1.96`. A configuration gets no estimate
   when it was measured on less than `min_coverage` (80%) of the neighborhood or when the weighted evidence
   spans fewer than `min_clusters` effective clusters.
5. **Decision.** `GeneralistEngine(..., contextual=evidence)` must be calibrated (next section) before it
   decides with contextual evidence. Contextual estimates then replace every transferred estimate,
   reference included, so all candidates are judged on one basis: the whole measured workflow. The existing
   gates apply: `Preferences.max_net_loss` against the net bound and `max_individual_loss` against the
   individual bound. Among admissible candidates the usual utility chooses: cost, plus failure value times
   failure rate, plus time value times seconds, all per workflow. A candidate without contextual evidence
   is excluded with `insufficient_contextual_evidence`. An engine without contextual evidence, or not yet
   calibrated and called without `features`, behaves exactly as before.

## Calibration: the engine picks its own policy

`engine.calibrate(call_for, decision_cost_microusd=..., decision_seconds=...)` decides which policy to
serve. The candidates are: keep the reference; one global rule; and local neighborhoods
(`DEFAULT_NEIGHBORHOODS`: k = 20, 40 and 80, each purely local and shrunk with `prior=20`). For each
candidate, every cluster of the evidence is held out in turn. The evidence is standardized on the other
clusters only, and the engine decides each held-out task with its own `_plan`, the same preferences, gates,
utility and catalog it serves with. Each decision is scored with what the chosen configuration really did
on that task. Local policies also pay the decision model's cost and latency per task; the global rule and
the reference need no decision model.

A policy qualifies when its realized net and individual losses against the reference, bounded the same way
as the evidence, stay within `max_net_loss` and `max_individual_loss`. The reference always qualifies. A
choice whose configuration was never measured on that task counts as a failure at the reference's cost, so
every policy is scored on the same tasks (`PolicyScore.unmeasured` reports how many).
Among qualifying policies the engine serves the simplest one whose utility loss is within one cluster-level
standard error of the lowest. A more complex policy must beat a simpler one by more than noise. The order
of simplicity is: reference, global rule, then local neighborhoods from the largest and most shrunk to the
smallest and purely local.

`engine.calibration` reports the served policy and every candidate's `PolicyScore`: realized acceptance,
net and individual bounds, cost and seconds per workflow including the decision model, utility loss and
its standard error against the best. `engine.needs_features` is true only for a local policy. Otherwise the
host skips the decision model and calls `decide` or `serve` without features. When the calibration keeps
the reference, other candidates are excluded with `calibration_kept_reference`.

Calibration and serving now share one objective, one risk contract and one unit, so the policy chosen
offline is the one that maximizes the consumer's utility at run time, within the measured evidence.

## Cost of the decision model

The decision model runs once per task, only when the calibrated policy is local. Pass its price per task
to `calibrate`: tokens per classification times the provider's input price, plus output. In the replay
below, a classification used about 4,600 input tokens and 12 output tokens and took a median of 0.49 s.
System One providers bill the task text once per question, so the token count grows with the number of
questions. At a public System One list price of US$ 0.042 per million input tokens (output free), that is
about US$ 0.0002 per task.
When the reference itself costs about a cent per workflow, a few dollars per million input tokens is
enough to make the decision model cost more than local routing saves. The calibration then settles on
the global rule or the reference.

## Distribution, cold start and privacy

- **Encoding the evidence once.** Re-encoding N evidence tasks costs N decision-model calls (902,000 input
  tokens for the 196 tasks below). Report this cold cost apart from the recurring per-task cost. A host
  can ship vectors for an authorized space instead, with texts left out.
- **Cold start.** Without evidence, or before calibration, the engine serves with its transferred
  estimates, as before. No consumer calibration is mandatory.
- **Privacy.** The decision model receives the task text, truncated to `max_chars` (8,000 by default).
  Only send text the host is allowed to send to that provider. Distribute evidence texts only when they
  are authorized and sanitized.
- **Versioning.** The questionnaire ID and the provider form the vector space. Changing a question, an
  option, its order or the provider means a new space and new vectors.

## Session use

The evidence measures whole workflows. Encode the task once, on the first turn, and pass the same
`features` on every turn of that task, with `allowed={choice.profile.id, reference}`. The engine always
evaluates the reference, so it must stay authorized. The same features give the same neighbors, so the
choice is stable unless the reference becomes the only admissible option, for example after a failed turn.
The evidence was collected with one configuration per workflow; it does not support switching
configurations in the middle of a task.

```python
featurizer = DecisionFeaturizer(SystemOneClient(url=URL, model=MODEL, http=http, headers=auth),
                                provider="my-decision-model")
evidence = await ContextualEvidence.encode(cases, featurizer, reference="premium/max",
                                           identities={p.id: p.execution for p in measured_profiles})
engine = GeneralistEngine(deployments, reference="premium/max", max_output_tokens=64000,
                          preferences=Preferences(mode="savings", max_net_loss=0.05), contextual=evidence)
engine.calibrate(lambda case: Invocation(prompt_for(case), required={"tools"}),
                 decision_cost_microusd=DECISION_PRICE, decision_seconds=0.5)

features = await featurizer.features(task_text) if engine.needs_features else None
choice, receipt, session = await engine.serve(task_text, session=session, ledger=ledger,
                                              attempt_id="t1", features=features)
# later turns of the same task:
await engine.serve(next_prompt, session=session, ledger=ledger, attempt_id="t2",
                   features=features, allowed={choice.profile.id, "premium/max"})
```

## Packaged evidence

The default pack is `agentic-coding-v1`: 196 agent tasks in 14 projects measured on six
configurations, with Jev (`jev-1.14.0`) feature vectors, token counts and no task text or prices.
`packaged_evidence(deployments, reference)` matches your deployments by exact identity, renames the
configurations to your profile IDs and reprices them with your tariffs; `GeneralistEngine.pretrained` does that
and calibrates. `pack_info()` lists what is covered.

Other packs load the same way. `read_pack(path)` checks a pack file (`.json` or `.json.gz`, same layout) and
`pack=` passes it to `packaged_evidence`, `pack_info` or `GeneralistEngine.pretrained`. A pack without feature
vectors supports the reference and one global rule only. To let per-task policies compete, encode the pack's
task texts with your decision model and pass `vectors={case_id: Embedding(...)}` with that model's space as
`decision_space`. Parion 0.3.1 ships more packs and a router that applies each one only to the calls it
describes: see [evidence packs](evidence-packs.md).

## Measured behavior

On the packaged evidence, the calibrated engine settled on one rule, Opus medium instead of Opus max for most
tasks, at the library's 6-point default (−96% cost, 868 minutes of model time saved per 1,000 premium calls),
kept the premium under a strict 5-point contract with Student t bounds, and chose one rule against Sol
extra-high (−40% cost). Per-task policies with Jev features were allowed to compete and did not beat one rule.
[Full results, method and sensitivity](results.md)

**Limits.** These are 196 synthetic tasks with a bounded set of failures. The questionnaire, margin,
neighborhood grid and the one-standard-error rule were chosen while analyzing this population; only a
frozen policy on new tasks gives an unbiased estimate. The result shows that the flow can rediscover a
fixed rule and exploit per-task differences. It is not proof of value on another workload. That needs a
new population with Parion deciding live against the habitual reference. Decision-model probabilities
are used as features, not as calibrated risk. A provider's answers can shift with option order or
wording, which is one more reason to keep each questionnaire version and provider in its own space.
