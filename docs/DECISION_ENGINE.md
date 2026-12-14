# How Parion chooses and executes a configuration

## From prompt to requirements

The host registers a habitual reference, alternatives, revisions, native execution settings, tariffs, capacities and transports. The caller can send a string through `GeneralistEngine.serve` or supply an `Invocation` containing history or equivalent provider-native inputs. The same method handles each workflow stage.

Local features capture construction, reasoning, planning, quantitative work, precision, synthesis and dependencies. The vector also includes bounded log input length, multi-turn context and tool use. A short continuation with no recognized objective can borrow the preceding user instruction. Only feature extraction limits the amount of text inspected. The complete supplied transcript goes to the chosen adapter. Lexical features can miss paraphrases or languages, and do not measure the severity of a particular business failure.

## Where the knowledge comes from

The historical inventory covers 29 studies, 5,584 traceable attempts, 4,244 individual records and 12,129 derived pairings. Pairings reuse observations. They are not independent samples. For this implementation the 58 primary and 11 supplemental source files in the recovered manifest matched their recorded digests.

| Source | Runtime contribution | Transfer boundary |
| --- | --- | --- |
| Earlier decision questions and local classifiers | Multiple task axes, instruction versus context, cheap local first pass | The earlier fitted classifier did not improve the SDK taxonomy in the recovered validation set. Its private vocabulary and weights are excluded. |
| Broad catalogs, graded programs and computation paths | A study-balanced prior on quality, elapsed time and directional disagreement between comparable arms | In each study, estimate arm competence using other items. Keep cases with at least two arms graded at least 75% on those other items. Aggregate one vote per case and retain supported category cells. The packaged prior covers 128 case contributions in 13 cells. It cannot identify a new deployment. |
| Original graded software paths | Seven centroids, 77 matched single-turn tasks, four host-declarable compute roles | Requested High, Medium, Low and the smaller direct model in one historical catalog. The host must explicitly attest a comparable role for each native configuration. Quality, average metered output and recorded time are weak transfer estimates. The published resource includes previously held-out data. |
| Original Python patches and structured transformations | Six requested-identity profiles, with paired quality and available input, cache, output and elapsed measurements | Provider namespace, requested deployment, revision binding, native effort and request characteristics must match. Incomplete billing and missing pairs remain visible in the empirical report. |
| RC4 maintenance | Paired functional risk and four metered token classes for ten populations | Single-turn, matching requested model and effort, compatible parameters and the 1,600-token output cap. Ordinary repair or fixture language and optional identifiable language can select a cohort. Language matching is case-insensitive. |
| Affinity, recovery, cache and multi-step studies | Explicit contracts for cache reuse, switching, billing and failure handling | Measurements from unmatched model identities or contingent trajectories cannot price a new deployment’s retry or predict its cache hit. A host can supply a measured handoff overhead or confirmed prefix. |

The compressed historical archive remains available for inspection. Runtime selection reads small digest-verified numeric resources. It sends no prompt to an external classifier or embedding service. The archives and priors contain no newly added raw prompts, outputs, private alias maps or commercial tariff tables.

## Candidate estimates

1. A provider adapter prepares the entire request locally. An unrepresentable contract, unapproved configuration, missing price, inadmissible context or unaffordable bound produces an exclusion reason.
2. Retrieve neighboring historical **requirements**, using root-mean-square feature distance. For the broad prior, take up to three nearby cells per study, weight by limited support and inverse squared distance, and shrink 25% toward that study’s broader mean. Then weight represented studies equally. The computation-role estimator also shrinks its three local centroids toward a population estimate. A sufficiently distant request receives no role estimate.
3. For a matching maintenance request, use its specialized cohort. Otherwise use comparable host, family or local signals when supplied, matching their example requirements if present. Up to five signals contribute according to sample support, distance and source. One task-prior pseudo-observation regularizes quality. Requested-identity neighborhoods, explicitly mapped computation roles and host-declared capability peers offer progressively weaker cold-start paths. An unprofiled alternative with no applicable relation receives an insufficient-evidence reason.
4. Each candidate reports expected acceptance, time where supported, cost, uncertainty allowance, available paired loss estimates and consumption basis. Metered populations use their observed means. Transfer may use the host’s input bound plus a historical output estimate. A capability peer with no output estimate uses its full output envelope. This can be conservative. Pooled peer latency cannot fund a premium by comparison with a differently sourced timing measurement.
5. Local paired evidence binds to the full reference profile. It can replace an unpaired worst-case regression estimate when local signals apply. The paired allowance uses two symmetric task-prior pseudo-observations and one posterior standard deviation. The allowance expresses a policy choice, not a calibrated guarantee on another population.

The policy gives consumer measurements a role without requiring a registration campaign. Host and family predictions are declarations. The host owns functional comparability, native role mapping and adapter support. Exposing an effort named “high” on two providers does not establish equivalence.

## Quality, price and time

The balanced default allows estimated net loss up to six percentage points and individual regressions up to sixteen points. These operational limits apply to population estimates. The host may tighten them or assign a larger value to a failed result. The engine evaluates the reference’s expected failures too.

Candidates must satisfy the quality gates, the authorized expected premium, the request ceiling and the remaining session balance. The Pareto comparison uses estimated failure probability, monetary cost and elapsed time. With missing latency, a time-sensitive comparison needs evidence for both candidates. Among comparable frontier candidates the engine minimizes

```text
expected microdollars
+ microdollars per second × expected elapsed seconds
+ microdollars per failed result × expected failure probability
```

The default failure value is 5,000 microdollars. Raw time includes neither a synthetic deadline for a failed result nor an implicit retry. Savings uses zero time value and zero spending premium. Balanced and speed value time at 200 and 1,000 microdollars per second. Expected premiums require explicit authorization. A tie favors the reference. A decision exposes the frontier, exclusions, expected utility difference and the hard reservation as separate fields.

## Sessions and native execution

Reuse is valid only for the same attested configuration and revision, a successful preceding turn, and a host-confirmed reusable prefix. A switch may add a declared handoff time and fee. The declared fee enters the reservation and settlement once. Unknown provider charges keep the full reservation. Comparison is sequential and myopic. The engine does not predict the critical path of a parallel workflow.

The SQLite ledger atomically claims the durable attempt and its maximum before invoking the provider. A duplicate attempt cannot dispatch. The host supplies an async client with retries disabled and reconciles authoritative costs. A mismatched returned identity is billed and quarantined by that engine instance. Explicit revision aliases are host attestations. A missing identity cannot establish a warm session. Share registration invalidations at the host level when using multiple processes.

The Responses adapter supports native reasoning effort. The Messages adapter supports declared manual thinking budgets or adaptive thinking with a native output effort. Rich transcripts require explicit per-provider representations. Missing tools, formats or media cause an exclusion. Streaming needs a custom adapter that accounts for the complete stream. The engine returns the original response. It never executes a tool on behalf of the model.

A failed validation can disfavor that configuration on the next dependent turn. The generalist entry point sends one provider attempt per authorization. A follow-up requires its own attempt and budget. The older SDK also exposes a separately qualified composite-recovery interface. [Serving details](serving.md) · [Runtime implementation](../src/parion/generalist.py) · [Measured scope](PRODUCT_RESULTS.md)
