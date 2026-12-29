# Changelog

## 0.3.1

The stable release of the 0.3.1 candidates. The decision logic, packs and defaults are those of 0.3.1rc2.

- Added independently calibrated evidence packs and a router that can select a pack from the request structure.
- Added preflight reports to inspect calibrated choices before serving requests.
- Changed candidate selection to use simultaneous bounds and pessimistic ranking by default. When a guard vetoes
  the leading rule, the router considers eligible alternatives.
- Added explicit configuration equivalence checks for evidence portability. The caller must establish
  equivalence for the target deployment.
- Frozen validation on 360 tasks from 90 new templates: the default router accepted 341 tasks versus 338 for the
  reference at 37% lower estimated cost; the experimental pooled router accepted 344 at 93% lower estimated
  cost. Both met the 5-point non-inferiority margin overall. Agentic-coding decisions are unchanged from 0.3.0.
  See [results](docs/results.md#031-frozen-validation-on-new-templates).

## 0.3.1rc2

0.3.1rc1 kept the reference everywhere on its held-back validation. This release finds out why and fixes the
decision mechanism, without loosening any quality contract.

- **Simultaneous selection (new default).** Choosing the cheapest of many configurations that each pass their
  own bound rewards the one whose estimate was lucky. Every configuration's bound now holds for all candidates
  at once (Sidak), and candidates are ranked with their acceptance at its lower bound.
  `Preferences(selection="per_candidate", ranking="expected")` restores the 0.3.0 and 0.3.1rc1 behaviour. On the
  `agentic-coding-v1` pack every decision is unchanged.
- **Alternatives after a veto.** When a pack vetoes the rule the deciding pack chose, the router now serves the
  best rule that every pack describing the call admits (`vetoed_rule_replaced`); it keeps the reference only when
  none remains.
- **Preflight.** `GeneralistEngine.preflight()` (`PolicyReport`) and `PackRouter.preflight()` (`RouterReport`)
  report, before any traffic, what the installed policy serves for each kind of call, its coverage, why every
  other configuration is blocked, how the calibration folds chose and whether the policy keeps the reference by
  construction. `ContextualCalibration.fold_choices` records the folds' choices.
- **Portable evidence.** `parion.portability`: `check_equivalence` compares a measured configuration with a
  native deployment on probe tasks (model and generation parameters must be identical; effort semantics are
  checked on output tokens and verdicts; latency is rescaled). A passing check becomes an `Equivalence`, accepted
  by `match_pack`, `compatible_packs`, `packaged_evidence`, `GeneralistEngine.pretrained` and
  `PackRouter.pretrained` (`equivalences=`). Exact identity matching is unchanged. [Portable evidence](docs/portable-evidence.md)
- **Effort only.** Registering one model's efforts makes the packs choose its reasoning effort without changing
  model; `examples/effort_only.py`.

Tested and not shipped: per-request neighbourhoods, learned segments, a selective layer over the global rule and
an internal classifier's features did not add validated value across models; per-request effort selection helped
on two model families only. See [results](docs/results.md#031rc2-the-decision-mechanism).

## 0.3.1rc1

Parion now ships evidence for more than agentic coding, and applies each kind of evidence only where it belongs.

- **Three new packs.** `single-turn-verifiable-v1` (stable: 670 tasks, 53 templates, 29 configurations),
  `agentic-workflows-v1` (experimental: 55 tool-using workflows, 5 templates) and `open-ended-judged-v1`
  (experimental: 77 judged tasks, 7 templates). No task text, no prices, each file pinned by SHA-256.
  `agentic-coding-v1` is unchanged. [Evidence packs](docs/evidence-packs.md)
- **`PackRouter`.** One engine per pack, each calibrated on its own pack. A call is decided only by the packs
  that describe it, either the one the host names or the ones its shape selects (tools required, conversation
  continued). No prompt is classified. Packs that disagree keep the reference. Experimental packs act as
  guards: they can veto a rule but never enable one. `experimental=True` lets them decide too, and `pool=True`
  calibrates one rule on every deciding pack together, still with per-pack vetoes.
- **Discovery.** `available_packs`, `compatible_packs`, `match_pack` (`PackMatch`), and packaged pack IDs
  accepted by `read_pack`, `pack_info`, `packaged_evidence` and `GeneralistEngine.pretrained`.
- **Paired populations.** A pack whose configurations were measured on part of its tasks loads the largest
  paired population, never looking at outcomes; `keep=` keeps a sparse configuration anyway.
- **Any evidence pack** (from the unreleased work since 0.3.0): `read_pack` checks a file or dict; a pack
  without feature vectors calibrates the reference and one global rule; `vectors=` supplies features.
- **Faster, same decisions.** A global rule or a kept reference is assessed once per held-out cluster
  during calibration and once when serving: on the coding pack, calibration drops from 0.47 s to 0.27 s and a
  decision from 1.9 ms to 0.7 ms. Every decision is unchanged.
- **`Choice.packs`** names the packs behind a routed choice.

Results: [evidence packs (0.3.1)](docs/results.md#evidence-packs-031). The router's guard and pooling were
designed on the same benchmark they are reported on; a frozen validation on held-back templates is pending.

## 0.3.0

Parion now does one thing: choose the model and reasoning effort for each task of an agent workflow from
measured evidence, under a quality contract and a durable budget, and it ships that evidence.

- **Pretrained.** `GeneralistEngine.pretrained` calibrates on the packaged `agentic-coding-v1` evidence (196
  agent tasks, 14 projects, six configurations) with your tariffs, locally and with no inference.
- **Self-calibrating contextual evidence.** The engine decides held-out projects with its own gates and
  utility and serves the simplest qualifying policy: the reference, one rule for every task, or per-task
  routing with any System One decision model.
- **Identity-bound, repriceable evidence**, a smaller SDK (9 modules, no required dependencies), a durable
  budget ledger and documentation built around reproducible results.
- Since rc2: the PyPI description reflects the pretrained path and the one-rule Sol result, the evidence
  encoding example passes identities, assessing evidence before repricing raises a descriptive error, and the
  documentation states when the packaged evidence transfers to a workload.

Details of the release candidates follow. [Migration from 0.2](COMPATIBILITY.md) · [Results](docs/results.md)

## 0.3.0rc2

- **Pretrained.** The library ships the measured evidence behind the published results (`agentic-coding-v1`:
  196 agent tasks, 14 projects, six configurations, Jev feature vectors, token counts; no task text, no
  prices). `GeneralistEngine.pretrained` matches your deployments by exact identity, reprices with your
  tariffs and calibrates locally in well under a second, with no measurement campaign and no inference.
  `packaged_evidence` and `pack_info` expose the same pack. [Getting started](docs/getting-started.md)
- **Identity binding.** `ContextualEvidence(identities=...)` states what each configuration was measured on;
  the engine refuses evidence measured on another model, revision, effort or generation parameters.
- **Repricing.** `Observation` records input, cache and output tokens; `ContextualEvidence.reprice` recomputes
  costs with host tariffs, and `rename` maps configuration IDs to host profile IDs.
- **Fixes.** The reference is always assessed, so a neighborhood from too few clusters keeps the reference
  instead of failing calibration or a decision. Identity checks read decoded JSON responses. A single-cluster
  variance no longer divides by zero. Calibration counts an unmeasured choice as a failure
  (`PolicyScore.unmeasured`) and computes the one-standard-error gap with per-task weights.
- **Results.** Published replay numbers now come from the packaged evidence and are reproducible with
  `examples/pretrained_replay.py`, including model time saved per 1,000 premium calls.
  [Results](docs/results.md)
- **Docs.** Decision-model spending in the ledger, packaged evidence, and wording that describes estimated
  bounds rather than guarantees.

## 0.3.0rc1

Parion now does one thing: choose the model and reasoning effort for each task of an agent workflow from
measured evidence, under a quality contract and a durable budget.

- **Contextual evidence.** A versioned questionnaire answered by any System One decision model describes each
  task. `ContextualEvidence` estimates every configuration from paired workflow outcomes in a local, shrunk or
  global neighborhood, with cluster-robust bounds and a Student t multiplier for the effective number of
  clusters. `SystemOneClient` and `DecisionFeaturizer` call the decision model through a host-supplied HTTP
  client with retries, `Retry-After` and credential refresh. [Contextual evidence](docs/contextual-evidence.md)
- **Self-calibration.** `GeneralistEngine.calibrate` decides held-out clusters of the evidence with the
  engine's own gates, utility and per-workflow costs, charges the decision model only to per-task policies,
  and serves the simplest qualifying policy within one standard error of the best: the reference, one rule
  for every task, or per-task routing. `engine.needs_features` tells the host when to call the decision model.
- **Results.** On 1,176 measured workflows, Opus 5.5 medium matched max effort within the 5-point margin at
  95% lower cost and 146 s → 10 s median model time; in a leave-one-project-out replay Parion discovered that
  rule by itself (6-point default) and routed per task against Sol extra-high for 40% lower net cost.
  [Results](docs/results.md)
- **Smaller surface.** Removed the earlier optimizer, maintenance policy, router, registry, evaluation suites,
  experimental estimators and command-line tools (no external users). The package has 8 modules and two small
  data files. [Migration](COMPATIBILITY.md)
- **Ledger.** Direct tests for reservations, settlement, overruns, two-phase dispatch and cancellation.
  Existing databases open unchanged.
- **Documentation.** New README, getting started, decision engine, serving and budget, and results guides.

## 0.2.0

- Adds an opt-in pretrained maintenance policy for the supported model, efforts and workload. The Responses adapter executes its choice under a budget reservation.
- Adds bundled evidence inspection, host-priced maintenance comparisons and optional scoped calibration. Existing applications can continue using conservative local qualification.
- Packages the verified RC4 runtime and evidence resources as version 0.2.0. The review guide records the grouped replay, comparators, individual quality losses and transfer limits. [Release review](https://github.com/Zack-Correa/parion/blob/release/v0.2.0/docs/release-review.md)

## 0.2.0rc4

Opt in to a bundled maintenance utility policy with host pricing, paired quality limits
and bounded latency premiums. The Responses adapter executes the selected effort.

## 0.2.0rc3

- Bundled paired maintenance evidence and added host-priced calibration planning for
  scoped repairs and regression fixtures. The ordinary quote retains its full catalog.
  An explicit planning call can prepare a two-profile local calibration.
- Added representative, stress and complete-triple tariff scenarios. The resource
  preserves missing usage and observed functional regressions. Serving admission
  and the registered selectors retain their existing contracts.

## 0.2.0rc2

- Added an optional historical section to structured and text optimizer reports.
  Compatible registrations show measured quality changes and host-priced effort comparisons.
  Authorized local report catalogs are loaded on demand with an integrity check.
- The three distributed evidence resources retain their RC1 checksums. Selection,
  calibration, conservative admission, and best-effort boundaries follow RC1.

## 0.2.0rc1

- Bundle historical evidence and an offline, opt-in best-effort reasoning policy for compatible workloads.
- Expose deidentified research observations and preserve local qualification and request constraints.

## 0.1.0

- Reconciles cancellation before the serving executor starts and preserves outstanding charges after handoff.
- Schedules new calibration journals across case and configuration pairs, while resuming earlier journals in their original order.
- Reports whether penalized p95 reflects slow successes, failures at or above the penalty, or tied outcomes.

First stable package release (beta-stage API). Includes the rc1 capabilities below, updated package metadata, installation and serving documentation, consistent session terminology, and release CI.

## 0.1.0rc1

- Introduces the `parion` package and command-line tools for local inference configuration selection. The default optimizer compares fixed configurations on a versioned workload and rubric.
- Adds report-only, exploratory and conservative adoption modes. Conservative downgrades require independent validation of the frozen plan. Quality admission uses paired outcomes and declared independent clusters.
- Adds bounded replay-safe calibration, compatible evidence import and local plan persistence. Serving can reserve a shared purse before dispatch, retain unknown liabilities and record authoritative overages.
- Reports calibration, validation, serving observations and equal-output economic projections. Workflow overrides, KNN, hybrid estimators and adaptive recovery are experimental.
- Provides offline same-model reasoning, cross-model, conservative holdout and transactional host examples. Uses the general `RoutingSession` name and retains the deprecated `BrainstormSession` alias. [Migration guide](COMPATIBILITY.md)
