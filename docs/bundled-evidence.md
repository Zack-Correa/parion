# Using historical evidence

Parion can use prior measurements before an application has collected calibration data. The default conservative optimizer serves its reference until local evidence qualifies another configuration. The optional `best_effort` mode can select a lower native reasoning effort on a compatible Python patch workload. It accepts uncertainty about transfer to the current application.

## Select an effort on a new application

```python
from parion import InferenceConfig, InferenceOptimizer, ModelProfile, OptimizationPolicy, Request

def sol(effort):
    alias = "gpt-5.6-sol"
    return ModelProfile(
        effort, alias,
        execution=InferenceConfig("personal-codex", alias, "model_reasoning_effort", effort),
    )

optimizer = InferenceOptimizer(
    reference=sol("high"),
    candidates=[sol("low")],
    workload_scope="my-python-maintenance-v3",
    workload_kind="python_patch",
    rubric="my-upstream-tests-v2",
    policy=OptimizationPolicy(adoption_mode="best_effort", objective="reasoning_tokens"),
)
decision = optimizer.select(Request("Fix the specified Python function"))
print(decision.profile.id, decision.reason)
# low historical_prior:python-patches:unverified_locally
print(optimizer.bundled_evidence["empirical_prior"]["cases"])
# 6
```

Use the host's actual execution descriptor. The example represents the protocol and requested alias used by the original personal harness. An immutable revision, another provider, additional generation parameters or multiple candidate IDs for the same setting prevent this match. The host's workload declaration applies to all requests sent to this optimizer. Use a separate optimizer for a different population. The two recognized workload kinds are `python_patch` and `exact_json`. Hosts using the original scope and rubric can omit the kind. Other hosts can supply their own versioned population and validator.

## What authorizes a selection

* **Conservative** requires local qualification and independent validation. **Exploratory** can adopt under the existing local empirical rules. **Report-only** keeps the reference. Each can inspect the bundled diagnostic.
* **Best effort** may use a historical choice on cold start. Its candidate must satisfy the configured minimum paired sample and gain, with zero observed quality losses and complete acceptance in the registration pairs. Any local calibration takes precedence and subsequent local adoption follows conservative rules. A frozen validation study, active calibration, identity mismatch or recorded rejection of a historical selection suspends historical adoption. A saved best-effort plan retains the rejection even when the serving log is omitted.
* A request with extra capability or output requirements, an incompatible task, input larger than the recorded range, or an output cap below the largest observed candidate output abstains from historical selection. A warm cache with no known owner also abstains. Explicit session pins, hard token envelopes and spending limits still apply. A constraint with no eligible choice raises `PolicyUnsatisfied`.
* For monetary objectives, supply the host's input, cache-read and output prices on each profile. The optimizer reprices the two observed token mixes and requires a positive gain above the policy threshold. For the personal subscription, `reasoning_tokens` and `latency` are directly observed alternatives. Strict workflow guarantees, latency ceilings and incremental fees require local economic or quality evidence.
* `bundled_evidence["empirical_prior"]` reports the source, partition, compatibility, counts, observed gain and abstention reason when applicable. `plan["activated"]` refers to the locally fitted policy. A historical selection is identified by its decision reason. `use_bundled_evidence=False` disables both bundled readers. The application controls inference and can record a result with `observe`.

## What was measured

Six Python changes in the original registration set passed under both Sol efforts. Two changes failed under Luna low and passed under Luna high. On six separate evaluation changes, Sol low and high accepted the same five. The small sample, the original grading scope and unknown backend revisions limit transfer. One evaluation specification omitted a record constraint. The exact-JSON study reused six templates. Its two efforts accepted all twelve held-out inputs and low saved 13 total tokens per acceptance with a slower p95. The pack retains high on that workload.

## Inspecting the corpus offline

```python
from parion.knowledge import historical_observations, historical_studies

counts = historical_studies()
panel = historical_observations()
workshops = panel["secondary"]["workshop_execution"]
```

The compact decision index loads on a compatible initialization. The research archive decompresses only on explicit access. The archive covers 29 studies and has four views of historical evidence.

| View | Unit and interpretation |
| --- | --- |
| `events` | 4,244 individual observations or journal entries and 1,338 dispatch pointers on measured paths. A judge count on a path establishes the number of decisions and does not establish per-decision latency, tokens or a grade. |
| `outcomes` | 2,287 distinct study, partition, case and arm results. Arms may represent a fixed setting or an entire policy. Holdout is historical. The original 12,129 pairwise comparisons reuse these grades. |
| `classifier_examples` | 80 training and 24 validation examples projected onto public SDK task signals and the expected task label. No text or source vocabulary is included. These examples add zero execution records. |\n| `secondary` | Derived classifier accuracy, selector replays and workshop statistics. Includes aggregate external matrix replay. Two additional probes have report-level provenance only. They add no individual rows. |

Identifiers are study-scoped opaque keys. `case` preserves pairing, `arm` preserves configuration within a study, `family` describes known group membership and `path` links contributing dispatches to whole-path outcomes where available. `arm_labels` describes reviewed roles. An unlabeled arm has no transferable deployment mapping. Where recorded, the stimulus key links identical input text across classifier studies. Repeat and revision partitions may share cases with test. Ambiguity, language and rule variants can reuse underlying prompts across studies. Treat separate study namespaces as a privacy boundary rather than an independence claim.

Missing fields mean unknown. `terminal` refers to the recorded event or journal state. Receipt presence and acceptance are separate. Durations are milliseconds unless the field explicitly says seconds. Input accounting is source-native. It includes cached input in the personal pilots and represents ordinary input in the catalog matrix and compute discovery. Reasoning is a component of output. Avoid summing cache with input or pooling different providers' counters without an accounting contract. A grade on a serving turn has a different denominator from a whole-session grade.

The lower-level `Router` still uses its host catalog, contract, optional classifier and affinity policy. The tier and decision-protocol classifiers use different taxonomies. On the matching four-task taxonomy, a fit using only public SDK signals reproduced the local rule result of 13/24 on archived validation. No validated mapping connects their accuracy to a particular executor in a new host catalog. Session records support preserving an existing warm pin and provide no portable per-switch penalty or universal semantic-routing uplift.

## Compare the historical efforts at application prices

Call `optimizer.report(include_history=True)["history"]` in any adoption mode. The
`registration` entry shows the paired sample, gains and losses relative to high,
and each effort's accepted count, token mix and p95. A compatible reference
identifies the study. The report estimates micro-USD per accepted result for
each uniquely matched profile with sufficient host prices. It prices all
measured tokens, including those spent on failed cases, and divides by measured
acceptances. Cache reads use the host's cache-read rate. Prices are per million
tokens. Missing prices produce an unknown estimate. These estimates describe
the historical registration sample with its recorded usage coverage. For
example, Luna lost two high successes on the six paired Python registration
cases. A lower estimated bill can coexist with a quality veto.

`catalog_match.empirical_prior.reason` explains the historical recommendation
or abstention. The active plan, request constraints, local qualification and
serving observations remain authoritative for the application. The history
section adds zero local calibration rows and zero acquisition charges.
`report(include_history=True, text=True)` renders the comparison. The default
report and selection path skip the supplemental report read.

An authorized local installation can carry an additional versioned report
catalog. The same history call discovers it in the installed package data and
returns its population, methods, uncertainties and provenance under
`local_report.catalog`. These studies are reference material across their own
populations. Inspect the source population before interpreting a result.
Standard distributions return `local_report.status == "absent"`. A failed
integrity check returns `"invalid"`. Opting out with
`use_bundled_evidence=False` disables both historical sections.
