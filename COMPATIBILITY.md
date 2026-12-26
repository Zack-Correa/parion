# Compatibility and migration

Parion 0.3 targets CPython 3.11–3.14 and uses only the standard library at runtime. The optional `http` and
`openai` extras install client libraries for your own transports.

## Upgrading from 0.3.0

0.3.1 is additive. `GeneralistEngine.pretrained`, `packaged_evidence` and `pack_info` keep their defaults (the
`agentic-coding-v1` pack) and decide exactly as in 0.3.0. New: `PackRouter`, `available_packs`,
`compatible_packs`, `match_pack`, packaged pack IDs wherever a pack is accepted, `keep=` for sparsely measured
configurations, and `Choice.packs` (empty outside the router). Packs whose configurations were measured on only
part of their tasks now load the largest paired population instead of passing the partial coverage to the
evidence; complete packs, such as `agentic-coding-v1`, are unaffected.

Candidates are now chosen with simultaneous bounds and pessimistic ranking (`Preferences.selection` and
`Preferences.ranking`). On `agentic-coding-v1` every decision is unchanged; on your own evidence,
`Preferences(selection="per_candidate", ranking="expected")` restores the 0.3.0 selection.

## Upgrading from a 0.3.1 release candidate

0.3.1 is 0.3.1rc2 with a new version number and documentation: the code and packs are unchanged.

From 0.3.1rc1, 0.3.1rc2 is additive in its API. Two defaults change how evidence is used: `Preferences.selection` is
`"simultaneous"` and `Preferences.ranking` is `"pessimistic"`. Pass `selection="per_candidate", ranking="expected"`
to reproduce 0.3.1rc1 decisions exactly. On the `agentic-coding-v1` pack both settings decide identically. The
router now replaces a vetoed rule with the best admitted one (`Route.reason == "vetoed_rule_replaced"`). New:
`preflight()` on engines and routers, `ContextualCalibration.fold_choices` (a field with a default), and
`parion.portability` with `equivalences=` wherever a pack is matched.

## Upgrading from 0.2

0.3 narrows Parion to one product: `GeneralistEngine` with contextual evidence, the durable ledger and native
adapters. The earlier entry points had no external users and were removed rather than deprecated.

| Removed in 0.3 | Use instead |
| --- | --- |
| `InferenceOptimizer`, `OptimizationPolicy`, `Workload`, `Outcome`, calibration receipts and reports | `ContextualEvidence` with `PairedCase` / `Observation`, and `GeneralistEngine.calibrate` |
| `UtilityPreferences`, the pretrained maintenance policy, `serve_maintenance_response` | `Preferences` and `GeneralistEngine.serve` |
| `Router`, `Policy`, `Classifier`, `RoutingSession`, `BrainstormSession`, `Request`, `Catalog`, `Measurement`, `Task` | `GeneralistEngine`, `Invocation`, `Session`, `ModelProfile` |
| `BudgetedRouter`, `serve_budgeted` | `GeneralistEngine.serve` with `SessionBudgetLedger` |
| `Registry`, evaluation suites, `FlowPolicy`, `parion.experimental`, `parion-replay`, `parion-profile` | measure your workflows and build `ContextualEvidence` |
| `ModelProfile` fields `description`, `strengths`, `measurements` | describe tasks with a questionnaire and measure configurations instead |

`PolicyUnsatisfied` now derives from `ValueError` directly and lives in `parion.budget` (exported as
`parion.PolicyUnsatisfied`). Existing `SessionBudgetLedger` databases open unchanged.

## What an identity means

A profile ID names a configuration; give each effort variant its own ID. The revision names the deployment or
immutable backend version. `InferenceConfig` holds the provider, deployment, native effort key and value, and
scalar generation parameters. The same effort name on two providers says nothing about comparable compute or
quality.

A contextual feature space is `"<questionnaire id>@<provider>"`. Change the questionnaire ID whenever a
question, option or option order changes, and treat a new decision model as a new space: vectors from
different spaces are never compared, so re-encode the evidence.

## When a provider changes a model

If a receipt reports a different identity than the one selected, the engine raises `IdentityMismatch` and
quarantines that deployment. Register the new revision under a new profile, measure it on a sample of your
workflows, and rebuild the evidence before serving it.
