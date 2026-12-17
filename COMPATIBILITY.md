# Compatibility and migration

Parion 0.3 targets CPython 3.11–3.14 and uses only the standard library at runtime. The optional `http` and
`openai` extras install client libraries for your own transports.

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
