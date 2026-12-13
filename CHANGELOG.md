# Changelog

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
