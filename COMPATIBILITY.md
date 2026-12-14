# Compatibility and migration

Parion 0.2.0 targets CPython 3.11–3.14. Its base runtime uses the standard library. SQLite supports a local catalog and a transactional single-host ledger. Optional extras supply HTTP or OpenAI clients. Applications can use their existing inference transports.

### Generalist review branch

Existing routing and budget entry points remain available. Opt into the new behavior by constructing a GeneralistEngine. The maintenance policy now defaults to a zero expected premium. To reproduce an explicitly authorized historical premium, pass max_extra_microusd to UtilityPreferences. Savings always permits zero. Check saved plans against the preferences explicitly intended for the deployment.

### Upgrading from 0.1.0

Existing constructors and calls can omit the new keyword arguments. To adopt the pretrained maintenance policy, pass `pretrained=UtilityPreferences(...)`, declare the workload kind and supply the matching catalog and tariffs. Choose either this contract or an explicit `OptimizationPolicy` at construction. `use_bundled_evidence=False` disables matching against the packaged evidence.

`select` still returns a local decision. `serve_budgeted` still accepts a host executor. The new `serve_maintenance_response` adapter is optional. Pretrained plan scope includes the resource digest, preferences and evidence opt-in. Load saved plans with matching settings. [Source and behavior to review](docs/release-review.md)

## Names and entry points

| Previous usage | Parion |
| --- | --- |
| Model Task Router imports from `model_task_router` | Import catalog, routing and optimizer types from `parion`. Install from this tree and update imports before running application tests. |
| Task-specific `BrainstormSession` name | `RoutingSession` is the general session type. The old class name is a deprecated alias in the `parion` namespace. |
| Catalog selection and session affinity | `Router.select` and `Router.select_turn` are asynchronous. A session can pin an eligible revision across turns. |
| Fitting and using a calibrated strategy | `InferenceOptimizer` accepts a reference, candidate profiles, versioned rubric and workload scope. `select` is synchronous. Use `serve_budgeted` for an actual bounded dispatch. |
| `model-task-profile` and `model-task-replay` | `parion-replay` runs a synthetic replay by default. `parion-profile --help` lists profiling arguments. Evaluation and live inference need host-owned execution, safe replay and authorization. |

The optimizer, catalog, registry, routing sessions, validator contracts and ledger are application interfaces. `parion.experimental` contains opt-in estimators with a separate stability boundary. [Experimental capabilities](docs/experimental.md)

## What an identity represents

A profile ID identifies a configuration. Give distinct effort variants distinct IDs. Its revision identifies the host-attested deployment or immutable backend version. `InferenceConfig` carries the provider and deployment, an optional native effort key/value and optional scalar generation parameters. A host adapter translates them to the supported provider request. A smaller deployment can use its default without supplying an effort key. A shared effort spelling across providers says nothing about comparable compute or quality. Reasoning-token optimization requires comparable native measurements on the same deployment.

Declare all scoring-relevant conditions. Execution fingerprints cover model revision, native settings, capabilities and envelopes. Pricing has a separate fingerprint. Descriptive prose can change without changing the underlying outcome. When a tariff changes, the original charge belongs to its original pricing context. Supply compatible new pricing evidence for an economic comparison. Keep rubric and workload scope versions tied to prompt construction, tools, history and validator behavior. [Cross-model example](examples/cross_model.py)

Capture `evidence_header()` at measurement time and retain it with the case/configuration pairs. `export_evidence()` and `import_evidence(pack, source=...)` transfer compatible registration data. Use `save_plan` and `load_plan` with matching catalog, policy, rubric and scope to persist the fitted plan. Version 2 plan snapshots and evidence headers encode execution and pricing fingerprints. Rebuild older snapshots using the current evidence contract. After a price-only change, compatible recorded acceptance and time can be reused, while old charges become unknown. Preserve unreconciled ledger claims across migration and review legacy attempts before authorizing new work.

## Retirement and revalidation

The registry holds immutable revisions. Decommissioning an active revision leaves new sessions without that model until an eligible replacement or an explicit rollback is available. Retained, still-served revisions may support authorized pins. A host-authorized rollback through `Registry.reactivate` requires availability, the qualified execution identity, qualification record and reason. The host supplies the authorization decision and an execution fingerprint from the qualification record.

```python
registry.reactivate(
    model_id, revision, authorized=rollback_authorized, available=deployment_available,
    qualified_identity=recorded_execution_fingerprint,
    qualification=qualification_record_id, reason=rollback_reason,
)
catalog = registry.catalog()
```

The host attests authorization for this exact revision. Preserve the approving actor, reason, revision and time in your audit trail before reactivation. The registry removes the decommission record when reactivating. Refresh serving workers' catalog snapshots after the change.

When a serving receipt shows a different identity, review the actual deployment and stop using its old qualification. Register the current profile in a fresh optimizer with a versioned workload scope. Calibrate compatible outcomes and validate a newly frozen plan using disjoint clusters. Keep split history across optimizer instances. [Qualification](docs/qualification.md) · [Budget reconciliation](docs/serving.md)

## Observation retention

Plan snapshots include serving observations by default. For a long-running service, export `optimizer.serving_records()` to application storage, save with `include_serving=False`, and load into a fresh optimizer to start a new observation window. Keep the ledger for billing reconciliation and archive exported rows with unique request IDs before switching instances. Reports cover the loaded observation window. A compact snapshot still includes the plan's calibration and holdout evidence.
