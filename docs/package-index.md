# Parion

Parion is a Python SDK for choosing the model and reasoning setting for each step of an agent workflow. Register your habitual reference, authorized alternative deployments, prices and budget once. Send ordinary requests through the SDK and receive the provider response together with the selection and its evidence.

The decision runs locally. Packaged historical measurements can support a configuration directly or through a host-declared capability relationship. Parion can use optional local observations, keep a warm model, or preserve the reference with an explicit explanation. No initial calibration is required to use the generalist path.

```python
decision, receipt, state = await engine.serve(
    "Review the migration plan for race conditions.",
    session=state, ledger=ledger, attempt_id=attempt_id,
)
print(decision.profile.id, decision.reason)
answer = receipt.value
```

Use Python 3.11–3.14. The core has no mandatory runtime dependencies. The source distribution includes a complete two-provider integration, an offline seven-stage agent example and reports distinguishing historical effectiveness from mock execution.

In a historical single-turn software replay, changing reasoning effort reduced cumulative time on 56 tasks from about 636 to 279 seconds, with 47 accepted results versus 48 on High. On a heterogeneous catalog, the original split preserved its flagship on all 16 test requests. Holding out entire task categories instead changed models on 18 of 30 tasks and accepted one fewer result overall. Live workflow savings remain unestablished.

[Project and source](https://github.com/Zack-Correa/parion)
