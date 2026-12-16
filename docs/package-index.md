# Parion

Stop paying for reasoning your agent does not need. Parion is a Python SDK that chooses the model and
reasoning effort for each task of an agent workflow from measured evidence. It keeps the premium configuration
where the evidence says it matters, switches where a cheaper one delivers the same accepted work, and enforces
a quality contract and a durable budget on every call.

On 1,176 measured coding-agent workflows, Claude Opus 5.5 at medium effort matched max effort within the
preregistered margin (96.4% vs 96.9% accepted) at **95% lower cost** and **146 s → 10 s** median model time per
workflow. In an offline leave-one-project-out replay, Parion discovered that rule by itself and, against
GPT-6.2 Sol at extra-high effort, routed per task for **40% lower net cost**. These are offline results on
synthetic tasks; measure on your own workload.

```python
engine = GeneralistEngine(deployments, reference="opus/max", max_output_tokens=64_000,
                          preferences=Preferences(mode="savings"), contextual=evidence)
engine.calibrate(lambda case: case.text, decision_cost_microusd=200)
features = await featurizer.features(task) if engine.needs_features else None
choice, receipt, session = await engine.serve(task, session=session, ledger=ledger,
                                              attempt_id=attempt_id, features=features)
```

Python 3.11–3.14, no required runtime dependencies.
[Documentation, results and source](https://github.com/Zack-Correa/parion)
