# Parion

Stop paying for reasoning your agent does not need. Parion is a Python SDK that chooses the model and
reasoning effort for each task of an agent workflow from measured evidence. It keeps the premium configuration
where the evidence says it matters, switches where a cheaper one delivers the same accepted work, and applies
a quality contract and a durable budget on every call.

It ships pretrained: measurements of 1,176 coding-agent workflows are packaged with the library, and a clean
install calibrates on them locally, with no measurement campaign and no inference. Claude Opus 5.5 at medium
effort matched max effort within the preregistered margin (96.4% vs 96.9% accepted) at **95% lower cost** and
**146 s → 10 s** median model time per workflow. In an offline leave-one-project-out replay from the installed
package, Parion found one rule by itself: against Opus max at the 6-point default, −96% cost and 868 minutes of
model time saved per 1,000 premium calls; against GPT-6.2 Sol at extra-high effort under a 5-point contract,
Sol medium for **40% lower cost**. Offline results on synthetic tasks; measure on your own workload.

```python
from parion import GeneralistEngine, Preferences

engine = GeneralistEngine.pretrained(deployments, reference="opus/max", max_output_tokens=64_000,
                                     preferences=Preferences(mode="savings"))
choice, receipt, session = await engine.serve(task, session=session, ledger=ledger, attempt_id=attempt_id)
print(engine.calibration.policy, choice.profile.id, choice.reason)
```

The packaged evidence covers Claude Opus 5.5 (max, medium), Claude Sonnet 5.5 (medium), GPT-6.2 Sol
(extra-high, medium) and GPT-5.6 Luna (low). Python 3.11–3.14, no required runtime dependencies.
[Documentation, results and source](https://github.com/Zack-Correa/parion)
