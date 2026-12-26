# Portable evidence

Evidence is bound to the identity that was measured: the model, the native effort field and value, and the
generation parameters. The three packs added in 0.3.1 were measured through an OpenAI-compatible
chat-completions endpoint with `reasoning_effort`. A host that calls a provider's native API sends another
effort field (`output_config.effort`, `reasoning.effort`, a thinking budget...), so its deployments do not match
those packs, even for the same model. That is deliberate: nothing proves that the endpoint's `low` and the native
`low` are the same setting. The endpoint translates the effort, may pin another revision, and adds latency of
its own.

Since 0.3.1rc2 a host can demonstrate the equivalence instead of assuming it. `parion.portability` checks each
part of an identity separately.

| Part | Rule |
| --- | --- |
| Model | The deployment names must be identical. A different name is never treated as the same model, however similar. |
| Revision | A host revision pin that differs from the deployment name is reported; the probes must confirm it. |
| Generation parameters | Must be identical. No probe can make a different temperature or output format equivalent. |
| Effort semantics | Different keys or values may be equivalent only if the probes show the same output-token behaviour. |
| Transport | Latency measured behind another endpoint does not transfer. With probe timings the measured seconds are rescaled by the observed ratio; otherwise the host must accept them unchanged explicitly. |
| Provider features | Caching and usage reporting differ by provider. Probes compare reported output tokens, and costs are always repriced with your tariffs. |

## Checking an equivalence

A probe is one task run on both sides: the measured configuration (from your own measurements of it, or a
pack that carries probe tasks) and your native deployment, on the same input.

```python
from parion import Equivalence, InferenceConfig, check_equivalence, PackRouter

measured = InferenceConfig("chat", "gpt-6.1-sol", "reasoning_effort", "low")
native = InferenceConfig("responses", "gpt-6.1-sol", "reasoning.effort", "low")

check = check_equivalence(measured, native, probe_ids,
                          measured_outcomes=measured_observations,   # task ID -> Observation
                          native_outcomes=native_observations)       # task ID -> Observation
print(check.passed, check.token_ratio, check.token_interval, check.reasons)

if check.passed:
    sol_low = Equivalence(measured, native, "sol/low", check)       # "sol/low" is your profile ID
    router = PackRouter.pretrained(deployments, reference="opus", max_output_tokens=64_000,
                                   equivalences=[sol_low])
```

The check passes when:

- the model and the generation parameters are identical;
- at least 20 probes report output tokens on both sides;
- the 90% interval of the native/measured output-token ratio (a two one-sided test on the log ratio) lies within
  1/1.25 to 1.25 (`token_margin`);
- when both sides were graded, the verdicts agree on at least 90% of the probes (`min_agreement`).

A failing check cannot be turned into an `Equivalence`, and an `Equivalence` applies only to the native identity
it was checked for: registering the deployment with another effort makes loading the pack fail. Matching by
exact identity is unchanged, and deployments with neither an exact match nor an equivalence still get no
evidence.

## Limits

- The packaged packs do not carry probe tasks, because task texts are not distributed. Equivalence therefore
  needs your own measurements of the measured configuration, or a pack built with probe tasks under a
  redistribution authorization.
- Token behaviour is a necessary signature of the same effort semantics, not a proof of equal quality. With
  graded probes the agreement check adds a direct quality signal; 20 probes detect gross differences only.
- Rescaled latency assumes the transport adds a roughly proportional overhead. Report the probes' seconds ratio
  with your results.
