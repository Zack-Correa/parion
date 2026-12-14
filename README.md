![Parion. The right model and reasoning effort for a request.](docs/assets/hero.svg)

# Choose the model and reasoning effort for each step of your agent

Give Parion the model you usually run on High, the alternatives your agent may use and a budget. Then send the agent’s ordinary requests through one Python API. Parion can keep the premium configuration for one step and send the next to a faster model or a different reasoning setting. Your application receives the provider’s response and can inspect why Parion made the choice.

**No prompt labels or initial calibration required.** Decisions run locally. The SDK uses packaged historical evidence when it applies, can use estimates supplied by your host, and explains when the evidence is too weak to switch.

```python
decision, receipt, session = await engine.serve(
    "Investigate why two workers can claim the same job.",
    session=session, ledger=ledger, attempt_id=job_attempt_id,
)
print(decision.profile.id, decision.reason)
answer = receipt.value
```

Configure the authorized clients, model revisions, native reasoning settings, prices and token limits once. The examples include a Responses client and a Messages client. [Connect your agent](docs/CONSUMER_QUICKSTART.md) · [Run the offline demo](examples/generalist_acceptance.py)

## What changes during a workflow?

In a seven-step integration test, the same API sent requirements, implementation, test writing and documentation to a compact model. For architecture, debugging and code review it enabled the compact model’s native thinking budget. The test verified every outgoing model, the native parameters and the conversation history. The clients and performance profiles were simulated.

With only the packaged research and host-declared compute roles, a separate run changed **two of those seven prompts** and explained the other five abstentions. Declaring a peer capability group, adding comparable measurements or confirming a reusable session prefix can change a decision. [See all ten acceptance scenarios](docs/GENERALIST_ACCEPTANCE.md)

## What did it save on measured tasks?

| Historical comparison | Accepted, reference → Parion | Cumulative time | Model changes |
| --- | ---: | ---: | ---: |
| 56 single-turn software changes, larger model on High | 48 → 47 | 636 s → 279 s | 0. Parion changed effort on 56. |
| 21 exact-output tasks, Sol High | 21 → 21 | 111 s → 104 s | 0. Parion changed effort on 21. |
| 16 tasks, 18 compatible catalog entries, flagship provider default | 14 → 14 | 104 s → 104 s | 0 |
| Same catalog, 30 tasks with entire task categories held out | 26 → 25 | 173 s → 169 s | 18 |

The first comparison saved time and lost one result the reference passed. In the second, realized illustrative spend rose slightly. In the category-held-out replay, cross-model routing cut illustrative spend by 5.41%. It lost two results the flagship accepted and gained one elsewhere. At the default value assigned to a failed result, overall utility on those 30 tasks was slightly lower. The two catalog evaluations share tasks. The product report also includes the Python patch and maintenance populations, fixed alternatives, individual losses and gains, spend per accepted result and the final packaged decision surface. [Read the measurements and limits](docs/PRODUCT_RESULTS.md)

**Historical maintenance benchmark.** The earlier specialized selector projected **7 minutes 10 seconds of cumulative execution time saved per 1,000 comparable calls** against the same model on High. This estimate came from a grouped single-turn replay with fold-specific resources. It applies to that selector and population. [Historical replay](docs/release-review.md)

![Historical maintenance replay comparing Always High with the earlier specialized selector.](docs/assets/maintenance-replay.svg)

## Set the trade-off once

- **Savings** gives elapsed time zero monetary weight and permits zero expected spending premium.
- **Balanced** values a second at $0.0002 and allows zero expected premium by default.
- **Speed** values a second at $0.001. Set an explicit per-call premium to authorize a faster, costlier alternative.

All three apply the quality contract, provider permissions and hard spending limits. A decision includes the candidate estimates, excluded configurations and the reserved upper bound. [Utility and evidence](docs/DECISION_ENGINE.md)

## Try the review build

```sh
python -m pip install .
python examples/generalist_acceptance.py
```

The core supports Python 3.11–3.14 with no required third-party runtime dependencies. The earlier calibrated optimizer, maintenance API and durable session ledger remain available. [Consumer quickstart](docs/CONSUMER_QUICKSTART.md) · [Independent review handoff](docs/RELEASE_READINESS.md) · [License](LICENSE)
