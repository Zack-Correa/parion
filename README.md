<h1>
  <picture>
    <source media="(max-width: 600px)" srcset="docs/assets/maintenance-hero-mobile.svg">
    <img src="docs/assets/maintenance-hero.svg" alt="Parion — automatic reasoning effort for LLM calls. In the example, a JavaScript repair goes to Medium.">
  </picture>
</h1>

**Parion helps your app spend less and return answers sooner by choosing how much reasoning to use on each supported LLM call.** If you usually send every coding ticket on High, Parion uses past results to decide when Medium or Low is worth using within your quality and budget limits. Your existing client sends the selected configuration.

Opt in once for supported maintenance tasks. No initial calibration is required. Try the JavaScript repair example below to see the first decision offline.

[**Try the ticket offline ↓**](#try-the-ticket-offline) · [Connect your client](docs/CONSUMER_QUICKSTART.md) · [Read the benchmark](docs/release-review.md)

## About 7 minutes saved per 1,000 comparable calls

In a replay of **1,086 maintenance tasks**, Parion kept High on 871 calls and changed the effort on 215. It finished the workload **467 cumulative seconds sooner**. The same functional checks passed on **928 Parion results** and **926 Always High results**.

![Across 1,086 tasks, Always High took 7,263 cumulative seconds and Parion took 6,795. Parion selected High 871 times, Medium 120 times and Low 95 times.](docs/assets/maintenance-replay.svg)

**For 1,000 comparable calls, that projects to 7 minutes 10 seconds saved, $0.146 less spend and about 198 automatic effort changes** at the illustrative prices. Time is summed across calls. How soon a concurrent batch finishes also depends on how many calls run at once.

<details>
<summary><strong>See the measured costs, latency and acceptance</strong></summary>

| Metric | Always High | Parion, balanced | Change vs High |
| --- | ---: | ---: | ---: |
| Total inference cost | $3.045–3.110 | $2.887–2.952 | ~5.1% lower |
| Cumulative execution time | 7,263 s | 6,795 s | 6.43% less time |
| Functional acceptance | 85.27% | 85.45% | +0.18 percentage points |
| Median latency | 5.57 s | 5.33 s | 4.33% lower |
| p95 latency | 14.81 s | 14.34 s | 3.15% lower |

Five charges were unknown. Both policies used High on those five calls, so the paired saving was $0.158. Percentages use the unrounded measurements. At p95, the local decision took **14.5 µs**. Including budget reservation and settlement, the local execution path took **2.57 ms** at p95 and is included in the times above. Selection made zero additional classifier inference calls.

The installed SDK was evaluated in five folds across 513 project and ancestry groups. Related tasks stayed together. The 95% group-bootstrap interval for the acceptance difference was −0.91 to +1.38 percentage points. These are internal replay estimates. Production results depend on your workload, prices and deployment. [Method, comparators and limitations](docs/release-review.md)

</details>

## Why keep High on some calls?

Fixed Medium was cheaper and faster than Parion in this replay. It also matched High's total of 926 accepted results. But it **lost 85 tasks that High passed** and gained 85 elsewhere. Parion lost 18 and gained 20. That's **79% fewer individual regressions than fixed Medium**, while still saving time and money against Always High.

![Paired outcomes against Always High. Fixed Medium lost 85 tasks and gained 85. Parion lost 18 and gained 20.](docs/assets/maintenance-paired-outcomes.svg)

## Choose what matters to your app

Set a preference once. For each supported request, Parion estimates cost, latency and the chance of passing the workload's quality checks. For example, paying an extra $0.001 to save eight seconds can make sense for an interactive tool. A background job can put a higher priority on the bill.

| Preference | How it treats time |
| --- | --- |
| `savings` | Gives time savings no monetary weight and favors lower spend within the quality contract. |
| `balanced` | Values each second saved at $0.0002 and weighs it alongside cost and expected quality. |
| `speed` | Values each second saved at $0.001 and can accept a bounded premium for a faster response. |

The default expected premium cap is $0.001 per call. Set it to zero to rule out a higher expected price. Request and session budgets still limit what the SDK can reserve before sending. [Preferences and tolerances](docs/CONSUMER_QUICKSTART.md) · [Budget and settlement](docs/serving.md)

## Try the ticket offline

From this 0.2.0 checkout, install the SDK, then run the example in Python. The example supplies a High reference, two available efforts and illustrative prices.

```sh
python -m pip install .
```

```python
from examples.pretrained_maintenance import example_request, optimizer

app = optimizer(preference="balanced")
ticket = example_request()  # JavaScript repair: preserve a zero count
decision = app.select(ticket)
print(decision.profile.execution.effort_value)  # medium
```

To run the inference, pass the request to `serve_maintenance_response` with your Responses client and session budget. It reserves funds, sends the selected model and effort, and returns the client's response. [Connect your first live call](docs/CONSUMER_QUICKSTART.md) · [Python integration example](examples/pretrained_maintenance.py)

## What can I use it for?

**Pretrained today.** Opt in for single-turn implementation repairs and regression fixtures on the requested OpenAI model `gpt-5.6-luna`, with a 1,600-token output limit. The evidence covers Python, JavaScript, SQLite and XPath. Parion can keep the eligible reference when it lacks support for a switch.

**Other models and workloads.** The general SDK can compare models and native effort settings using your own cases, validator and prices. Its conservative default keeps the eligible reference until an alternative qualifies on an independent holdout. The SDK also supports session affinity, a separate opt-in historical Python patch prior and experimental contextual policies. [Cross-model example](examples/cross_model.py) · [Local qualification](docs/qualification.md) · [Bundled evidence](docs/bundled-evidence.md) · [Experimental policies](docs/experimental.md)

Python 3.11–3.14 · Zero mandatory runtime dependencies · Apache 2.0

[Compatibility](COMPATIBILITY.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [License](LICENSE)
