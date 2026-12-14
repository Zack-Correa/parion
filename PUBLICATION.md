# Evidence and economics

The examples use deterministic synthetic responses and simulated charges. Run them locally to see how calibration, selection, validation and accounting work. To estimate production savings, measure the configurations on your own workload using the applicable tariff.

## Reproduce the invoice comparison

Run `python examples/optimizer_quickstart.py` from an installed source checkout. The validator compares the output object with the exact expected invoice ID. Each effort setting receives the same 12 cases. The low setting returns an invalid value on invoice IDs 0, 3, 6 and 9. The fixture supplies 5 ms of synthetic execution time per evaluation. Calibration also measures the local grading duration.

| Setting | Accepted / submitted | Total charge (micro-USD) | Per submission (micro-USD) | Per acceptance (micro-USD) |
| --- | ---: | ---: | ---: | ---: |
| High, reference | 12 / 12 | 120 | 10 | 10 |
| Medium, selected | 12 / 12 | 48 | 4 | 4 |
| Low | 8 / 12 | 24 | 2 | 3 |

Cost per acceptance divides the total charge, including failed submissions, by the number of accepted results. Low is cheapest by either cost metric, but its 4/12 observed loss exceeds the quality allowance. The exploratory calibration selects medium and reports its performance on the same fixture. [Runnable source](examples/optimizer_quickstart.py)

## Compare cumulative cost at equal output

Calibrating all three configurations costs 120 + 48 + 24 = 192 micro-USD, with zero outstanding in this fixture. Against a reference with no setup charge, medium saves 6 micro-USD per accepted invoice before setup. The 192 micro-USD setup cost is recovered after 32 accepted invoices. At the fixture's 100% acceptance for the two compared settings, 32 accepted invoices also means 32 submissions. Separate acceptance rates change the conversion.

![Cumulative simulated charge in micro-USD. High costs 10 times accepted tasks. Medium costs 192 plus 4 times accepted tasks. Both cost 320 at 32 accepted tasks.](docs/assets/break-even.svg)

The example projects one calibration and fixed workload mix, acceptance rates and charges. It excludes future evaluation, integration and infrastructure. The developer bears the cost of acquiring and validating centrally bundled evidence. Charge an application's own optional calibration or qualification to that application's setup. Include selected inference, metered failures and any measured recovery once in serving costs. Track local CPU overhead separately unless the host supplies a price.

## Cost and quality as separate constraints

![Conceptual candidate configurations, with a lower-cost selected configuration and a more expensive reference above the application quality threshold.](docs/assets/inference-frontier.svg)

The points and shaded region show hypothetical choices. They do not establish a measured frontier or quality equivalence. Latency can also be an objective or constraint.

## Read a report

Use `optimizer.report(projection_submissions=100)` for structured data and `text=True` for a readable account.

- **Calibration** includes locally incurred setup charges and outstanding reservations. Imported measurements can have a separate acquisition cost.
- **Paired calibration** reports reference and selected outcomes on registration cases. Configuration selection on these same cases can bias this estimate.
- **Independent validation** tests the frozen selection on fresh cases. Inspect `headline_basis`. When the report contains paired holdout results, it uses those results for the economic headline and still exposes registration estimates separately. Preserve the prescribed split and scope when interpreting its result.
- **Serving** describes actual host-submitted observations. Unknown receipts can produce a range or an open upper bound. Record all attempts, including failures. Cost per acceptance is undefined when there are zero acceptances.
- **Counterfactual and projection** use estimates for the unexecuted alternative and future volume. Record the chosen workload mix, tariffs, coverage, setup and accounting assumptions alongside the numbers.

A replay recalculates metrics from recorded outcomes. Independent regrading requires raw outputs and a versioned validator. A live reproduction requires representative inputs, pinned deployments, host execution, metering and an authorized budget. The synthetic fixtures contain predefined outcomes and do not estimate any live provider's behavior.

## Interpret latency

Raw elapsed time includes every observed submission. Accepted-only latency excludes failures and can favor a configuration that fails the harder cases. With a configured failure penalty, the report scores a failed submission at the larger of the penalty and its elapsed time. Read the reported median, p95 and deadline-completion rate along with their submitted and accepted counts. The nearest-rank percentile is attributed only when every submission tied at that value has the same outcome. The report distinguishes failures at the penalty (the saturation flag), failures above it, successful submissions, and a mixed tie. An empty sample or absent penalty has no penalized attribution.
