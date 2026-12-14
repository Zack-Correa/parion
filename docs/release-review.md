# Historical review of the specialized RC4 selector

The measurements and decision rule below describe the reviewed RC4 implementation. The generalist branch uses a revised raw-time utility and a separate serving API. [Current product results](PRODUCT_RESULTS.md)

The release packages the RC4 decision engine and resources. The primary product comparison is the consumer's premium fixed configuration, chosen before seeing a task's result. For the supported maintenance workload this is the requested model `gpt-5.6-luna` at High. The SDK can change reasoning effort on this model without asking the consumer to run a calibration study. Cross-model qualification in the general SDK uses separate evidence.

## Follow one request

| Review question | Implementation and verification |
| --- | --- |
| Which profiles can use pretrained evidence? | The optimizer and maintenance matcher check the reference, provider, requested deployment, revision label, native effort key and generation settings. Ambiguous effort mappings lack a unique candidate. The optimizer applies hard request constraints and checks session pins. [Optimizer](../src/parion/optimizer.py) · [Profile matching](../src/parion/maintenance.py) · [Scope tests](../tests/test_pretrained.py) |
| Which effort is selected? | Task kind and optional language identify a cell. A mixed maintenance workload uses a small set of structured prompt patterns. An application can instead declare a homogeneous workload. The policy checks paired risk, support, host pricing and the expected premium, then scores feasible frontier members. [Utility model](../src/parion/utility.py) · [Packaged cells](../src/parion/data/utility-v1.json) |
| What reaches the provider? | The single-turn Responses adapter maps the selected profile to native model and effort, the plain-text input and the output limit. The host supplies the client with implicit retries disabled. Returned identity fields, when available, are included in the receipt. [Dispatch](../src/parion/serving.py) · [Native request and duplicate-attempt test](../tests/test_pretrained.py) |
| What prevents a second charge or an unbounded dispatch? | The ledger reserves the whole quoted bound before dispatch and claims a durable attempt ID. A duplicate cannot hand off twice through that ledger. A missing charge can retain the reservation. The host owns token bounds, encompassing tariffs and authoritative settlement. Inspect cancellation, overage and multiprocess behavior. [Ledger](../src/parion/budget.py) · [Dispatch tests](../tests/test_dispatch_safety.py) · [Process tests](../tests/test_budget_processes.py) |
| Which existing integrations are affected? | The new constructor and selection arguments are keyword-only. General calibration, opt-in best-effort registration and reporting have distinct evidence contracts. Check plan identity and reload, pricing changes and opt-out. [Migration](../COMPATIBILITY.md) · [History tests](../tests/test_history_report.py) · [Optimizer tests](../tests/test_optimizer.py) |
| What crosses the distribution boundary? | The package-data allowlist includes five JSON or compressed JSON resources. The new utility resource contains ten aggregate cells and is verified by SHA-256 when loaded. The optional report reader is separate. The manifest excludes local reports. Inspect both archives, including decompressed resources, against tracked source. [Package metadata](../pyproject.toml) · [Manifest](../MANIFEST.in) · [Archive verifier](../.github/scripts/inspect_dist.py) |

### Selection contract

Eligible cells cover single-turn maintenance repairs and expected-value regression fixtures in Python, JavaScript, SQLite and XPath. The Native Responses contract uses `reasoning.effort` and an output cap of 1,600 tokens. A session pin, a declared warm-cache request or special capability constraints can prevent a pretrained switch. The plain-text adapter rejects unsupported input shapes. The host may also receive `PolicyUnsatisfied` if no admitted configuration satisfies a hard constraint.

Each cell provides per-effort acceptance, paired risk, mean observed time, failure-penalized time and metered token components. Missing charges are recorded. Quality screening uses both the paired net loss and gross individual loss, each with a one-grouped-standard-error allowance plus the reciprocal of the number of groups. Cells require at least 35 training groups. Default maximum estimated net and gross losses are 2 and 6 percentage points. These are empirical admission limits. The conservative local path has a separate independent-qualification contract.

The frontier uses expected failure, cost and mean latency. Among frontier members the engine minimizes expected microdollars plus the value of time multiplied by penalized seconds plus 5,000 microdollars multiplied by failure probability. Failure time has a floor of 95 seconds. Savings, balanced and speed value a second at 0, 200 and 1,000 microdollars respectively. The balanced default permits an expected premium up to 1,000 microdollars. Switching must beat High by more than 20 microdollars plus the value of one millisecond. The request ceiling and session reservation act on upper bounds. A unit test holds quality fixed and exercises a $0.001 premium for an eight-second improvement under all three preferences.

## Read the benchmark at its actual denominator

These are previously measured internal results for the verified RC4 implementation. A replay executor used the effort that the installed SDK passed to its Responses callback and returned that effort's recorded outcome. It included local selection, reservation and settlement time. Each task had one generation per effort. There was no new provider call for release preparation.

| Five-fold grouped replay | Fixed High | Pretrained engine, out of fold | Fixed Medium | Fixed Low |
| --- | ---: | ---: | ---: | ---: |
| Submissions | 1,086 | 1,086 | 1,086 | 1,086 |
| High / Medium / Low | 1,086 / 0 / 0 | 871 / 120 / 95 | 0 / 1,086 / 0 | 0 / 0 / 1,086 |
| Accepted | 926 | 928 | 926 | 903 |
| Individual losses / gains vs High | 0 / 0 | 18 / 20 | 85 / 85 | 119 / 96 |
| Total illustrative USD | 3.044671–3.109631 | 2.886598–2.951558 | 2.526002 | 2.223593 |
| Cumulative seconds | 7,262.59 | 6,795.25 | 5,642.41 | 4,753.78 |

The engine changed 215 decisions. Its median and p95 times were 5.33 and 14.34 seconds, compared with 5.57 and 14.81 seconds for High. Five unknown charges belong to the same High calls under both policies and cancel in the paired saving of $0.158073. The illustrative tariff in dollars per million tokens was 1 for ordinary input, 0.10 for cache reads, 1 for writes and 3 for output. Reasoning tokens are included in output. No automatic recovery ran. Failed calls consumed time and billable resources. At this mix the linear projection for 1,000 calls is about $0.146 and 430 cumulative seconds saved. Volume, workload mix, pricing and backend behavior affect that estimate.

Of the 215 changes, 205 cost less and 187 finished sooner. All 187 of those also cost less. Ten cost more and finished later. When Medium output was repriced to an illustrative $4.50 per million tokens, 17 changes in the same replay paid more to finish earlier, kept the paired functional outcome and had positive balanced utility. The original three presets selected the same efforts at the primary tariff. The paid-speed unit test isolates how preferences can change the decision.

### Statistical limits

- Of 1,096 expansion tasks, 1,086 met the original review criteria. They included 586 development, 300 representative and 200 stress tasks. The analysis grouped project, family and known generation ancestry into 513 components. Related tasks stayed together in five folds. Each prediction used a model fitted to the other four folds. Labels and realized costs or times were outcomes, unavailable to the decision at serving time.
- The final bundled resource was fitted on all 1,086 eligible tasks. Its 805 High, 281 Medium and 951 acceptances when reapplied to those tasks describe training-set performance. The representative and stress partitions participated in fitting. Prospective performance on new deployments remains unmeasured.
- A 1,000-resample group bootstrap of the out-of-fold predictions placed the acceptance difference at −0.91 to +1.38 percentage points and gross loss at 0.90% to 2.56% (95% percentile intervals). The procedure does not refit the model or quantify deployment drift. The 149 jointly passing, judge-agreed qualitative pairs had equal scores. That conditional subset cannot establish qualitative equivalence across failures.
- The model was identified by its requested name. The data do not attest an immutable backend revision. Single draws, constructed maintenance tasks, incomplete metering and host-specific latency constrain transfer. Savings and comparative quality on an individual customer's production workload require observation there.

The public resource and tests let reviewers inspect the fitted decision surface, reproduce deterministic selection and dispatch, and check the arithmetic of the reported aggregates. Raw study cases, outputs and per-case fold assignments are outside the release. Independent regrading, refitting and exact reconstruction of the grouped benchmark require access beyond this package.

## Reproduce the software checks

From a clean checkout with the build and test dependencies available, run the following commands. The install script creates isolated environments, installs the wheel and sdist separately, exercises the CLIs and examples and tests both core and optional integrations. A host-owned inference client is unnecessary for these checks.

```sh
python -m pip install build twine
python -m build --outdir dist
python -m twine check --strict dist/*
python .github/scripts/inspect_dist.py dist
bash .github/scripts/verify-install.sh dist
```

The required CI aggregates these jobs on Linux and macOS for Python 3.11–3.14. The manual publishing workflow verifies the reviewed post-merge SHA, the same immutable CI bundle and its checksums before upload. [Test matrix](../.github/workflows/test.yml) · [Manual publishing instructions](releasing.md)
