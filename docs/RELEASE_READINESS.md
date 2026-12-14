# Generalist engine review handoff

**Recommendation: independent review of this implementation.** A broad production claim about saving money or time by switching models throughout a live development workflow remains blocked. Software support and measured product benefit have different coverage.

## Review scope

The additive generalist API contains local requirements extraction, historical nearest-neighbor estimates, host and family evidence, transferable compute roles, paired risk, utility selection, native request preparation and durable budgeted dispatch. The archived maintenance API now normalizes language names, defaults to a zero expected premium and enforces it in savings mode and uses raw elapsed time when failure already carries a separate penalty. Its Python signatures are preserved. The review branch is based on the previous reviewed implementation and retains its distribution version solely for compatibility testing.

The complete consumer path, installed acceptance scenarios and numerical results are available separately. [Quickstart](CONSUMER_QUICKSTART.md) · [Decision engine](DECISION_ENGINE.md) · [Acceptance](GENERALIST_ACCEPTANCE.md) · [Product results](PRODUCT_RESULTS.md)

## Review findings and disposition

| Finding | Disposition in the generalist entry point |
| --- | --- |
| Benchmark-template activation and two operative cells | Ordinary requests use shared requirements. Integration tests cover a seven-stage session, independent cold requests, lowercase languages, a non-development prompt and an unknown model. Cold role transfer switched only two of seven development probes. |
| Fragmented evidence and unknown identities | Small digest-verified numeric resources combine study-level, role, requested-identity and specialized data with optional host evidence. Missing comparable evidence is observable. |
| Snapshot drift and incomplete tariffs | The built-in adapter checks the returned model and available effort. A known discrepancy settles billing and quarantines the registration in process. Missing tariffs produce a reason or a pre-dispatch refusal. |
| Utility and inert preferences | Raw elapsed time and failure are separate coordinates. Savings permits zero expected premium. A different choice under speed was observed with a bounded premium in the mock harness. |
| Provider features omitted during selection | Native settings and complete transcripts travel through an adapter that can reject unsupported options. Tool and output contracts, media presence, adaptive thinking and manual budgets have explicit handling. |
| Ambiguous benchmark wording | Docs report losses, gains, switching exposure, fixed controls, lower-tier versus premium references, cumulative versus workflow time, fold-trained results and final installed behavior. The older seven-minute projection remains labeled historical. |

The complete Claude report and the findings consolidated in the implementation directive informed this work. The other individual reports were not used as independent confirmations.

## Verification

The standard archive inspection compares the wheel and source archive byte-for-byte with the tracked payload and a packaging-metadata allowlist. The new resource contains only allowed study labels, public requested configurations and numeric aggregates. No original prompt, generated answer, item identifier, private mapping, endpoint, secret or recorded tariff was added. The local extraction scripts, originals and verification logs are outside the repository. The previously distributed deidentified archive is retained.

| Installed verification | Result |
| --- | --- |
| Core wheel and sdist on CPython 3.11.15, 3.12.13, 3.13.7 and 3.14.4 | Eight clean environments. Each discovered 216 tests, passed 214 and skipped the two optional HTTP checks. |
| Wheel with HTTP and OpenAI extras on CPython 3.12.13 | All 216 passed. |
| Generalist A–J and live-example CLI startup | Passed from all nine installations, with socket access disabled. Thirty recording-client dispatches per acceptance run. |
| Actual async client serialization | OpenAI 2.54.0 and Anthropic 2.20.0 serialized two requests to in-process HTTP transports. Models, native reasoning, input, responses and settlement were checked. |
| Historical sources | 58 primary and 11 supplemental inputs matched their recovered digests. |

The handoff contains the final archive hashes. Third-party provider availability, live billing and stream cancellation were outside these runs. [Native client serialization check](../examples/release/generalist_wire.py)

## Remaining blockers and limitations

- **Cross-model benefit.** The original catalog split preserved the flagship on 16/16. A second historical evaluation held out entire task categories. Parion switched models on 18/30, cut illustrative cost by 5.41%, lost two flagship successes and gained one. Realized utility under the default failure valuation was slightly negative. A net benefit for a live heterogeneous agent remains unestablished.
- **End-to-end workflow benefit.** Real comparable trajectories following different intermediate responses are unavailable for this release. Cache, session affinity and failure handling have software coverage. Critical-path latency and eventual workflow success remain open.
- **Transfer.** Cross-domain use depends on the local representation, the consumer’s role and peer attestations, and their workload contract. Neither a family match nor a nearest neighbor proves local quality. The default risk allowances are operational, not universal confidence guarantees.
- **Host responsibilities.** The host must enforce the complete token/fee envelope, own provider clients and credentials, disable implicit retries, attest model aliases, persist its transcript and reconcile unknown charges. Streaming and other native formats need receipt-aware host adapters. A live integration should verify these conditions on its actual deployments.
- **Reproducibility.** Installed software verification is reproducible offline. Reconstructing historical fits and counterfactual evaluations from raw records requires authorized access to the original studies. Historical receipt populations are small, selected and previously inspected.

The release owner retains merge, tagging and publication authority.
