# Security

To report a suspected vulnerability, use the [GitHub private vulnerability reporting form](https://github.com/Zack-Correa/parion/security/advisories/new) when private reporting is enabled. If the form is unavailable, contact the maintainer privately using the channel through which you obtained this source distribution. Do not open a public issue containing vulnerability details. Include the package version, affected component, prerequisites, expected and observed behavior, and a minimal synthetic example when available. Omit credentials, provider account details, personal data, prompts and live receipts. Coordinate disclosure privately before posting sensitive details.

## Trust boundaries

The host controls credentials, provider transport, allowed tools, deadlines, side effects and authoritative billing. Pass only trusted adapters and decision-model clients. Keep evidence, feature vectors and SQLite ledgers in application-controlled storage. Task texts, feature vectors and receipts can be sensitive. The decision model receives task text: send only what you are allowed to share with that provider. A matching feature space (`<questionnaire id>@<provider>`) or measured identity describes compatibility; it does not authenticate who produced the evidence. The packaged evidence is verified by its SHA-256 digest.

A shared budget depends on a conservative enforceable quote, one durable attempt identity and the same ledger for workers sharing a purse. After an uncertain dispatch, reconcile against the provider's records. Repeating a side-effecting action requires host authorization and idempotency guarantees. [Serving and budget](docs/serving-and-budget.md)
