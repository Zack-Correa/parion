# Contributing to Parion

Use Python 3.11 or later and an isolated environment. From the source tree, install the project and run the tests with the standard library runner.

```sh
python -m pip install .
python -m unittest discover -s tests
python examples/optimizer_quickstart.py
python examples/optimizer_host.py
```

For a change to selection or accounting, include a small offline fixture that would fail under the previous behavior. State the workload, configuration identity, validator, constraints and expected decision. Use synthetic data or material you have permission to redistribute. Keep credentials, customer content and provider account identifiers out of fixtures.

For evidence or documentation changes, show the numerator, denominator and units for each metric. Attribute projections to their setup and workload assumptions. Verify README commands against an installed copy and include descriptive text alternatives for diagrams. [Evidence conventions](PUBLICATION.md)

Explain in the change description what a caller will observe, which tests you ran and which behavior needs a host integration to verify. For sensitive reports, use the security reporting instructions. [Security](SECURITY.md)
