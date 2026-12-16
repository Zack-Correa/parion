# Contributing to Parion

Use Python 3.11 or later in an isolated environment.

```sh
python -m pip install -e .
python -m unittest discover -s tests
python examples/contextual_calibration.py
python examples/generalist_acceptance.py
```

For a change to selection, calibration or accounting, add a small offline test that fails under the previous
behavior, and state the configurations, evidence, preferences and expected decision. Use synthetic data or
material you may redistribute. Keep credentials, customer content, prompts and provider account identifiers
out of fixtures.

For results or documentation, give the numerator, denominator and unit of every metric, and keep offline
replay results clearly separate from live measurements.

Describe what a caller will observe, which tests you ran, and what still needs a host integration to verify.
Report vulnerabilities privately: [Security](SECURITY.md).
