#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
artifacts=$(cd "$1" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
for artifact in "$artifacts"/*.whl "$artifacts"/*.tar.gz; do
    envdir="$scratch/$(basename "$artifact").venv"
    python -m venv "$envdir"
    py="$envdir/bin/python"
    "$py" -m pip install "$artifact"
    "$py" "$root/.github/scripts/test_install.py" core
    "$envdir/bin/parion-profile" --help
    "$envdir/bin/parion-replay"
    for example in "$root"/examples/*.py "$root"/examples/release/{minimal,coding_workflow}.py; do
        "$py" "$example"
    done
    "$py" -m pip install "${artifact}[http,openai]"
    "$py" -m pip check
    "$py" "$root/.github/scripts/test_install.py" extras
    "$py" "$root/examples/release/validated.py"
done
