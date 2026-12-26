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
    for example in generalist_acceptance contextual_calibration pretrained_replay evidence_packs effort_only; do
        "$py" "$root/examples/$example.py"
    done
    "$py" "$root/examples/generalist_live.py" --help
    "$py" -m pip install "${artifact}[http,openai]"
    "$py" -m pip check
    "$py" "$root/.github/scripts/test_install.py" extras
done
