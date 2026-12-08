#!/usr/bin/env bash
set -euo pipefail

constraints=$(mktemp)
trap 'rm -f "$constraints"' EXIT

uv export --quiet --frozen --only-group ci-cpu --only-group inference-server --no-hashes \
  --output-file "$constraints"
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python --group ci-cpu --group inference-server --torch-backend=cpu \
  --constraints "$constraints" "$@"
