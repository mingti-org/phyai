#!/usr/bin/env bash
# Native worker only; the shared supervisor owns processes and task allocation.
set -euo pipefail
cd "${REPO_ROOT:?}"
export PYTHONPATH="$REPO_ROOT:${INSIGHT_ROOT:?}/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${INSIGHT_PYTHON:?}" -m enactive.evaluation.online.insight_runner run
