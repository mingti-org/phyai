#!/usr/bin/env bash
# Compatibility wrapper for realtime deployment.
#
# The only online policy server entrypoint is enactive.runtime.inference.server.
# Prefer `enactive online server`; this wrapper keeps the old MODEL/GPU/PORT
# environment interface for realtime notes and tmux snippets.
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MODEL="${MODEL:?set MODEL=/path/to/checkpoint (HF-format dir with config.json + vla_metadata.json)}"
PROMPT="${PROMPT:-scripts/configs/prompts/cot_10img.py}"
PORT="${PORT:-9998}"
GPU="${GPU:-0}"
OUT="${OUT:-$REPO_ROOT/output/deploy_server}"
export ENACTIVE_SIM_SAVE_SNAPSHOTS="${ENACTIVE_SIM_SAVE_SNAPSHOTS:-0}"

echo "[deploy-server] model=$MODEL prompt=$PROMPT port=$PORT gpu=$GPU history=${ENACTIVE_SIM_VISUAL_MEMORY_HISTORY_OVERRIDE:-checkpoint} explain=${ENACTIVE_SIM_EXPLAIN:-0}"
cd "$REPO_ROOT" || exit 1
if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
  RUN_CMD=("$PYTHON")
elif command -v uv >/dev/null 2>&1; then
  RUN_CMD=(uv run python)
else
  echo "[deploy-server] neither $REPO_ROOT/.venv/bin/python nor uv is available" >&2
  exit 127
fi

exec "${RUN_CMD[@]}" -m cli online server "$MODEL" \
  --port "$PORT" \
  --prompt "$PROMPT" \
  --debug-dir "$OUT" \
  --context-mix "none=1.0" \
  --cuda "$GPU"
