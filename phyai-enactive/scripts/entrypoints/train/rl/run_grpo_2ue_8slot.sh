#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${ENACTIVE_REPO_ROOT:-$(cd -- "$SCRIPT_DIR/../../../.." && pwd)}"

DEFAULT_CONFIG="scripts/configs/rl/ue_validation_grpo_2ue_8slot.yaml"
CONFIG_INPUT="${ENACTIVE_RL_CONFIG:-$DEFAULT_CONFIG}"
if [[ "$CONFIG_INPUT" = /* ]]; then
  CONFIG_PATH="$CONFIG_INPUT"
  CONFIG_DISPLAY="$CONFIG_INPUT"
else
  CONFIG_PATH="$REPO_ROOT/$CONFIG_INPUT"
  CONFIG_DISPLAY="$CONFIG_INPUT"
fi
if [[ -n "${ENACTIVE_RL_PYTHON:-}" ]]; then
  CLI_CMD=("$ENACTIVE_RL_PYTHON" -m cli)
  RL_PYTHON_ARG=(--python "$ENACTIVE_RL_PYTHON")
  PYTHON_DISPLAY="$ENACTIVE_RL_PYTHON"
else
  CLI_CMD=(uv run --group rl python -m cli)
  RL_PYTHON_ARG=()
  PYTHON_DISPLAY="uv run --group rl python"
fi
LOG_DIR="${ENACTIVE_RL_LOG_DIR:-$REPO_ROOT/logs/rl}"
RUN_LABEL="${ENACTIVE_RL_RUN_LABEL:-run_grpo_2ue_8slot}"
RUN_STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${ENACTIVE_RL_LOG_FILE:-$LOG_DIR/${RUN_LABEL}_${RUN_STAMP}.log}"

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

finish() {
  local status=$?
  if [[ "$status" -eq 0 ]]; then
    echo "[enactive-rl] completed: $RUN_LABEL"
  else
    echo "[enactive-rl] failed: $RUN_LABEL status=$status"
  fi
  echo "[enactive-rl] log: $LOG_FILE"
  exit "$status"
}
trap finish EXIT

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "[enactive-rl] missing config: $CONFIG_PATH"
  exit 2
fi

cd "$REPO_ROOT"

export RAY_ADDRESS="${RAY_ADDRESS:-local}"
if [[ -n "${ENACTIVE_RAY_TMPDIR:-}" ]]; then
  export RAY_TMPDIR="$ENACTIVE_RAY_TMPDIR"
fi
export ENACTIVE_RL_FORCE_LOCAL_RAY="${ENACTIVE_RL_FORCE_LOCAL_RAY:-1}"
export NO_PROXY="${NO_PROXY:-*}"
export no_proxy="${no_proxy:-$NO_PROXY}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export PYTHONPATH="$REPO_ROOT:$REPO_ROOT/third_party/RLinf${PYTHONPATH:+:$PYTHONPATH}"

echo "[enactive-rl] run: $RUN_LABEL"
echo "[enactive-rl] repo: $REPO_ROOT"
echo "[enactive-rl] config: $CONFIG_DISPLAY"
echo "[enactive-rl] python: $PYTHON_DISPLAY"
echo "[enactive-rl] ray_tmpdir: ${ENACTIVE_RAY_TMPDIR:-<run_output_dir>/ray_runtime}"
echo "[enactive-rl] log: $LOG_FILE"
echo "[enactive-rl] started_at: $(date --iso-8601=seconds)"

echo "[enactive-rl] resolved plan"
"${CLI_CMD[@]}" train plan "$CONFIG_PATH" "${RL_PYTHON_ARG[@]}"

LAUNCH_ARGS=()
if [[ "${ENACTIVE_RL_SKIP_READINESS:-0}" == "1" ]]; then
  LAUNCH_ARGS+=(--skip-readiness)
fi
if [[ "${ENACTIVE_RL_NO_STOP_SERVICES:-0}" == "1" ]]; then
  LAUNCH_ARGS+=(--no-stop-services)
fi

echo "[enactive-rl] launch"
"${CLI_CMD[@]}" train --config "$CONFIG_PATH" "${RL_PYTHON_ARG[@]}" "${LAUNCH_ARGS[@]}"
