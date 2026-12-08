#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

CONFIG_DIR="${CONFIG_DIR:-outputs/dagger/run50_ckpt32000_round0/no_oracle_20260606_no_oracle_round0/configs}"
RUNTIME_TEMPLATE="${RUNTIME_TEMPLATE:-$CONFIG_DIR/runtime_dagger_freeze_vlm_abs5000.yaml}"
MODEL_CONFIG="${MODEL_CONFIG:-$CONFIG_DIR/model_ckpt32001.yaml}"
ROUND_ROOT="${ROUND_ROOT:-outputs/dagger}"
RUN_PREFIX="${RUN_PREFIX:-run50_ckpt32000}"
DATE_TAG="${DATE_TAG:-20260606}"
HABITAT_CONFIG="${HABITAT_CONFIG:-scripts/eval/configs/vln_r2r_no_oracle.yaml}"
BASE_DATA_CONFIG="${BASE_DATA_CONFIG:-}"

START_ROUND="${START_ROUND:-11}"
START_STEP="${START_STEP:-5500}"
END_STEP="${END_STEP:-9000}"
STEP_DELTA="${STEP_DELTA:-500}"
BASE_PORT_START="${BASE_PORT_START:-11220}"
INPUT_CKPT="${INPUT_CKPT:-outputs/dagger/run50_ckpt32000_round10/no_oracle_20260606_round10_ckpt5000_no_oracle/train/checkpoint-5500}"

TARGET_PER_SHARD="${TARGET_PER_SHARD:-15}"
IDS_PER_SHARD="${IDS_PER_SHARD:-60}"
MIN_TOTAL_CORRECTIONS="${MIN_TOTAL_CORRECTIONS:-8}"
MIN_SAMPLES="${MIN_SAMPLES:-80}"
MAX_SECONDS="${MAX_SECONDS:-1800}"
CHECK_INTERVAL="${CHECK_INTERVAL:-60}"
WAIT_FOR_NO_SESSIONS="${WAIT_FOR_NO_SESSIONS:-}"

LOG_DIR="${LOG_DIR:-outputs/dagger/continuous_logs}"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/run50_no_oracle_continuous_$(date +%Y%m%d_%H%M%S).log"

if [[ -z "$BASE_DATA_CONFIG" ]]; then
  echo "error: BASE_DATA_CONFIG must point to an external data config; checkpoints do not contain dataset configuration" >&2
  exit 2
fi
if [[ ! -f "$BASE_DATA_CONFIG" ]]; then
  echo "error: BASE_DATA_CONFIG does not exist: $BASE_DATA_CONFIG" >&2
  exit 2
fi

log() {
  echo "[$(date -Is)] $*" | tee -a "$LOG_FILE" >&2
}

ensure_runtime_config() {
  local max_step="$1"
  local out="$CONFIG_DIR/runtime_dagger_freeze_vlm_abs${max_step}.yaml"
  if [[ ! -f "$out" ]]; then
    cp "$RUNTIME_TEMPLATE" "$out"
    perl -0pi -e "s/^(\\s*)max_steps:\\s*\\d+/\${1}max_steps: ${max_step}/m" "$out"
    log "created runtime config: $out"
  fi
  echo "$out"
}

wait_for_checkpoint() {
  local ckpt="$1"
  local manifest="$ckpt/checkpoint_manifest.json"
  while [[ ! -f "$manifest" ]]; do
    log "waiting for checkpoint manifest: $manifest"
    sleep 120
  done
}

wait_for_external_sessions() {
  local session
  for session in $WAIT_FOR_NO_SESSIONS; do
    while tmux has-session -t "$session" 2>/dev/null; do
      log "waiting for external session to exit before next round: $session"
      sleep 120
    done
  done
  WAIT_FOR_NO_SESSIONS=""
}

wait_for_round_done() {
  local round_dir="$1"
  local final_ckpt="$2"
  local session="$3"
  local manifest="$final_ckpt/checkpoint_manifest.json"
  while true; do
    if [[ -f "$manifest" ]] && ! tmux has-session -t "$session" 2>/dev/null; then
      log "round done: $round_dir final=$final_ckpt"
      return 0
    fi
    if [[ -f "$manifest" ]]; then
      log "final checkpoint exists, waiting session exit: $session"
    else
      log "round running: $round_dir waiting final=$final_ckpt"
    fi
    sleep 180
  done
}

start_round() {
  local round="$1"
  local input_step="$2"
  local output_step="$3"
  local input_ckpt="$4"
  local base_port="$5"

  wait_for_checkpoint "$input_ckpt"
  wait_for_external_sessions

  local runtime_config
  runtime_config="$(ensure_runtime_config "$output_step")"
  local round_dir="$ROUND_ROOT/${RUN_PREFIX}_round${round}/no_oracle_${DATE_TAG}_round${round}_ckpt${input_step}_no_oracle"
  local session="run50_dagger_round${round}_ckpt${input_step}_no_oracle"
  local watchdog_session="run50_dagger_round${round}_force_train"

  if tmux has-session -t "$session" 2>/dev/null; then
    log "round session already exists: $session"
  else
    log "starting round=$round input=$input_ckpt output_step=$output_step dir=$round_dir"
    tmux new-session -d -s "$session" \
      "cd '$ROOT' && CKPT='$input_ckpt' BASE_DATA_CONFIG='$BASE_DATA_CONFIG' MODEL_CONFIG='$MODEL_CONFIG' RUNTIME_CONFIG='$runtime_config' ROUND_DIR='$round_dir' BASE_PORT='$base_port' TARGET_PER_SHARD='$TARGET_PER_SHARD' IDS_PER_SHARD='$IDS_PER_SHARD' MIN_TOTAL_CORRECTIONS='$MIN_TOTAL_CORRECTIONS' HABITAT_CONFIG='$HABITAT_CONFIG' bash tools/dagger/run_run50_no_oracle_round0_unattended.sh"
  fi

  if tmux has-session -t "$watchdog_session" 2>/dev/null; then
    log "watchdog session already exists: $watchdog_session"
  else
    tmux new-session -d -s "$watchdog_session" \
      "cd '$ROOT' && ROUND_DIR='$round_dir' MIN_SAMPLES='$MIN_SAMPLES' MAX_SECONDS='$MAX_SECONDS' CHECK_INTERVAL='$CHECK_INTERVAL' bash tools/dagger/force_train_after_collect_budget.sh"
    log "started watchdog: $watchdog_session"
  fi

  wait_for_round_done "$round_dir" "$round_dir/train/checkpoint-${output_step}" "$session"
  INPUT_CKPT="$round_dir/train/checkpoint-${output_step}"
}

main() {
  local round="$START_ROUND"
  local input_step="$START_STEP"
  local base_port="$BASE_PORT_START"
  log "continuous DAgger start round=$round step=$input_step end=$END_STEP input=$INPUT_CKPT"

  while [[ "$input_step" -lt "$END_STEP" ]]; do
    local output_step=$((input_step + STEP_DELTA))
    start_round "$round" "$input_step" "$output_step" "$INPUT_CKPT" "$base_port"
    round=$((round + 1))
    input_step="$output_step"
    base_port=$((base_port + 100))
  done

  log "continuous DAgger reached END_STEP=$END_STEP"
}

main "$@"
