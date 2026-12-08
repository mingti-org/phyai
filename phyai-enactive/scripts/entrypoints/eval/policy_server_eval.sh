#!/usr/bin/env bash
# Sim-agnostic closed-loop eval/DAgger launcher.
#
# Starts the online policy server (canonical adapter by default) and, when a
# local client hook exists at clients/<backend>.sh, drives the
# collect/eval loop until $OUT/result.json reaches $TARGET lines or the finite
# retry budget is exhausted. Without a
# hook (e.g. UE, whose client runs on a Windows machine) the server runs in
# the foreground and remote clients connect to $PORT.
#
# Adding an environment: normalize its client payload to the canonical Enactive
# observation contract and, only if its client runs on this machine, drop a
# clients/<name>.sh hook.
set -u

SCRIPT_PATH="${BASH_SOURCE[0]}"
while [[ -L "$SCRIPT_PATH" ]]; do
  SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
  SCRIPT_PATH="$(readlink "$SCRIPT_PATH")"
  [[ "$SCRIPT_PATH" != /* ]] && SCRIPT_PATH="$SCRIPT_DIR/$SCRIPT_PATH"
done
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  POLICY_SERVER_CMD=("$REPO_ROOT/.venv/bin/python" -m enactive.runtime.inference.server)
else
  POLICY_SERVER_CMD=(uv run --group eval python -m enactive.runtime.inference.server)
fi

ENACTIVE_CLIENT_BACKEND="${ENACTIVE_CLIENT_BACKEND:-habitat}"
CLIENT_HOOK="$SCRIPT_DIR/clients/$ENACTIVE_CLIENT_BACKEND.sh"

: "${OUT:?OUT is required}"
: "${PORT:?PORT is required}"
: "${GPU:?GPU is required}"
: "${MODEL:?MODEL is required}"
: "${PROMPT:?PROMPT is required}"

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
export REPO_ROOT OUT PORT GPU MODEL PROMPT
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$ENACTIVE_CLIENT_BACKEND" == hm3d || "$ENACTIVE_CLIENT_BACKEND" == ovon ]]; then
  export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
  export no_proxy="$NO_PROXY"
  if [[ "${TARGET:-0}" != 0 || "${ENACTIVE_DAGGER_COLLECT:-0}" != 0 ]]; then
    echo "$ENACTIVE_CLIENT_BACKEND single-environment pass requires TARGET=0 and no DAgger" >&2
    exit 2
  fi
fi

run_policy_server() {
  cd "$REPO_ROOT" || exit 1
  CUDA_VISIBLE_DEVICES="$GPU" \
    ENACTIVE_SIM_MODEL_PATH="$MODEL" \
    ENACTIVE_SIM_PROMPT_PATH="$PROMPT" \
    ENACTIVE_SIM_CONTEXT_MIX=none=1.0 \
    ENACTIVE_SIM_SAVE_SNAPSHOTS="${ENACTIVE_SIM_SAVE_SNAPSHOTS:-0}" \
    ENACTIVE_SIM_DISABLE_PAST_ACTIONS="${ENACTIVE_SIM_DISABLE_PAST_ACTIONS:-0}" \
    ENACTIVE_DAGGER_COLLECT="${ENACTIVE_DAGGER_COLLECT:-0}" \
    ENACTIVE_DAGGER_DIR="${ENACTIVE_DAGGER_DIR:-dagger_samples}" \
    ENACTIVE_DAGGER_EVERY_N="${ENACTIVE_DAGGER_EVERY_N:-1}" \
    ENACTIVE_DAGGER_NEAR_GOAL_M="${ENACTIVE_DAGGER_NEAR_GOAL_M:-1.0}" \
    ENACTIVE_DAGGER_WALL_STAGNATION_TRIGGER_STEPS="${ENACTIVE_DAGGER_WALL_STAGNATION_TRIGGER_STEPS:-3}" \
    ENACTIVE_DAGGER_EXECUTE_CORRECTIONS="${ENACTIVE_DAGGER_EXECUTE_CORRECTIONS:-0}" \
    ENACTIVE_DAGGER_SINGLE_STEP_STUDENT="${ENACTIVE_DAGGER_SINGLE_STEP_STUDENT:-0}" \
    ENACTIVE_DAGGER_MODE="${ENACTIVE_DAGGER_MODE:-hard_failure}" \
    ENACTIVE_DAGGER_BETA="${ENACTIVE_DAGGER_BETA:-}" \
    ENACTIVE_DAGGER_GT_DIVERGENCE_DELTA_M="${ENACTIVE_DAGGER_GT_DIVERGENCE_DELTA_M:-0.08}" \
    ENACTIVE_DAGGER_GT_DIVERGENCE_ABS_M="${ENACTIVE_DAGGER_GT_DIVERGENCE_ABS_M:-0.35}" \
    ENACTIVE_DAGGER_INVERSE_SUFFIX_ACTIONS="${ENACTIVE_DAGGER_INVERSE_SUFFIX_ACTIONS:-3}" \
    ENACTIVE_DAGGER_INVERSE_REJOIN_STEPS="${ENACTIVE_DAGGER_INVERSE_REJOIN_STEPS:-24}" \
    ENACTIVE_DAGGER_INVERSE_REJOIN_LOOKAHEAD_POINTS="${ENACTIVE_DAGGER_INVERSE_REJOIN_LOOKAHEAD_POINTS:-3}" \
    ENACTIVE_DAGGER_ORACLE_GOAL_RADIUS="${ENACTIVE_DAGGER_ORACLE_GOAL_RADIUS:-0.35}" \
    ENACTIVE_DAGGER_ORACLE_MAX_STEPS="${ENACTIVE_DAGGER_ORACLE_MAX_STEPS:-80}" \
    ENACTIVE_DAGGER_ORACLE_REJOIN_MIN_FORWARD_M="${ENACTIVE_DAGGER_ORACLE_REJOIN_MIN_FORWARD_M:-0.75}" \
    ENACTIVE_DAGGER_TARGET_PATH_LENGTH_M="${ENACTIVE_DAGGER_TARGET_PATH_LENGTH_M:-1.5}" \
    ENACTIVE_DAGGER_TEACHER_LABEL_MODE="${ENACTIVE_DAGGER_TEACHER_LABEL_MODE:-reference_path}" \
    ENACTIVE_DAGGER_REPLAY_TEACHER_DECEL_ZONE_M="${ENACTIVE_DAGGER_REPLAY_TEACHER_DECEL_ZONE_M:-1.5}" \
    ENACTIVE_DAGGER_POST_ERROR_DISTANCE_M="${ENACTIVE_DAGGER_POST_ERROR_DISTANCE_M:-2.0}" \
    ENACTIVE_DAGGER_HOLD_DISTANCE_M="${ENACTIVE_DAGGER_HOLD_DISTANCE_M:-1.5}" \
    ENACTIVE_DAGGER_REJOIN_MAX_DISTANCE_M="${ENACTIVE_DAGGER_REJOIN_MAX_DISTANCE_M:-20.0}" \
    ENACTIVE_DAGGER_ORACLE_STOP_AT_FINAL="${ENACTIVE_DAGGER_ORACLE_STOP_AT_FINAL:-1}" \
    ENACTIVE_DAGGER_STOP_AT_FINAL_RADIUS_M="${ENACTIVE_DAGGER_STOP_AT_FINAL_RADIUS_M:-1.0}" \
    ENACTIVE_DAGGER_DATASET_FORMAT="${ENACTIVE_DAGGER_DATASET_FORMAT:-jsonl}" \
    ENACTIVE_DAGGER_DEMO_DATASET="${ENACTIVE_DAGGER_DEMO_DATASET:-}" \
    ENACTIVE_SIM_PORT="$PORT" \
    ENACTIVE_SIM_DEBUG_DIR="$OUT/enactive_server_snapshots" \
    exec "${POLICY_SERVER_CMD[@]}"
}

if [[ ! -f "$CLIENT_HOOK" ]]; then
  echo "[policy_server] no local client hook for '$ENACTIVE_CLIENT_BACKEND' (clients/$ENACTIVE_CLIENT_BACKEND.sh)."
  echo "[policy_server] starting online policy server in the foreground on port $PORT;"
  echo "[policy_server] connect your remote client (UE: -Protocol=evalsim -ServerUrl=http://<host>:$PORT)."
  run_policy_server
  exit $?
fi

TARGET="${TARGET:-0}"
IDS="${IDS:-}"
MAX_ATTEMPTS="${ENACTIVE_EVAL_MAX_ATTEMPTS:-3}"
if [[ ! "$MAX_ATTEMPTS" =~ ^[1-9][0-9]*$ ]]; then
  echo "ENACTIVE_EVAL_MAX_ATTEMPTS must be a positive integer, got '$MAX_ATTEMPTS'" >&2
  exit 2
fi
export TARGET IDS
attempt=0
server_pid=""

cleanup() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

while true; do
  n=0
  if [[ -f "$OUT/result.json" ]]; then
    n=$(wc -l < "$OUT/result.json")
  fi
  if [[ "$TARGET" -gt 0 && "$n" -ge "$TARGET" ]]; then
    echo "done results=$n $(date -Is)"
    break
  fi
  if [[ "$attempt" -ge "$MAX_ATTEMPTS" ]]; then
    echo "failed attempts=$attempt results=$n target=$TARGET $(date -Is)" | tee -a "$OUT/status.txt" >&2
    exit 1
  fi
  attempt=$((attempt + 1))
  echo "attempt=$attempt results=$n $(date -Is)" >> "$OUT/status.txt"

  run_policy_server >> "$OUT/server.log" 2>&1 &
  server_pid=$!

  ready=0
  for _ in $(seq 1 240); do
    if (: > /dev/tcp/127.0.0.1/"$PORT") >/dev/null 2>&1; then
      ready=1
      break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
      break
    fi
    sleep 2
  done

  if [[ "$ready" != 1 ]]; then
    echo "server_not_ready $(date -Is)" >> "$OUT/status.txt"
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=""
    if [[ "$ENACTIVE_CLIENT_BACKEND" == hm3d || "$ENACTIVE_CLIENT_BACKEND" == ovon ]]; then
      exit 1
    fi
    sleep 5
    continue
  fi

  bash "$CLIENT_HOOK"
  client_status=$?
  echo "client_status=$client_status $(date -Is)" >> "$OUT/status.txt"

  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
  if [[ "$TARGET" -le 0 ]]; then
    if [[ "$client_status" -ne 0 ]]; then
      echo "failed client_status=$client_status $(date -Is)" >> "$OUT/status.txt"
      exit "$client_status"
    fi
    n=0
    if [[ -f "$OUT/result.json" ]]; then
      n=$(wc -l < "$OUT/result.json")
    fi
    echo "done results=$n $(date -Is)"
    break
  fi
  sleep 10
done
