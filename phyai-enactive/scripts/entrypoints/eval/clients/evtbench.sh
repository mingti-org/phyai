#!/usr/bin/env bash
# Local EVTBench hook for policy_server_eval.sh.
set -u

EVTBENCH_ROOT="${EVTBENCH_ROOT:-$REPO_ROOT/benchmarks/EVTBench}"
EVTBENCH_PYTHON="${EVTBENCH_PYTHON:-$REPO_ROOT/.venv/bin/python}"
EVTBENCH_CONFIG="${EVTBENCH_CONFIG:-stt}"
EVTBENCH_NUM_EPISODES="${EVTBENCH_NUM_EPISODES:-${TARGET:-10}}"
if [[ "$EVTBENCH_NUM_EPISODES" -eq 0 ]]; then
  EVTBENCH_NUM_EPISODES=-1
fi
EPISODE_INDEX_ARGS=()
if [[ -n "${EVTBENCH_EPISODE_INDICES_FILE:-}" ]]; then
  EPISODE_INDEX_ARGS=(--episode-indices-file "$EVTBENCH_EPISODE_INDICES_FILE")
fi
SNAPSHOT_ARGS=()
if [[ "${ENACTIVE_SIM_SAVE_SNAPSHOTS:-0}" == "1" ]]; then
  SNAPSHOT_ARGS=(--save-snapshots)
fi
ACTION_EXECUTION_ARGS=()
if [[ -n "${EVTBENCH_ACTION_EXECUTE_HORIZON:-}" ]]; then
  ACTION_EXECUTION_ARGS=(--action-execute-horizon "$EVTBENCH_ACTION_EXECUTE_HORIZON")
fi
CAMERA_PROFILE_ARGS=()
if [[ -n "${EVTBENCH_CAMERA_PROFILE:-}" ]]; then
  CAMERA_PROFILE_ARGS=(--env-profile "$EVTBENCH_CAMERA_PROFILE")
fi
REPLAY_TEACHER_ARGS=()
replay_mode="${EVTBENCH_REPLAY_TEACHER_MODE:-}"
replay_config="${EVTBENCH_REPLAY_TEACHER_CONFIG:-}"
replay_sha256="${EVTBENCH_REPLAY_TEACHER_CONFIG_SHA256:-}"
if [[ -n "$replay_mode" || -n "$replay_config" || -n "$replay_sha256" ]]; then
  if [[ -z "$replay_mode" || -z "$replay_config" || -z "$replay_sha256" ]]; then
    echo "EVTBench replay teacher mode, config, and SHA-256 must be set together" >&2
    exit 2
  fi
  REPLAY_TEACHER_ARGS=(
    --replay-teacher-mode "$replay_mode"
    --replay-teacher-config "$replay_config"
    --replay-teacher-config-sha256 "$replay_sha256"
  )
fi

cd "$REPO_ROOT" || exit 1
CUDA_VISIBLE_DEVICES="$GPU" \
EGL_VISIBLE_DEVICES="$GPU" \
  "$REPO_ROOT/.venv/bin/python" scripts/entrypoints/realworld/deploy_client.py \
    --backend evtbench \
    --server-url "http://127.0.0.1:$PORT/act" \
    --server-debug-output "$OUT/enactive_server_snapshots" \
    --output "$OUT" \
    --navigation-task tracking \
    --env-root "$EVTBENCH_ROOT" \
    --env-python "$EVTBENCH_PYTHON" \
    --env-config "$EVTBENCH_CONFIG" \
    "${REPLAY_TEACHER_ARGS[@]}" \
    "${CAMERA_PROFILE_ARGS[@]}" \
    --eval-split "${EVTBENCH_DATASET_SPLIT:-val}" \
    --num-episodes "$EVTBENCH_NUM_EPISODES" \
    "${EPISODE_INDEX_ARGS[@]}" \
    "${ACTION_EXECUTION_ARGS[@]}" \
    --max-act-calls 300 \
    "${SNAPSHOT_ARGS[@]}" \
    --timeout 300 >> "$OUT/client.log" 2>&1
client_status=$?

if [[ -f "$OUT/summary.json" ]]; then
  "$REPO_ROOT/.venv/bin/python" - "$OUT/summary.json" "$OUT/result.json" <<'PY'
import json
import pathlib
import sys

summary = json.loads(pathlib.Path(sys.argv[1]).read_text())
with pathlib.Path(sys.argv[2]).open("w") as handle:
    for episode in summary["episodes"]:
        handle.write(json.dumps(episode, ensure_ascii=False) + "\n")
PY
fi

exit "$client_status"
