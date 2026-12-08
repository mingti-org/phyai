#!/usr/bin/env bash
# Habitat local client hook for policy_server_eval.sh — launches the VLN-CE
# evaluator against the already-running online policy server. All knobs arrive via
# exported env (OUT/PORT/GPU/IDS/REPO_ROOT).
set -u

HABITAT_ROOT="${HABITAT_ROOT:-$REPO_ROOT/benchmarks/Habitat-Navigation-Benchmark}"
if [[ "$HABITAT_ROOT" != /* ]]; then
  HABITAT_ROOT="$REPO_ROOT/$HABITAT_ROOT"
fi
EVALUATOR="$HABITAT_ROOT/scripts/eval/eval_main.py"
if [[ ! -f "$EVALUATOR" ]]; then
  printf 'Habitat evaluator missing at %s. For the default checkout, run git submodule update --init -- benchmarks/Habitat-Navigation-Benchmark.\n' "$EVALUATOR" >&2
  exit 2
fi
HABITAT_PYTHON="${HABITAT_PYTHON:-$REPO_ROOT/.venv/bin/python}"
if [[ "$HABITAT_PYTHON" == */* && "$HABITAT_PYTHON" != /* ]]; then
  HABITAT_PYTHON="$REPO_ROOT/$HABITAT_PYTHON"
fi
EVAL_EPISODE_ARGS=()
if [[ -n "${IDS:-}" ]]; then
  EVAL_EPISODE_ARGS=(--eval_episode_ids "$IDS")
fi
MAX_EVAL_EPISODE_ARGS=()
if [[ -n "${MAX_EVAL_EPISODES:-}" && "${MAX_EVAL_EPISODES:-0}" -gt 0 ]]; then
  MAX_EVAL_EPISODE_ARGS=(--max_eval_episodes "$MAX_EVAL_EPISODES")
fi
SHARD_ARGS=(
  --shard_rank "${HABITAT_SHARD_RANK:-0}"
  --num_shards "${HABITAT_NUM_SHARDS:-1}"
)
if [[ -n "${HABITAT_EXCLUDE_EPISODE_IDS_FILE:-}" ]]; then
  SHARD_ARGS+=(--exclude_episode_ids_file "$HABITAT_EXCLUDE_EPISODE_IDS_FILE")
fi
SNAPSHOT_ARGS=()
if [[ "${ENACTIVE_SIM_SAVE_SNAPSHOTS:-0}" == "1" ]]; then
  SNAPSHOT_ARGS=(--save-snapshots)
fi

cd "$HABITAT_ROOT" || exit 1
PYTHONPATH="$REPO_ROOT:$HABITAT_ROOT:$HABITAT_ROOT/habitat-lab/habitat-lab" \
EGL_VISIBLE_DEVICES="$GPU" \
CUDA_VISIBLE_DEVICES="$GPU" \
HABITAT_CLIENT_TIMEOUT=300 \
HABITAT_QUERY_SERVER_DURING_ORACLE="${HABITAT_QUERY_SERVER_DURING_ORACLE:-0}" \
  exec "$HABITAT_PYTHON" "$EVALUATOR" \
    --habitat_config_path "${HABITAT_CONFIG:-scripts/eval/configs/vln_r2r_no_oracle.yaml}" \
    --eval_split "${HABITAT_EVAL_SPLIT:-val_unseen}" \
    --navigation-task vln \
    --policy-host 127.0.0.1 \
    --policy-port "$PORT" \
    --output_path "$OUT" \
    --init_look_down_steps "${INIT_LOOK_DOWN_STEPS:-2}" \
    --success_distance "${SUCCESS_DISTANCE:-1.0}" \
    --max_steps "${MAX_STEPS:-500}" \
    --sim_gpu 0 \
    "${EVAL_EPISODE_ARGS[@]}" \
    "${MAX_EVAL_EPISODE_ARGS[@]}" \
    "${SHARD_ARGS[@]}" \
    "${SNAPSHOT_ARGS[@]}" >> "$OUT/client.log" 2>&1
