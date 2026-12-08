#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
CKPT="${CKPT:-output/run50_upload_all_vln_ce_ovon_h16_b10_1epoch_20260604/checkpoint-32000}"
PROMPT="${PROMPT:-scripts/configs/prompts/nothink.py}"
HABITAT_CONFIG="${HABITAT_CONFIG:-scripts/eval/configs/vln_r2r_no_oracle.yaml}"
BASE_DATA_CONFIG="${BASE_DATA_CONFIG:-}"
MODEL_CONFIG="${MODEL_CONFIG:-scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml}"
RUNTIME_CONFIG="${RUNTIME_CONFIG:-scripts/configs/runtime/vla__video_vit10_gen_mix_vlnbpe_nosummary_dagger.yaml}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-scripts/configs/runtime/accelerate/ds_zero2_g8.yaml}"
ROUND_DIR="${ROUND_DIR:-outputs/dagger/run50_ckpt32000_round0/no_oracle_${STAMP}}"
COLLECT_DIR="$ROUND_DIR/collect"
TRAIN_DIR="$ROUND_DIR/train"
LOG_DIR="$ROUND_DIR/logs"
IDS_FILE="$ROUND_DIR/ids.txt"
SHARDS="${SHARDS:-8}"
BASE_PORT="${BASE_PORT:-9998}"
TARGET_PER_SHARD="${TARGET_PER_SHARD:-25}"
IDS_PER_SHARD="${IDS_PER_SHARD:-80}"
SNAPSHOT_EVERY="${SNAPSHOT_EVERY:-5}"
MIN_TOTAL_CORRECTIONS="${MIN_TOTAL_CORRECTIONS:-8}"

if [[ -z "$BASE_DATA_CONFIG" ]]; then
  echo "error: BASE_DATA_CONFIG must point to an external data config; checkpoints do not contain dataset configuration" >&2
  exit 2
fi
if [[ ! -f "$BASE_DATA_CONFIG" ]]; then
  echo "error: BASE_DATA_CONFIG does not exist: $BASE_DATA_CONFIG" >&2
  exit 2
fi

mkdir -p "$COLLECT_DIR" "$TRAIN_DIR" "$LOG_DIR"

log() {
  echo "[$(date -Is)] $*" | tee -a "$ROUND_DIR/unattended.log"
}

make_ids() {
  local total=$((SHARDS * IDS_PER_SHARD))
  zcat benchmarks/Habitat-Navigation-Benchmark/data/vln_ce/raw_data/r2r/val_unseen/val_unseen.json.gz \
    | jq -r --argjson n "$total" '.episodes[0:$n][] | .episode_id' > "$IDS_FILE"
}

join_ids() {
  local shard="$1"
  python - "$IDS_FILE" "$shard" "$SHARDS" "$IDS_PER_SHARD" <<'PY'
import sys
ids = [x.strip() for x in open(sys.argv[1]) if x.strip()]
shard = int(sys.argv[2])
shards = int(sys.argv[3])
limit = int(sys.argv[4])
print(",".join(ids[shard::shards][:limit]))
PY
}

collect_shard() {
  local shard="$1"
  local gpu="$shard"
  local port=$((BASE_PORT + shard))
  local ids
  ids="$(join_ids "$shard")"
  local out="$COLLECT_DIR/shard_${shard}"
  log "collect shard=$shard gpu=$gpu port=$port target=$TARGET_PER_SHARD ids_head=${ids:0:80}"
  .venv/bin/python -m cli dagger collect "$CKPT" \
    --prompt "$PROMPT" \
    --output "$out" \
    --target "$TARGET_PER_SHARD" \
    --ids "$ids" \
    --habitat-config "$HABITAT_CONFIG" \
    --habitat-gpu "$gpu" \
    --server-cuda "$gpu" \
    --port "$port" \
    --context-mix none=1.0 \
    --snapshot-every "$SNAPSHOT_EVERY" \
    --mode hard_failure \
    --every-n 1
}

inspect_shards() {
  local inputs=()
  local total_corrections=0
  local shard
  for shard in $(seq 0 $((SHARDS - 1))); do
    local jsonl="$COLLECT_DIR/shard_${shard}/habitat/enactive_server_snapshots/dagger_samples/records/all_samples.jsonl"
    if [[ ! -s "$jsonl" ]]; then
      log "missing shard jsonl: $jsonl"
      continue
    fi
    inputs+=("$jsonl")
    .venv/bin/python -m cli dagger inspect "$jsonl" --no-check-images \
      > "$LOG_DIR/inspect_shard_${shard}.json" 2>&1 || true
    local c
    c="$(python - "$LOG_DIR/inspect_shard_${shard}.json" <<'PY'
import json, sys
try:
    print(json.load(open(sys.argv[1])).get("corrections", 0))
except Exception:
    print(0)
PY
)"
    total_corrections=$((total_corrections + c))
    log "inspect shard=$shard corrections=$c jsonl=$jsonl"
  done
  printf '%s\n' "${inputs[@]}" > "$ROUND_DIR/dagger_inputs.txt"
  echo "$total_corrections" > "$ROUND_DIR/total_corrections.txt"
  log "total corrections=$total_corrections inputs=${#inputs[@]}"
}

watchdog_reached_budget() {
  local watchdog_log="$ROUND_DIR/force_train_watchdog.log"
  [[ -f "$watchdog_log" ]] || return 1
  grep -qE 'sample budget reached|time budget reached' "$watchdog_log"
}

shard_sample_count() {
  local shard="$1"
  local jsonl="$COLLECT_DIR/shard_${shard}/habitat/enactive_server_snapshots/dagger_samples/records/all_samples.jsonl"
  if [[ -f "$jsonl" ]]; then
    wc -l < "$jsonl" 2>/dev/null || echo 0
  else
    echo 0
  fi
}

merge_and_train() {
  mapfile -t inputs < "$ROUND_DIR/dagger_inputs.txt"
  if [[ "${#inputs[@]}" -eq 0 ]]; then
    log "no DAgger inputs found; skip DAgger train"
    return 2
  fi
  local total_corrections
  total_corrections="$(cat "$ROUND_DIR/total_corrections.txt" 2>/dev/null || echo 0)"
  if [[ "$total_corrections" -lt "$MIN_TOTAL_CORRECTIONS" ]]; then
    log "corrections below threshold: $total_corrections < $MIN_TOTAL_CORRECTIONS; still training on available replay to keep GPUs busy"
  fi
  .venv/bin/python -m cli dagger merge "${inputs[@]}" \
    --output "$ROUND_DIR/replay/dagger_replay.jsonl" \
    --correction-only \
    --balance-by-failure-type \
    --sample-window-size 50000 \
    --min-corrections 1 \
    > "$LOG_DIR/merge.json" 2>&1

  .venv/bin/python -m cli dagger build-data-config \
    --base-data-config "$BASE_DATA_CONFIG" \
    --dagger-jsonl "$ROUND_DIR/replay/dagger_replay.jsonl" \
    --output "$ROUND_DIR/configs/data_with_dagger.yaml" \
    --correction-only \
    > "$LOG_DIR/build_data_config.json" 2>&1

  log "starting DAgger train: $TRAIN_DIR"
  MODEL_CONFIG_FILE="$MODEL_CONFIG" \
  DATASET_CONFIG_FILE="$ROUND_DIR/configs/data_with_dagger.yaml" \
  TRAIN_RUNTIME_CONFIG_FILE="$RUNTIME_CONFIG" \
  ACCELERATE_CONFIG="$ACCELERATE_CONFIG" \
  OUTPUT_DIR="$TRAIN_DIR" \
  RESUME_CHECKPOINT="$CKPT" \
  CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  WANDB_NAME="run50_dagger_no_oracle_round0_${STAMP}" \
    bash scripts/entrypoints/train/train_enactive.sh \
    > "$LOG_DIR/train.log" 2>&1
}

main() {
  log "round dir: $ROUND_DIR"
  make_ids
  log "generated ids: $(wc -l < "$IDS_FILE")"

  local shard
  for shard in $(seq 0 $((SHARDS - 1))); do
    collect_shard "$shard" > "$LOG_DIR/collect_shard_${shard}.log" 2>&1 &
    echo $! > "$LOG_DIR/collect_shard_${shard}.pid"
    sleep 3
  done

  local failed=0
  local terminated=0
  for shard in $(seq 0 $((SHARDS - 1))); do
    local pid
    pid="$(cat "$LOG_DIR/collect_shard_${shard}.pid")"
    if ! wait "$pid"; then
      if watchdog_reached_budget; then
        local samples
        samples="$(shard_sample_count "$shard")"
        log "collect shard terminated after watchdog: shard=$shard pid=$pid samples=$samples"
        terminated=$((terminated + 1))
      else
        log "collect shard failed: shard=$shard pid=$pid"
        failed=$((failed + 1))
      fi
    else
      log "collect shard completed: shard=$shard"
    fi
  done
  log "collect phase done failed=$failed terminated_after_watchdog=$terminated"

  inspect_shards
  merge_and_train
  log "unattended round complete"
}

main "$@"
