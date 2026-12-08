#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT" || exit 1

ROUND_DIR="${ROUND_DIR:?ROUND_DIR is required}"
MIN_SAMPLES="${MIN_SAMPLES:-120}"
MAX_SECONDS="${MAX_SECONDS:-2700}"
CHECK_INTERVAL="${CHECK_INTERVAL:-60}"

log() {
  echo "[$(date -Is)] $*" | tee -a "$ROUND_DIR/force_train_watchdog.log"
}

sample_count() {
  local total=0
  local f n
  for f in "$ROUND_DIR"/collect/shard_*/habitat/enactive_server_snapshots/dagger_samples/records/all_samples.jsonl; do
    [[ -f "$f" ]] || continue
    n="$(wc -l < "$f" 2>/dev/null || echo 0)"
    total=$((total + n))
  done
  echo "$total"
}

kill_collect_pids() {
  local pidfile pid
  for pidfile in "$ROUND_DIR"/logs/collect_shard_*.pid; do
    [[ -f "$pidfile" ]] || continue
    pid="$(cat "$pidfile" 2>/dev/null || true)"
    [[ -n "$pid" ]] || continue
    if kill -0 "$pid" 2>/dev/null; then
      log "terminating collect tree pid=$pid"
      kill_tree "$pid" TERM
    fi
  done
}

kill_tree() {
  local root="$1"
  local sig="${2:-TERM}"
  local child
  for child in $(pgrep -P "$root" 2>/dev/null || true); do
    kill_tree "$child" "$sig"
  done
  kill "-$sig" "$root" 2>/dev/null || true
}

main() {
  local start now elapsed samples
  start="$(date +%s)"
  log "watchdog start round=$ROUND_DIR min_samples=$MIN_SAMPLES max_seconds=$MAX_SECONDS"
  while true; do
    now="$(date +%s)"
    elapsed=$((now - start))
    samples="$(sample_count)"
    log "progress elapsed=${elapsed}s samples=$samples"
    if [[ "$samples" -ge "$MIN_SAMPLES" ]]; then
      log "sample budget reached: $samples >= $MIN_SAMPLES"
      kill_collect_pids
      exit 0
    fi
    if [[ "$elapsed" -ge "$MAX_SECONDS" ]]; then
      log "time budget reached: ${elapsed}s >= ${MAX_SECONDS}s; forcing train with partial samples=$samples"
      kill_collect_pids
      exit 0
    fi
    sleep "$CHECK_INTERVAL"
  done
}

main "$@"
