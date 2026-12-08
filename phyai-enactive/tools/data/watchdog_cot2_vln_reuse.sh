#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

API_PROVIDER="${COT2_API_PROVIDER:-openai}"
API_KEY_ENV="${COT2_API_KEY_ENV:-OPENAI_API_KEY}"
if [[ "${API_PROVIDER}" == "anthropic" && "${COT2_API_KEY_ENV:-}" == "" ]]; then
  API_KEY_ENV="ANTHROPIC_AUTH_TOKEN"
fi
: "${!API_KEY_ENV:?Set ${API_KEY_ENV} before running watchdog.}"

STAMP="${COT2_STAMP:-20260617_gpt55_360_vln_reuse_mintibot}"
OUT_DIR="${COT2_OUT_DIR:-outputs/data_generation/cot2/runs/cot2_${STAMP}}"
LOG="${COT2_WATCHDOG_LOG:-${OUT_DIR}/watchdog.log}"
RESTART_SLEEP="${COT2_RESTART_SLEEP:-300}"
MAX_RESTARTS="${COT2_MAX_RESTARTS:-0}"

mkdir -p "${OUT_DIR}" "$(dirname "${LOG}")"

restart_count=0
while true; do
  start_ts="$(date -Is)"
  echo "[${start_ts}] start run restart_count=${restart_count} workers=${COT2_WORKERS:-4}" | tee -a "${LOG}"
  set +e
  bash tools/data/run_cot2_vln_reuse_ovon.sh 2>&1 | tee -a "${LOG}"
  status="${PIPESTATUS[0]}"
  set -e
  end_ts="$(date -Is)"
  echo "[${end_ts}] run exited status=${status}" | tee -a "${LOG}"
  if [[ "${status}" == "0" ]]; then
    break
  fi
  restart_count=$((restart_count + 1))
  if [[ "${MAX_RESTARTS}" != "0" && "${restart_count}" -ge "${MAX_RESTARTS}" ]]; then
    echo "[${end_ts}] reached max restarts: ${MAX_RESTARTS}" | tee -a "${LOG}"
    exit "${status}"
  fi
  echo "[${end_ts}] sleeping ${RESTART_SLEEP}s before restart" | tee -a "${LOG}"
  sleep "${RESTART_SLEEP}"
done
