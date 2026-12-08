#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

API_PROVIDER="${COT2_API_PROVIDER:-openai}"
API_KEY_ENV="${COT2_API_KEY_ENV:-OPENAI_API_KEY}"
if [[ "${API_PROVIDER}" == "anthropic" && "${COT2_API_KEY_ENV:-}" == "" ]]; then
  API_KEY_ENV="ANTHROPIC_AUTH_TOKEN"
fi

if [[ -z "${!API_KEY_ENV:-}" && "${COT2_WAIT_FOR_TMUX_KEY:-0}" == "1" ]]; then
  echo "Waiting for tmux global ${API_KEY_ENV} ..."
  while [[ -z "${!API_KEY_ENV:-}" ]]; do
    if command -v tmux >/dev/null 2>&1; then
      key_line="$(tmux show-environment "${API_KEY_ENV}" 2>/dev/null || true)"
      if [[ -z "${key_line}" ]]; then
        key_line="$(tmux show-environment -g "${API_KEY_ENV}" 2>/dev/null || true)"
      fi
      if [[ "${key_line}" == "${API_KEY_ENV}="* ]]; then
        export "${API_KEY_ENV}=${key_line#*=}"
        break
      fi
    fi
    sleep 30
  done
fi

: "${!API_KEY_ENV:?Set ${API_KEY_ENV} before running this script.}"

STAMP="${COT2_STAMP:-scalevln_$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${COT2_OUT_DIR:-outputs/data_generation/cot2/runs/cot2_${STAMP}}"
WORKERS="${COT2_WORKERS:-4}"
IMAGE_MAX_SIDE="${COT2_IMAGE_MAX_SIDE:-360}"
API_MAX_RETRIES="${COT2_API_MAX_RETRIES:-8}"
API_TIMEOUT="${COT2_API_TIMEOUT:-60}"
API_BASE_URL="${COT2_API_BASE_URL:-https://api.openai.com/v1}"
API_MODEL="${COT2_API_MODEL:-gpt-4o-mini}"
CONFIG="${COT2_CONFIG:-scripts/configs/data/enactive__upload_all_vln_ce+ovon_weighted_mixed_understander_cot2__h16.yaml}"

mkdir -p "${OUT_DIR}"

CANONICAL="${OUT_DIR}/cot2_vln_scalevln_125cm_0deg.jsonl"
REUSED="${OUT_DIR}/cot2_vln_scalevln_reused_variants.jsonl"
COMBINED="${OUT_DIR}/cot2_scalevln_all.jsonl"

quality_args=()
if [[ "${COT2_NO_STRICT_QUALITY:-0}" == "1" ]]; then
  quality_args+=(--no-strict-quality)
fi
if [[ "${COT2_SKIP_API_ERRORS:-1}" == "1" ]]; then
  quality_args+=(--skip-api-errors)
fi

uv run python tools/data/annotate_cot2_qwen_style.py \
  --dataset-root datasets/upload/125cm_0deg/VLN-CE-scalevln \
  --output-jsonl "${CANONICAL}" \
  --qa-output-jsonl "${OUT_DIR}/cot2_vln_scalevln_125cm_0deg_qa.jsonl" \
  --report "${OUT_DIR}/cot2_vln_scalevln_125cm_0deg.report.json" \
  --workers "${WORKERS}" \
  --api-base-url "${API_BASE_URL}" \
  --api-provider "${API_PROVIDER}" \
  --api-key-env "${API_KEY_ENV}" \
  --api-model "${API_MODEL}" \
  --api-image-max-side "${IMAGE_MAX_SIDE}" \
  --api-history-frames 8 \
  --api-video-key auto \
  --api-timeout "${API_TIMEOUT}" \
  --api-max-retries "${API_MAX_RETRIES}" \
  --resume \
  --overwrite \
  "${quality_args[@]}"

uv run python tools/data/reuse_vln_cot2_sidecar.py \
  --source-root datasets/upload/125cm_0deg/VLN-CE-scalevln \
  --source-sidecar "${CANONICAL}" \
  --target-root datasets/upload/125cm_30deg/VLN-CE-scalevln \
  --target-root datasets/upload/60cm_30deg/VLN-CE-scalevln \
  --output-jsonl "${REUSED}" \
  --report "${OUT_DIR}/cot2_vln_scalevln_reused_variants.report.json"

cat "${CANONICAL}" "${REUSED}" > "${COMBINED}"

if [[ "${COT2_MATERIALIZE:-1}" == "1" ]]; then
  uv run python tools/data/materialize_cot2_column.py \
    --dataset-root datasets/upload/125cm_0deg/VLN-CE-scalevln \
    --dataset-root datasets/upload/125cm_30deg/VLN-CE-scalevln \
    --dataset-root datasets/upload/60cm_30deg/VLN-CE-scalevln \
    --empty \
    --sidecar-jsonl "${COMBINED}" \
    --workers "${WORKERS}" \
    --overwrite \
    --apply \
    --report "${OUT_DIR}/materialize_cot2_scalevln.report.json"
fi

echo "Done. Canonical sidecar: ${CANONICAL}"
echo "Done. Reused sidecar: ${REUSED}"
echo "Done. Combined sidecar: ${COMBINED}"
