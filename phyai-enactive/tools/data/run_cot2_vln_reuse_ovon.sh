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

STAMP="${COT2_STAMP:-20260617_gpt55_360_vln_reuse_ovon}"
OUT_DIR="${COT2_OUT_DIR:-outputs/data_generation/cot2/runs/cot2_${STAMP}}"
WORKERS="${COT2_WORKERS:-4}"
IMAGE_MAX_SIDE="${COT2_IMAGE_MAX_SIDE:-360}"
API_MAX_RETRIES="${COT2_API_MAX_RETRIES:-8}"
API_BASE_URL="${COT2_API_BASE_URL:-https://infra.reedpilot.com:8888/v1}"
API_MODEL="${COT2_API_MODEL:-gpt-5.5}"
CONFIG="${COT2_CONFIG:-scripts/configs/data/enactive__upload_all_vln_ce+ovon_weighted_mixed_understander_cot2__h16.yaml}"

mkdir -p "${OUT_DIR}"

annotate() {
  local name="$1"
  local root="$2"
  local video_keys="${3:-auto}"
  local quality_args=()
  if [[ "${COT2_NO_STRICT_QUALITY:-0}" == "1" ]]; then
    quality_args+=(--no-strict-quality)
  fi
  uv run python tools/data/annotate_cot2_qwen_style.py \
    --dataset-root "${root}" \
    --output-jsonl "${OUT_DIR}/cot2_${name}.jsonl" \
    --qa-output-jsonl "${OUT_DIR}/cot2_${name}_qa.jsonl" \
    --report "${OUT_DIR}/cot2_${name}.report.json" \
    --workers "${WORKERS}" \
    --api-base-url "${API_BASE_URL}" \
    --api-provider "${API_PROVIDER}" \
    --api-key-env "${API_KEY_ENV}" \
    --api-model "${API_MODEL}" \
    --api-image-max-side "${IMAGE_MAX_SIDE}" \
    --api-history-frames 8 \
    --api-video-key "${video_keys}" \
    --api-max-retries "${API_MAX_RETRIES}" \
    --resume \
    --overwrite \
    "${quality_args[@]}"
}

reuse_vln() {
  local name="$1"
  local source_root="$2"
  local source_sidecar="$3"
  shift 3
  local args=()
  for target_root in "$@"; do
    args+=(--target-root "${target_root}")
  done
  uv run python tools/data/reuse_vln_cot2_sidecar.py \
    --source-root "${source_root}" \
    --source-sidecar "${source_sidecar}" \
    "${args[@]}" \
    --output-jsonl "${OUT_DIR}/cot2_${name}_reused_variants.jsonl" \
    --report "${OUT_DIR}/cot2_${name}_reused_variants.report.json"
}

if [[ "${COT2_INCLUDE_R2R:-1}" == "1" ]]; then
  annotate "vln_r2r_125cm_0deg" "datasets/upload/125cm_0deg/VLN-CE-r2r"
  reuse_vln \
    "vln_r2r" \
    "datasets/upload/125cm_0deg/VLN-CE-r2r" \
    "${OUT_DIR}/cot2_vln_r2r_125cm_0deg.jsonl" \
    "datasets/upload/125cm_30deg/VLN-CE-r2r" \
    "datasets/upload/125cm_45deg/VLN-CE-r2r" \
    "datasets/upload/60cm_15deg/VLN-CE-r2r" \
    "datasets/upload/60cm_30deg/VLN-CE-r2r"
fi

if [[ "${COT2_INCLUDE_RXR:-1}" == "1" ]]; then
  annotate "vln_rxr_125cm_0deg" "datasets/upload/125cm_0deg/VLN-CE-rxr"
  reuse_vln \
    "vln_rxr" \
    "datasets/upload/125cm_0deg/VLN-CE-rxr" \
    "${OUT_DIR}/cot2_vln_rxr_125cm_0deg.jsonl" \
    "datasets/upload/125cm_30deg/VLN-CE-rxr" \
    "datasets/upload/125cm_45deg/VLN-CE-rxr" \
    "datasets/upload/60cm_15deg/VLN-CE-rxr" \
    "datasets/upload/60cm_30deg/VLN-CE-rxr"
fi

if [[ "${COT2_INCLUDE_SCALEVLN:-1}" == "1" ]]; then
  annotate "vln_scalevln_125cm_0deg" "datasets/upload/125cm_0deg/VLN-CE-scalevln"
  reuse_vln \
    "vln_scalevln" \
    "datasets/upload/125cm_0deg/VLN-CE-scalevln" \
    "${OUT_DIR}/cot2_vln_scalevln_125cm_0deg.jsonl" \
    "datasets/upload/125cm_30deg/VLN-CE-scalevln" \
    "datasets/upload/60cm_30deg/VLN-CE-scalevln"
fi

if [[ "${COT2_INCLUDE_OVON:-1}" == "1" ]]; then
  annotate "ovon_four_view" "datasets/upload/ovon-habitat-lerobot-dataset" "video.front,video.right,video.rear,video.left"
fi

COMBINED="${OUT_DIR}/cot2_all_vln_reuse"
if [[ "${COT2_INCLUDE_OVON:-1}" == "1" ]]; then
  COMBINED="${COMBINED}_ovon"
fi
COMBINED="${COMBINED}.jsonl"

combine_inputs=(
)
if [[ "${COT2_INCLUDE_R2R:-1}" == "1" ]]; then
  combine_inputs+=(
    "${OUT_DIR}/cot2_vln_r2r_125cm_0deg.jsonl"
    "${OUT_DIR}/cot2_vln_r2r_reused_variants.jsonl"
  )
fi
if [[ "${COT2_INCLUDE_RXR:-1}" == "1" ]]; then
  combine_inputs+=(
    "${OUT_DIR}/cot2_vln_rxr_125cm_0deg.jsonl"
    "${OUT_DIR}/cot2_vln_rxr_reused_variants.jsonl"
  )
fi
if [[ "${COT2_INCLUDE_SCALEVLN:-1}" == "1" ]]; then
  combine_inputs+=(
    "${OUT_DIR}/cot2_vln_scalevln_125cm_0deg.jsonl"
    "${OUT_DIR}/cot2_vln_scalevln_reused_variants.jsonl"
  )
fi
if [[ "${COT2_INCLUDE_OVON:-1}" == "1" ]]; then
  combine_inputs+=("${OUT_DIR}/cot2_ovon_four_view.jsonl")
fi
if [[ "${#combine_inputs[@]}" -gt 0 ]]; then
  cat "${combine_inputs[@]}" > "${COMBINED}"
fi

if [[ "${COT2_MATERIALIZE:-0}" == "1" ]]; then
  uv run python tools/data/materialize_cot2_column.py \
    --config "${CONFIG}" \
    --empty \
    --sidecar-jsonl "${COMBINED}" \
    --workers "${WORKERS}" \
    --overwrite \
    --apply \
    --report "${OUT_DIR}/materialize_cot2.report.json"
fi

echo "Done. Sidecar: ${COMBINED}"
