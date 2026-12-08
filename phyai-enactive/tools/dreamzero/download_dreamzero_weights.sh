#!/usr/bin/env bash
# 下载 DreamZero 推理需要的 3 套权重到 ${DREAMZERO_MODELS}（必传，没有默认值）。
# 必须先跑 setup_dreamzero_venv.sh。
#
# 网络：huggingface.co 国内通常不可达，必须挂代理。脚本支持两种方式：
#   1) 显式 HF_PROXY=http://127.0.0.1:7890（推荐）— 仅给 HF 走代理，不污染其他网络
#   2) 已经导出 HTTPS_PROXY 也会被识别
# huggingface 网络真的不通时设置 HF_ENDPOINT=https://hf-mirror.com 用国内镜像。
set -euo pipefail

if [[ -z "${DREAMZERO_VENV:-}" ]]; then
  echo "DREAMZERO_VENV is required (path to dreamzero venv created by setup_dreamzero_venv.sh)." >&2
  exit 1
fi
if [[ -z "${DREAMZERO_MODELS:-}" ]]; then
  echo "DREAMZERO_MODELS is required (target directory for the 3 weight repos)." >&2
  exit 1
fi
VENV_DIR="${DREAMZERO_VENV}"
MODELS_DIR="${DREAMZERO_MODELS}"
HF_BIN="${VENV_DIR}/bin/hf"

if [[ ! -x "${HF_BIN}" ]]; then
  echo "hf CLI not found: ${HF_BIN}. Run setup_dreamzero_venv.sh first." >&2
  exit 1
fi

# 代理：优先 HF_PROXY，其次已有的 HTTPS_PROXY。
# HF_ENDPOINT 用国内镜像（如 https://hf-mirror.com）通常比代理直连 huggingface.co 更稳。
# 如果设了 HF_ENDPOINT，自动取消代理（避免镜像走代理反而被拦）。
if [[ -n "${HF_ENDPOINT:-}" ]]; then
  echo "[download] Using HF_ENDPOINT=${HF_ENDPOINT} (proxy auto-cleared)"
  unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
elif [[ -n "${HF_PROXY:-}" ]]; then
  export HTTPS_PROXY="${HF_PROXY}"
  export HTTP_PROXY="${HF_PROXY}"
  export https_proxy="${HF_PROXY}"
  export http_proxy="${HF_PROXY}"
  echo "[download] Using HF_PROXY=${HF_PROXY}"
elif [[ -n "${HTTPS_PROXY:-}" ]]; then
  echo "[download] Using inherited HTTPS_PROXY=${HTTPS_PROXY}"
else
  echo "[download] WARNING: no proxy / endpoint set. huggingface.co may be unreachable in CN." >&2
  echo "[download] Recommended: export HF_ENDPOINT=https://hf-mirror.com (国内镜像，无需代理)" >&2
fi

# hf-xet (后端高速断点续传) 已经被 huggingface_hub 0.36 自动启用，无需额外配置。
# 启用 hf_transfer 加速下载（多线程分块）。
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

mkdir -p "${MODELS_DIR}"

declare -A REPOS=(
  ["DreamZero-DROID"]="GEAR-Dreams/DreamZero-DROID"
  ["Wan2.1-I2V-14B-480P"]="Wan-AI/Wan2.1-I2V-14B-480P"
  ["umt5-xxl"]="google/umt5-xxl"
  # DreamZero-5B (variant B/C) understander: Wan2.2-TI2V-5B ships the 5B DiT
  # (in_dim=48) and the Wan2.2 VAE38 (z_dim=48). The text/image encoders for B
  # are still taken from the Wan2.1 bundle above (UMT5-xxl + ViT-H/14), so keep
  # both. Skip with SKIP="Wan2.2-TI2V-5B" if you only need the 14B variant.
  ["Wan2.2-TI2V-5B"]="Wan-AI/Wan2.2-TI2V-5B"
)
# Variant C (5B-small) additionally needs Wan-format umt5-large / ViT-L-14
# encoder weights, which are NOT published by Wan and must be converted from
# google/umt5-large + open_clip ViT-L-14 (or left random-initialised). They are
# intentionally not auto-downloaded here.

# 允许 SKIP="DreamZero-DROID Wan2.1-I2V-14B-480P" 跳过部分。
SKIP="${SKIP:-}"

for local_name in "${!REPOS[@]}"; do
  if [[ " ${SKIP} " == *" ${local_name} "* ]]; then
    echo "[skip] ${local_name}"
    continue
  fi
  remote="${REPOS[${local_name}]}"
  target="${MODELS_DIR}/${local_name}"
  if [[ -d "${target}" && -n "$(ls -A "${target}" 2>/dev/null)" && "${FORCE_REDOWNLOAD:-0}" != "1" ]]; then
    echo "[exists] ${target} (set FORCE_REDOWNLOAD=1 to overwrite)"
    continue
  fi
  echo "[download] ${remote} -> ${target}"
  "${HF_BIN}" download "${remote}" --local-dir "${target}"
done

echo "[done] Models in ${MODELS_DIR}:"
ls -1 "${MODELS_DIR}"
