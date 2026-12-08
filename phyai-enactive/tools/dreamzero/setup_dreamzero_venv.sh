#!/usr/bin/env bash
# 创建 dreamzero 独立 venv（与 Enactive 主 uv env 完全隔离）。
# 这个 venv 由 DREAMZERO_VENV 指定路径（必传），Enactive uv env 不会 import groot.*。
#
# Python 3.11 来源优先级：
#   1) DREAMZERO_PYTHON 环境变量显式指定的 python
#   2) `uv python find 3.11` 找 uv 管理的 3.11（推荐，不依赖系统 PATH）
#   3) 系统 PATH 上的 python3.11
set -euo pipefail

DREAMZERO_REPO="${DREAMZERO_REPO:?需要环境变量 DREAMZERO_REPO 指向开源 dreamzero checkout}"
VENV_DIR="${DREAMZERO_VENV:?需要环境变量 DREAMZERO_VENV 指向目标 venv 路径}"

resolve_python() {
  if [[ -n "${DREAMZERO_PYTHON:-}" ]]; then
    echo "${DREAMZERO_PYTHON}"
    return 0
  fi
  if command -v uv >/dev/null 2>&1; then
    local uv_py
    if uv_py="$(uv python find 3.11 2>/dev/null)"; then
      echo "${uv_py}"
      return 0
    fi
    # uv 还没装 3.11，让它装一次再找。
    echo "[setup] No Python 3.11 found via uv; running 'uv python install 3.11' (one-off, ~5 min)" >&2
    if uv python install 3.11 >&2; then
      if uv_py="$(uv python find 3.11 2>/dev/null)"; then
        echo "${uv_py}"
        return 0
      fi
    fi
  fi
  if command -v python3.11 >/dev/null 2>&1; then
    command -v python3.11
    return 0
  fi
  return 1
}

PYTHON_BIN="$(resolve_python)" || {
  echo "Could not locate Python 3.11. Install via 'uv python install 3.11', or set DREAMZERO_PYTHON=/path/to/python3.11." >&2
  exit 1
}
echo "[setup] Using python: ${PYTHON_BIN}"
# 默认 cu128 跟 Enactive 主线对齐：Enactive .venv 已 torch==2.8.0+cu128，nvidia-cu12-* (cusolver
# 11.7.3.90 / cublas 12.8.4.1 等) 已在 uv cache 里命中，不再触发 pypi.nvidia.com。
INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
TORCH_VARIANT="${TORCH_VARIANT:-cu128}"
SKIP_FLASH_ATTN="${SKIP_FLASH_ATTN:-0}"

if [[ ! -d "${DREAMZERO_REPO}" ]]; then
  echo "DreamZero repo not found: ${DREAMZERO_REPO}" >&2
  exit 1
fi
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "python3.11 not found. dreamzero requires Python 3.11. Install it first or set DREAMZERO_PYTHON." >&2
  exit 1
fi

VENV_PARENT="$(dirname "${VENV_DIR}")"
mkdir -p "${VENV_PARENT}"

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "[setup] Creating venv at ${VENV_DIR}"
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

VENV_PY="${VENV_DIR}/bin/python"

if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] uv not found on PATH; install via 'curl -LsSf https://astral.sh/uv/install.sh | sh' first." >&2
  exit 1
fi

# 用 uv pip 装：uv 有 HTTP/2 + 重试 + 断点续传，对腾讯云镜像偶发 IncompleteRead 容错好。
# 通过 UV_HTTP_TIMEOUT 给大包（torch 2.8 cu129 ~3GB）足够长的超时，避免空连接被掐。
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-900}"

# 代理策略：HTTP_PROXY=http://127.0.0.1:7890 走 PyPI / HuggingFace；download.pytorch.org
# 直连最快（3s 测得通），所以加 NO_PROXY 把它排除。脚本调用方可以 unset HTTP_PROXY 完全
# 关代理。
if [[ -n "${HTTP_PROXY:-}${HTTPS_PROXY:-}" ]]; then
  no_proxy_default="download.pytorch.org,localhost,127.0.0.1"
  if [[ -z "${NO_PROXY:-}" ]]; then
    export NO_PROXY="${no_proxy_default}"
    export no_proxy="${no_proxy_default}"
    echo "[setup] auto NO_PROXY=${NO_PROXY} (PyTorch 索引保持直连)"
  fi
fi

# 强制使用 PyPI 官方索引而非系统全局 pip.conf 里的腾讯云 mirror（mirror 偶发 IncompleteRead
# 中途断流，无法恢复）。PyTorch wheel 走 --extra-index-url 直连。
export UV_INDEX_URL="${UV_INDEX_URL:-https://pypi.org/simple}"

UV_PIP=(uv pip install --python "${VENV_PY}" --index-strategy unsafe-best-match)

# 本地 wheel cache：跨 setup 重试时复用大包（torch 848M 等），避免 PyTorch CDN 中途 TLS 中断。
WHEEL_CACHE="${DREAMZERO_WHEEL_CACHE:-${XDG_CACHE_HOME:-${HOME}/.cache}/enactive/dreamzero-wheels}"
if [[ -d "${WHEEL_CACHE}" ]]; then
  echo "[setup] Using local wheel cache: ${WHEEL_CACHE}"
  UV_PIP+=(--find-links "${WHEEL_CACHE}")
fi

"${UV_PIP[@]}" --upgrade pip wheel setuptools

echo "[setup] Installing dreamzero core deps (skips GB200/NV-private packages)"
# dreamzero pyproject 钉了 tensorrt / nvidia-modelopt(-core) / gear / openpi-client==0.1.1 这 4 个：
# - tensorrt 在 PyPI 没 cu13 wheel，uv 走 sdist build 卡死 / 失败
# - nvidia-modelopt(-core) 是 NV 私有 index 才有
# - gear 不在公开 PyPI（NV 内部包）
# - openpi-client==0.1.1 已被 0.2+ 替代
# 这 4 个都是 GB200/TensorRT 推理或 NV 内部工具，H20 上 inference + enactive-native 复刻完全不需要。
# 因此分两步：先把 dreamzero 真正会 import 到的其余依赖一次性装好，再 --no-deps 装 dreamzero。
#
# 索引策略：
# - 主 index: PyTorch cu128（torch / nvidia-cu12-* 都从这里）
# - extra index: 清华 PyPI mirror（中小包国内速度快得多，避免 PyPI 直连掐断）
PYPI_MIRROR="${PYPI_MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
"${UV_PIP[@]}" \
  --index-url "${INDEX_URL}" \
  --extra-index-url "${PYPI_MIRROR}" \
  --extra-index-url "https://pypi.org/simple" \
  "torch==2.8.0+${TORCH_VARIANT}" "torchvision==0.23.0+${TORCH_VARIANT}" "torchaudio==2.8.0+${TORCH_VARIANT}" \
  "av==15.0.0" "scipy==1.15.3" "numpy==1.26.4" \
  "matplotlib" "hydra-core" "ray[default]==2.47.1" \
  "transformers==4.51.3" "diffusers==0.30.2" "peft==0.5.0" \
  "deepspeed" "accelerate" \
  "albumentations==1.4.18" "einops==0.8.1" "tyro" \
  "tianshou==0.5.1" "imageio==2.34.2" "imageio-ffmpeg" \
  "opencv-python==4.8.0.74" "datasets==3.6.0" "pandas" \
  "click" "gymnasium" "termcolor" "loguru" "lmdb" \
  "msgpack" "msgpack-numpy" "pyzmq" "timm" "redis" "lark" \
  "ftfy" "decord2" "tiktoken" "sentencepiece" "wandb" \
  "huggingface_hub" "dm_tree"

echo "[setup] Installing dreamzero (editable, --no-deps)"
"${UV_PIP[@]}" --no-deps -e "${DREAMZERO_REPO}"

if [[ "${SKIP_FLASH_ATTN}" != "1" ]]; then
  echo "[setup] Installing flash-attn (this can take ~10 min)"
  MAX_JOBS="${MAX_JOBS:-8}" "${UV_PIP[@]}" --no-build-isolation flash-attn || {
    echo "[warn] flash-attn install failed; demo can still run with attn fallback."
  }
fi

echo "[setup] HuggingFace CLI"
# 钉 0.x：transformers 4.51 要求 huggingface-hub>=0.30,<1.0；1.0 起 [cli] extra 也被移走。
"${UV_PIP[@]}" --upgrade "huggingface_hub<1.0"

echo "[setup] Verifying open-source dreamzero stack"
"${VENV_PY}" - <<'PY'
import torch, transformers, diffusers, peft
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available(), "ngpu:", torch.cuda.device_count())
print("transformers", transformers.__version__)
print("diffusers", diffusers.__version__)
print("peft", peft.__version__)
import groot.vla.model.n1_5.sim_policy as _sim_policy
print("groot reference sim_policy:", _sim_policy.__file__)
PY

echo "[setup] Done. Venv: ${VENV_DIR}"
echo "[setup] Activate via: source ${VENV_DIR}/bin/activate"
