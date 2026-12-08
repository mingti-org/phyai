#!/bin/bash
#SBATCH -A halo
#SBATCH -p train
#SBATCH --reservation=yrj-node14-1204
#SBATCH -w H800-node14
#SBATCH -N 1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=640G
#SBATCH --time=00:30:00
#SBATCH --job-name=fused-non-gelu
#SBATCH --output=outputs/training_analysis/pi05_manufacet_20261126/optimization/fused_non_gelu/slurm-%j.log
set -euo pipefail
cd /workspace/yrj/Enactive
OUT_DIR="$PWD/outputs/training_analysis/pi05_manufacet_20261126/optimization/fused_non_gelu/job-$SLURM_JOB_ID"
mkdir -p "$OUT_DIR" /scratch/yrj
TMP_CACHE=$(mktemp -d /scratch/yrj/fused-non-gelu-"$SLURM_JOB_ID"-XXXXXXXX)
trap 'rm -rf -- "$TMP_CACHE"' EXIT
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export USE_TF=0 HF_HUB_OFFLINE=1 WANDB_MODE=disabled NO_ALBUMENTATIONS_UPDATE=1 TORCHINDUCTOR_COMPILE_THREADS=1
export XDG_CACHE_HOME="$TMP_CACHE/xdg" CUDA_CACHE_PATH="$TMP_CACHE/cuda" TRITON_CACHE_DIR="$TMP_CACHE/triton" TMPDIR="$TMP_CACHE/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR"

echo "=== 1. Single-GPU microbenchmark & numerical verification ==="
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u tools/profiling/bench_fused_arithmetic_ops.py | tee "$OUT_DIR/microbench.json"

echo "=== 2. 8xH800 end-to-end training benchmark ==="
.venv/bin/torchrun --standalone --nproc-per-node=8 tools/profiling/bench_fused_non_gelu_e2e.py "$OUT_DIR/e2e_results.json"
