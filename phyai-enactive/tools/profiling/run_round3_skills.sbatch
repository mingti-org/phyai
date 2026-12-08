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
#SBATCH --job-name=round3-skills
#SBATCH --output=outputs/training_analysis/pi05_manufacet_20261126/optimization/round3_skills/slurm-%j.log
set -euo pipefail
cd /workspace/yrj/Enactive
OUT_DIR="$PWD/outputs/training_analysis/pi05_manufacet_20261126/optimization/round3_skills/job-$SLURM_JOB_ID"
mkdir -p "$OUT_DIR" /scratch/yrj
TMP_CACHE=$(mktemp -d /scratch/yrj/round3-skills-"$SLURM_JOB_ID"-XXXXXXXX)
trap 'rm -rf -- "$TMP_CACHE"' EXIT
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export USE_TF=0 HF_HUB_OFFLINE=1 WANDB_MODE=disabled NO_ALBUMENTATIONS_UPDATE=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XDG_CACHE_HOME="$TMP_CACHE/xdg" CUDA_CACHE_PATH="$TMP_CACHE/cuda" TRITON_CACHE_DIR="$TMP_CACHE/triton" TMPDIR="$TMP_CACHE/tmp"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR"

.venv/bin/torchrun --standalone --nproc-per-node=8 tools/profiling/bench_round3_skills.py "$OUT_DIR/results.json"
