#!/bin/bash
# Sanitized example Slurm job template for running SpaceMind missions with an SGLang server.
# Provide cluster-specific paths, accounts, and credentials via external environment variables.
#
# Example:
#   SPACEMIND_ROOT=/path/to/SpaceMind \
#   SPACEMIND_MODEL_PATH=/path/to/model \
#   RUN_DIR=/path/to/output \
#   sbatch scripts/slurm/run_mission.example.slurm --env spacesim_dual_floating --spacesim-episode <EP_ID>
#SBATCH --job-name=spacemind-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00

set -euo pipefail

SPACEMIND_ROOT=${SPACEMIND_ROOT:?Set SPACEMIND_ROOT}
RUN_DIR=${RUN_DIR:?Set RUN_DIR}
PYTHON=${PYTHON:-python}

cd "$SPACEMIND_ROOT"
mkdir -p "$RUN_DIR"

exec "$PYTHON" evals/run_mission.py \
    --record-dir "$RUN_DIR/recording-${SLURM_JOB_ID:-local}" \
    --out "$RUN_DIR/mission-${SLURM_JOB_ID:-local}.json" \
    --continuous-video \
    "$@"
