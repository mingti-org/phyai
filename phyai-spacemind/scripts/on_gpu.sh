#!/bin/bash
# Run a command with MuJoCo rendering on CUDA GPU N: sets MUJOCO_GL, the EGL device the driver
# reports for that GPU, and CUDA_VISIBLE_DEVICES (src/gpu_probe.render_env).
#   usage: scripts/on_gpu.sh N COMMAND...   e.g. scripts/on_gpu.sh 1 python evals/run_mission.py --task 0
N=${1:?GPU}; shift; ROOT=$(cd "$(dirname "$0")/.." && pwd)
eval "$(cd "$ROOT" && ${PYTHON:-python} -c "
from src.gpu_probe import render_env
print(' '.join('export {}={}'.format(k, v) for k, v in render_env($N).items()))")" || exit 1
exec "$@"
