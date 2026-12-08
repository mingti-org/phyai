#!/bin/bash

set -euo pipefail

SCRIPT_PATH="${BASH_SOURCE[0]}"
while [ -L "$SCRIPT_PATH" ]; do
    SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
    SCRIPT_PATH="$(readlink "$SCRIPT_PATH")"
    [[ "$SCRIPT_PATH" != /* ]] && SCRIPT_PATH="$SCRIPT_DIR/$SCRIPT_PATH"
done
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

# Reuse the policy launcher's environment, topology validation and NCCL setup.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:128}"
source "${SCRIPT_DIR}/train_enactive.sh"

TRAIN_SCRIPT="${TRAIN_SCRIPT:-${PROJECT_ROOT}/scripts/entrypoints/train/train_conditioned_generator.py}"
MODEL_CONFIG_FILE="${MODEL_CONFIG_FILE:-}"
MODEL_ARGS=()
if [ -n "$MODEL_CONFIG_FILE" ]; then
    MODEL_ARGS+=(--model-config-path "$MODEL_CONFIG_FILE")
fi
if [ -n "${INIT_CHECKPOINT:-}" ]; then
    MODEL_ARGS+=(--init "$INIT_CHECKPOINT")
fi
if [ -n "${RESUME_CHECKPOINT:-}" ]; then
    MODEL_ARGS+=(--resume-from-checkpoint "$RESUME_CHECKPOINT")
fi
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/output/flow_generator_$(date +%Y%m%d_%H%M%S)}"

DATASET_PATHS="${DATASET_PATHS:-}"
if [ -z "$DATASET_PATHS" ]; then
    echo "DATASET_PATHS is required for conditioned generator component training." >&2
    exit 2
fi
read -r -a DATASET_PATH_ARRAY <<< "$DATASET_PATHS"

DATA_CONFIG_NAME="${DATA_CONFIG_NAME:-enactive_dit_n1}"
PER_DEVICE_BATCH_SIZE="${PER_DEVICE_BATCH_SIZE:-64}"
GRADIENT_ACCUMULATION="${GRADIENT_ACCUMULATION:-1}"
MAX_STEPS="${MAX_STEPS:-50000}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
WARMUP_STEPS="${WARMUP_STEPS:-1000}"
SAVE_STEPS="${SAVE_STEPS:-1000}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
REPORT_TO="${REPORT_TO:-wandb}"
COMPUTE_PRECISION="${COMPUTE_PRECISION:-bf16}"
PARAMETER_PRECISION="${PARAMETER_PRECISION:-fp32}"
OPTIMIZER_PRECISION="${OPTIMIZER_PRECISION:-fp32}"
WANDB_PROJECT="${WANDB_PROJECT:-conditioned_generator}"
export WANDB_PROJECT
export WANDB_NAME="${WANDB_NAME:-$(basename "$OUTPUT_DIR")}"

mkdir -p "$OUTPUT_DIR"

echo "========================================"
echo "Starting conditioned generator training"
echo "========================================"
echo "Train script:        $TRAIN_SCRIPT"
echo "Model arguments:     ${MODEL_ARGS[*]}"
echo "Datasets:            ${DATASET_PATH_ARRAY[*]}"
echo "Data config name:    $DATA_CONFIG_NAME"
echo "Nodes:               $NUM_NODES (rank=$NODE_RANK)"
echo "GPUs per node:       $NUM_GPUS_PER_NODE"
echo "Total GPU processes: $TOTAL_GPUS"
echo "Batch per GPU:       $PER_DEVICE_BATCH_SIZE"
echo "Grad accumulation:   $GRADIENT_ACCUMULATION"
echo "Effective batch:     $((PER_DEVICE_BATCH_SIZE * TOTAL_GPUS * GRADIENT_ACCUMULATION))"
echo "Max steps:           $MAX_STEPS"
echo "Compute precision:   $COMPUTE_PRECISION"
echo "Parameter precision: $PARAMETER_PRECISION"
echo "Optimizer precision:  $OPTIMIZER_PRECISION"
echo "Output dir:          $OUTPUT_DIR"
echo "========================================"

ACCELERATE_ARGS=(
    launch
    --num_processes "$TOTAL_GPUS"
    --num_machines "$NUM_NODES"
    --mixed_precision no
    --main_process_port "$MASTER_PORT"
)

if [ "$NUM_NODES" -gt 1 ]; then
    ACCELERATE_ARGS+=(--machine_rank "$NODE_RANK")
    ACCELERATE_ARGS+=(--main_process_ip "$MAIN_NODE_IP")
fi

"$ACCELERATE_BIN" "${ACCELERATE_ARGS[@]}" \
    "$TRAIN_SCRIPT" \
    "${MODEL_ARGS[@]}" \
    --dataset-path "${DATASET_PATH_ARRAY[@]}" \
    --data-config-name "$DATA_CONFIG_NAME" \
    --output-dir "$OUTPUT_DIR" \
    --max-steps "$MAX_STEPS" \
    --per-device-train-batch-size "$PER_DEVICE_BATCH_SIZE" \
    --gradient-accumulation-steps "$GRADIENT_ACCUMULATION" \
    --learning-rate "$LEARNING_RATE" \
    --weight-decay "$WEIGHT_DECAY" \
    --warmup-steps "$WARMUP_STEPS" \
    --save-steps "$SAVE_STEPS" \
    --logging-steps "$LOGGING_STEPS" \
    --compute-precision "$COMPUTE_PRECISION" \
    --parameter-precision "$PARAMETER_PRECISION" \
    --optimizer-precision "$OPTIMIZER_PRECISION" \
    --dataloader-num-workers "$DATALOADER_NUM_WORKERS" \
    --report-to "$REPORT_TO" \
    "$@"

echo "========================================"
echo "Conditioned generator training completed."
echo "Checkpoints saved to: $OUTPUT_DIR"
echo "========================================"
