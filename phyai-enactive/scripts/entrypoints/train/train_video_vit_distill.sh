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
source "${SCRIPT_DIR}/train_enactive.sh"

TRAIN_SCRIPT="${TRAIN_SCRIPT:-${PROJECT_ROOT}/scripts/entrypoints/train/train_video_vit_distill.py}"
TEACHER_MODEL_CONFIG_FILE="${TEACHER_MODEL_CONFIG_FILE:-${PROJECT_ROOT}/scripts/configs/models/enactive_layerwise__qwen3_vl_action_native_gen_state.yaml}"
STUDENT_MODEL_CONFIG_FILE="${STUDENT_MODEL_CONFIG_FILE:-${PROJECT_ROOT}/scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state_fused_per_layer_adarms.yaml}"
TRAIN_RUNTIME_CONFIG_FILE="${TRAIN_RUNTIME_CONFIG_FILE:-${PROJECT_ROOT}/scripts/configs/runtime/vla__video_vit10_gen_distill_nosummary.yaml}"
DATASET_CONFIG_FILE="${DATASET_CONFIG_FILE:-${PROJECT_ROOT}/scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml}"

read -r RUNTIME_BATCH_SIZE RUNTIME_GRAD_ACCUMULATION <<EOF
$("$PYTHON_BIN" - "$TRAIN_RUNTIME_CONFIG_FILE" <<'PY'
import sys
import yaml
from pathlib import Path
data = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}
training = data.get("training", {}) or {}
print(training.get("per_device_train_batch_size", 1), training.get("gradient_accumulation_steps", 1))
PY
)
EOF

BATCH_SIZE="${BATCH_SIZE:-$RUNTIME_BATCH_SIZE}"
GRADIENT_ACCUMULATION="${GRADIENT_ACCUMULATION:-$RUNTIME_GRAD_ACCUMULATION}"
if [ "$NUM_NODES" -gt 1 ]; then
    DEFAULT_ACCELERATE_CONFIG="${PROJECT_ROOT}/scripts/configs/runtime/accelerate/ds_zero2_g${TOTAL_GPUS}_multinode.yaml"
else
    DEFAULT_ACCELERATE_CONFIG="${PROJECT_ROOT}/scripts/configs/runtime/accelerate/ds_zero2_g${TOTAL_GPUS}.yaml"
fi
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-$DEFAULT_ACCELERATE_CONFIG}"

OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/output/policy_pi_video_vit10_gen_distill_nosummary_h16_$(date +%Y%m%d_%H%M%S)}"
KL_WEIGHT="${KL_WEIGHT:-1.0}"
CE_WEIGHT="${CE_WEIGHT:-1.0}"
TEMPERATURE="${TEMPERATURE:-1.0}"

if [ ! -f "$ACCELERATE_CONFIG" ]; then
    echo "Missing accelerate config: $ACCELERATE_CONFIG" >&2
    exit 1
fi

ACCELERATE_CONFIG="$(prepare_accelerate_config \
    "$STUDENT_MODEL_CONFIG_FILE" "$ACCELERATE_CONFIG" "${OUTPUT_DIR}/resolved_configs/accelerate.yaml")"

mkdir -p "$OUTPUT_DIR"
export WANDB_NAME="${WANDB_NAME:-$(basename "$OUTPUT_DIR")}"

echo "========================================"
echo "Starting video_vit distillation"
echo "========================================"
echo "Teacher config:        $TEACHER_MODEL_CONFIG_FILE"
echo "Student config:        $STUDENT_MODEL_CONFIG_FILE"
echo "Runtime config:        $TRAIN_RUNTIME_CONFIG_FILE"
echo "Data config:           $DATASET_CONFIG_FILE"
echo "Accelerate config:     $ACCELERATE_CONFIG"
echo "Output dir:            $OUTPUT_DIR"
echo "KL / CE / Temp:        $KL_WEIGHT / $CE_WEIGHT / $TEMPERATURE"
echo "========================================"

ACCELERATE_ARGS=(
    launch
    --config_file "$ACCELERATE_CONFIG"
    --main_process_port "$MASTER_PORT"
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION"
)
if [ "$NUM_NODES" -gt 1 ]; then
    ACCELERATE_ARGS+=(--machine_rank "$NODE_RANK")
    ACCELERATE_ARGS+=(--main_process_ip "$MAIN_NODE_IP")
fi

"$ACCELERATE_BIN" "${ACCELERATE_ARGS[@]}" \
    "$TRAIN_SCRIPT" \
    --accelerate_config_path "$ACCELERATE_CONFIG" \
    --teacher_model_config_path "$TEACHER_MODEL_CONFIG_FILE" \
    --student_model_config_path "$STUDENT_MODEL_CONFIG_FILE" \
    --train_runtime_config_path "$TRAIN_RUNTIME_CONFIG_FILE" \
    --vla_dataset_config_path "$DATASET_CONFIG_FILE" \
    --output_dir "$OUTPUT_DIR" \
    --kl_weight "$KL_WEIGHT" \
    --ce_weight "$CE_WEIGHT" \
    --temperature "$TEMPERATURE"
