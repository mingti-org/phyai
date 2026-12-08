#!/bin/bash
# 启动一次短训练（20步）并记录 data audit 日志，用于检查 DDP 多卡数据采样和图像有效性。
# 运行: cd <repo> && bash tools/debug/run_data_audit.sh
set -euo pipefail

cd "$(dirname "$0")/../.."

if [ -f ".venv/bin/activate" ]; then
  source .venv/bin/activate
fi

ACCELERATE_BIN=".venv/bin/accelerate"
if [ ! -x "$ACCELERATE_BIN" ]; then
  ACCELERATE_BIN="accelerate"
fi

PYTHON_BIN=".venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi

GPU_COUNT=0
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_COUNT=$(nvidia-smi -L | wc -l | tr -d ' ')
fi

if [ "$GPU_COUNT" -lt 2 ]; then
  echo "[ERROR] Need at least 2 GPUs for DDP data audit. Found: $GPU_COUNT"
  exit 1
fi

NUM_GPUS=${NUM_GPUS:-2}
if [ "$NUM_GPUS" -gt "$GPU_COUNT" ]; then
  NUM_GPUS=$GPU_COUNT
fi
if [ "$NUM_GPUS" -lt 2 ]; then
  echo "[ERROR] NUM_GPUS must be >=2 for cross-rank audit."
  exit 1
fi

GPU_IDS=$(seq -s, 0 $((NUM_GPUS - 1)))
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True,max_split_size_mb:128"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

MASTER_PORT=$(shuf -n 1 -i 20000-60000)

BATCH_SIZE=${BATCH_SIZE:-2}
GRADIENT_ACCUMULATION=${GRADIENT_ACCUMULATION:-1}
LEARNING_RATE=${LEARNING_RATE:-5e-6}
WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
WARMUP_STEPS=${WARMUP_STEPS:-10}
MAX_STEPS=${MAX_STEPS:-20}
ENABLE_GRADIENT_CHECKPOINTING=${ENABLE_GRADIENT_CHECKPOINTING:-False}

GC_FLAG=()
if [ "$ENABLE_GRADIENT_CHECKPOINTING" = "True" ]; then
  GC_FLAG=(--use_gradient_checkpointing)
fi

MODEL_PATH="./output/policy-init"
DATASET_CONFIG_FILE="./scripts/configs/data/gr00t__ce_r2r_rxr_scalevln__h32.yaml"
PROMPT_PATH="./scripts/configs/prompts/cot_4img.py"

MODEL_TYPE=conditioned
CONTEXT_MIX="cot_only=1.0"
INJECT_REL_POSE_GENERATOR=True

TUNE_BRIDGE=True
TUNE_DIT=True
TUNE_VLM=True
TUNE_UNDERSTANDER_LORA=False
LORA_R=128
LORA_ALPHA=256
LORA_DROPOUT=0.05
UNDERSTANDER_ACTION_GRAD_LAST_N_LAYERS=-1

ABS_LOSS_LOW_NOISE_ONLY=True
ABS_LOSS_T_MIN=0.6
ABS_LOSS_USE_TIMESTEP_REWEIGHT=True
ABS_LOSS_USE_CIRCULAR_YAW=True

LOGGING_STEPS=1
EVAL_STRATEGY=no
EVAL_STEPS=-1
SAVE_STEPS=10

OUTPUT_DIR="./outputs/debug/cotrain_zero2_20steps_audit_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTPUT_DIR"

AUDIT_DIR="$OUTPUT_DIR/data_audit"
mkdir -p "$AUDIT_DIR"
export ENACTIVE_DEBUG_DATA_AUDIT_DIR="$AUDIT_DIR"
export ENACTIVE_DEBUG_DATA_AUDIT_MAX_STEPS="$MAX_STEPS"

ACCELERATE_CONFIG="$OUTPUT_DIR/accelerate_ds_zero2_test.yaml"
TRAIN_BATCH_SIZE=$((BATCH_SIZE * NUM_GPUS * GRADIENT_ACCUMULATION))
cat > "$ACCELERATE_CONFIG" <<EOF
compute_environment: LOCAL_MACHINE
debug: false
distributed_type: DEEPSPEED
downcast_bf16: 'no'
machine_rank: 0
main_training_function: main
mixed_precision: bf16
num_machines: 1
num_processes: $NUM_GPUS
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
deepspeed_config:
  deepspeed_multinode_launcher: standard
  offload_optimizer_device: none
  offload_param_device: none
  zero3_init_flag: false
  zero_stage: 2
  gradient_accumulation_steps: $GRADIENT_ACCUMULATION
  gradient_clipping: 0.5
  train_batch_size: $TRAIN_BATCH_SIZE
  train_micro_batch_size_per_gpu: $BATCH_SIZE
EOF

RUN_LOG="$OUTPUT_DIR/train_stdout.log"

echo "========================================" | tee -a "$RUN_LOG"
echo "Running 20-step Zero2 data audit training" | tee -a "$RUN_LOG"
echo "NUM_GPUS=$NUM_GPUS, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" | tee -a "$RUN_LOG"
echo "OUTPUT_DIR=$OUTPUT_DIR" | tee -a "$RUN_LOG"
echo "AUDIT_DIR=$AUDIT_DIR" | tee -a "$RUN_LOG"
echo "========================================" | tee -a "$RUN_LOG"

$ACCELERATE_BIN launch \
  --config_file "$ACCELERATE_CONFIG" \
  --main_process_port "$MASTER_PORT" \
  scripts/entrypoints/train/train_enactive.py \
  --init "$MODEL_PATH" \
  --output_dir "$OUTPUT_DIR/model_output" \
  --vla_dataset_config_path "$DATASET_CONFIG_FILE" \
  --prompt_path "$PROMPT_PATH" \
  --per_device_train_batch_size "$BATCH_SIZE" \
  --gradient_accumulation_steps "$GRADIENT_ACCUMULATION" \
  --learning_rate "$LEARNING_RATE" \
  --weight_decay "$WEIGHT_DECAY" \
  --lr_scheduler_type cosine \
  --num_train_epochs 1 \
  --max_steps "$MAX_STEPS" \
  --warmup_steps "$WARMUP_STEPS" \
  --max_grad_norm 0.5 \
  --seed 42 \
  --dataloader_num_workers 4 \
  --dataloader_pin_memory False \
  --bf16 \
  ${GC_FLAG[@]} \
  --model_type "$MODEL_TYPE" \
  --context_mix "$CONTEXT_MIX" \
  --inject_rel_pose_generator "$INJECT_REL_POSE_GENERATOR" \
  --tune_bridge "$TUNE_BRIDGE" \
  --tune_dit "$TUNE_DIT" \
  --tune_vlm "$TUNE_VLM" \
  --tune_understander_lora "$TUNE_UNDERSTANDER_LORA" \
  --understander_action_grad_last_n_layers "$UNDERSTANDER_ACTION_GRAD_LAST_N_LAYERS" \
  --lora_r "$LORA_R" \
  --lora_alpha "$LORA_ALPHA" \
  --lora_dropout "$LORA_DROPOUT" \
  --objectives '{"action":10.0,"language":{"weight":1.0,"target":"language"}}' \
  --relative_aux_abs_loss_apply_above_t_min "$ABS_LOSS_LOW_NOISE_ONLY" \
  --relative_aux_abs_loss_t_min "$ABS_LOSS_T_MIN" \
  --relative_aux_abs_loss_use_timestep_reweight "$ABS_LOSS_USE_TIMESTEP_REWEIGHT" \
  --relative_aux_abs_loss_use_circular_yaw "$ABS_LOSS_USE_CIRCULAR_YAW" \
  --understander_memory_size 2 \
  --memory_size 8 \
  --memory_step 4 \
  --goal_step 60 \
  --logging_steps "$LOGGING_STEPS" \
  --eval_strategy "$EVAL_STRATEGY" \
  --eval_steps "$EVAL_STEPS" \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit 2 \
  --report_to none \
  2>&1 | tee -a "$RUN_LOG"

$PYTHON_BIN ./tools/training_eval_diagnostics/analyze_data_audit_logs.py --audit_dir "$AUDIT_DIR" | tee "$OUTPUT_DIR/audit_analysis.txt"

echo "Done. See: $OUTPUT_DIR"
