#!/bin/bash

set -euo pipefail

ulimit -n "${ULIMIT_NOFILE:-65536}" || true

SCRIPT_PATH="${BASH_SOURCE[0]}"
while [ -L "$SCRIPT_PATH" ]; do
    SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
    SCRIPT_PATH="$(readlink "$SCRIPT_PATH")"
    [[ "$SCRIPT_PATH" != /* ]] && SCRIPT_PATH="$SCRIPT_DIR/$SCRIPT_PATH"
done
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

if [ -f "${PROJECT_ROOT}/.venv/bin/activate" ]; then
    echo "Activating virtual environment from ${PROJECT_ROOT}/.venv"
    source "${PROJECT_ROOT}/.venv/bin/activate"
fi

ACCELERATE_BIN="${ACCELERATE_BIN:-${PROJECT_ROOT}/.venv/bin/accelerate}"
if [ "$ACCELERATE_BIN" = "${PROJECT_ROOT}/.venv/bin/accelerate" ] && [ ! -x "$ACCELERATE_BIN" ]; then
    ACCELERATE_BIN="accelerate"
fi

PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

if [ -n "${CUDA_HOME:-}" ] && [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
    echo "CUDA_HOME=${CUDA_HOME} has no nvcc; falling back to /usr/local/cuda" >&2
    unset CUDA_HOME
fi
if [ -z "${CUDA_HOME:-}" ] && [ -x /usr/local/cuda/bin/nvcc ]; then
    export CUDA_HOME="/usr/local/cuda"
fi
if [ -n "${CUDA_HOME:-}" ]; then
    export PATH="${CUDA_HOME}/bin:${PATH}"
    export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC="${TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC:-7200}"
export TORCH_FR_BUFFER_SIZE="${TORCH_FR_BUFFER_SIZE:-2000}"
export DEEPSPEED_TIMEOUT="${DEEPSPEED_TIMEOUT:-120}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${PROJECT_ROOT}/.triton_cache}"

NODE_RANK_EXPLICIT="${NODE_RANK+x}"
OUTPUT_DIR_EXPLICIT="${OUTPUT_DIR+x}"
NUM_NODES="${NUM_NODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-${NUM_GPUS:-8}}"
if ! [[ "$NUM_NODES" =~ ^[0-9]+$ ]] || [ "$NUM_NODES" -lt 1 ]; then
    echo "NUM_NODES must be a positive integer; got ${NUM_NODES}." >&2
    exit 1
fi
if ! [[ "$NUM_GPUS_PER_NODE" =~ ^[0-9]+$ ]] || [ "$NUM_GPUS_PER_NODE" -lt 1 ]; then
    echo "NUM_GPUS_PER_NODE must be a positive integer; got ${NUM_GPUS_PER_NODE}." >&2
    exit 1
fi
IFS=',' read -r -a visible_cuda_devices <<<"$CUDA_VISIBLE_DEVICES"
VISIBLE_CUDA_COUNT=0
for cuda_device in "${visible_cuda_devices[@]}"; do
    [ -n "${cuda_device//[[:space:]]/}" ] && VISIBLE_CUDA_COUNT=$((VISIBLE_CUDA_COUNT + 1))
done
if [ "$VISIBLE_CUDA_COUNT" -lt "$NUM_GPUS_PER_NODE" ]; then
    echo "CUDA_VISIBLE_DEVICES exposes ${VISIBLE_CUDA_COUNT} devices, fewer than NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE}." >&2
    exit 1
fi
TOTAL_GPUS=$((NUM_NODES * NUM_GPUS_PER_NODE))
MAIN_NODE_IP="${MAIN_NODE_IP:-}"
MASTER_PORT="${MASTER_PORT:-${MAIN_NODE_PORT:-}}"
ENACTIVE_NCCL_TRANSPORT="${ENACTIVE_NCCL_TRANSPORT:-auto}"
if [ "$ENACTIVE_NCCL_TRANSPORT" != "auto" ] && [ "$ENACTIVE_NCCL_TRANSPORT" != "tcp" ]; then
    echo "ENACTIVE_NCCL_TRANSPORT must be auto or tcp; got ${ENACTIVE_NCCL_TRANSPORT}." >&2
    exit 1
fi
export ENACTIVE_NCCL_TRANSPORT

if [ "$NUM_NODES" -gt 1 ]; then
    if [ -z "$NODE_RANK_EXPLICIT" ]; then
        echo "Multi-node training requires an explicit NODE_RANK on every node." >&2
        exit 1
    fi
    main_node_endpoint_lower="${MAIN_NODE_IP,,}"
    if [ -z "$MAIN_NODE_IP" ] || [[ "$MAIN_NODE_IP" =~ [[:space:]/] ]] \
        || [[ "$main_node_endpoint_lower" == localhost* ]] \
        || [[ "$main_node_endpoint_lower" == 127.* ]] \
        || [ "$main_node_endpoint_lower" = "0.0.0.0" ] \
        || [ "$main_node_endpoint_lower" = "::" ] \
        || [ "$main_node_endpoint_lower" = "::1" ]; then
        echo "Multi-node training requires MAIN_NODE_IP to be a reachable hostname, IPv4 address, or IPv6 address for node rank 0." >&2
        exit 1
    fi
    if [ -z "$MASTER_PORT" ]; then
        echo "Multi-node training requires the same explicit MASTER_PORT on every node." >&2
        exit 1
    fi
    if ! [[ "$NODE_RANK" =~ ^[0-9]+$ ]] || [ "$NODE_RANK" -ge "$NUM_NODES" ]; then
        echo "NODE_RANK must be an integer in [0, NUM_NODES); got ${NODE_RANK}." >&2
        exit 1
    fi
    if ! [[ "$MASTER_PORT" =~ ^[0-9]+$ ]] || [ "$MASTER_PORT" -lt 1 ] || [ "$MASTER_PORT" -gt 65535 ]; then
        echo "MASTER_PORT must be an integer in [1, 65535]; got ${MASTER_PORT}." >&2
        exit 1
    fi
else
    MAIN_NODE_IP="${MAIN_NODE_IP:-127.0.0.1}"
    MASTER_PORT="${MASTER_PORT:-$(shuf -n 1 -i 20000-60000)}"
fi
if [ "$MASTER_PORT" -eq 65535 ]; then
    DEFAULT_PREFLIGHT_PORT=65534
else
    DEFAULT_PREFLIGHT_PORT=$((MASTER_PORT + 1))
fi
ENACTIVE_PREFLIGHT_PORT="${ENACTIVE_PREFLIGHT_PORT:-$DEFAULT_PREFLIGHT_PORT}"
if ! [[ "$ENACTIVE_PREFLIGHT_PORT" =~ ^[0-9]+$ ]] \
    || [ "$ENACTIVE_PREFLIGHT_PORT" -lt 1 ] \
    || [ "$ENACTIVE_PREFLIGHT_PORT" -gt 65535 ] \
    || [ "$ENACTIVE_PREFLIGHT_PORT" -eq "$MASTER_PORT" ]; then
    echo "ENACTIVE_PREFLIGHT_PORT must be an integer in [1, 65535] distinct from MASTER_PORT; got ${ENACTIVE_PREFLIGHT_PORT}." >&2
    exit 1
fi
export ENACTIVE_PREFLIGHT_PORT

if [ "$NUM_NODES" -gt 1 ]; then
    bootstrap_if=""
    if command -v ip >/dev/null 2>&1; then
        resolved_main_endpoint="$MAIN_NODE_IP"
        if command -v getent >/dev/null 2>&1; then
            resolved_main_endpoint="$(
                getent ahosts "$MAIN_NODE_IP" 2>/dev/null \
                    | awk '$2 == "STREAM" {print $1; exit}' || true
            )"
            resolved_main_endpoint="${resolved_main_endpoint:-$MAIN_NODE_IP}"
        fi

        owner_if="$(
            ip -o addr show scope global 2>/dev/null \
                | awk -v target="$resolved_main_endpoint" \
                    '{split($4, addr, "/"); if (addr[1] == target) {print $2; exit}}' \
                || true
        )"
        route_if="$(
            ip -o route get "$resolved_main_endpoint" 2>/dev/null \
                | awk '{for (i=1; i<=NF; i++) if ($i == "dev") {print $(i+1); exit}}' \
                || true
        )"
        if [ "$NODE_RANK" -eq 0 ] && [ -n "$owner_if" ] && [ "$owner_if" != "lo" ]; then
            bootstrap_if="$owner_if"
        elif [ -n "$route_if" ] && [ "$route_if" != "lo" ]; then
            bootstrap_if="$route_if"
        elif [ -n "$owner_if" ] && [ "$owner_if" != "lo" ]; then
            bootstrap_if="$owner_if"
        fi

        if [ -z "$bootstrap_if" ]; then
            for candidate in bond0.45 bond0; do
                if ip link show "$candidate" >/dev/null 2>&1 \
                    && ip -o addr show dev "$candidate" scope global | grep -q .; then
                    bootstrap_if="$candidate"
                    break
                fi
            done
        fi
        if [ -z "$bootstrap_if" ]; then
            bootstrap_if="$(
                ip -o route show default 2>/dev/null \
                    | awk '{for (i=1; i<=NF; i++) if ($i == "dev") {print $(i+1); exit}}' \
                    || true
            )"
        fi
    fi
    if [ -z "${NCCL_SOCKET_IFNAME:-}" ] && [ -n "$bootstrap_if" ]; then
        export NCCL_SOCKET_IFNAME="=${bootstrap_if}"
    fi
    if [ -z "${GLOO_SOCKET_IFNAME:-}" ] && [ -n "$bootstrap_if" ]; then
        export GLOO_SOCKET_IFNAME="$bootstrap_if"
    fi

    if [ "$ENACTIVE_NCCL_TRANSPORT" != "tcp" ]; then
        unset NCCL_IB_DISABLE
        if [ -z "${NCCL_IB_HCA:-}" ] && command -v ibstat >/dev/null 2>&1; then
            active_rdma_ports=""
            while IFS= read -r hca; do
                [ -n "$hca" ] || continue
                hca_ports="$(
                    ibstat "$hca" 2>/dev/null | awk -v hca="$hca" '
                        function emit() {
                            if (port != "" && active && rate > 0 &&
                                (layer == "InfiniBand" || layer == "Ethernet")) {
                                print hca ":" port "|" rate "|" layer
                            }
                        }
                        $1 == "Port" && $2 ~ /^[0-9]+:$/ {
                            emit()
                            port = $2
                            sub(":", "", port)
                            active = 0
                            rate = 0
                            layer = ""
                            next
                        }
                        $1 == "State:" {active = ($2 == "Active"); next}
                        $1 == "Rate:" {rate = $2 + 0; next}
                        $1 == "Link" && $2 == "layer:" {layer = $3; next}
                        END {emit()}
                    ' || true
                )"
                if [ -n "$hca_ports" ]; then
                    active_rdma_ports="${active_rdma_ports}${active_rdma_ports:+$'\n'}${hca_ports}"
                fi
            done < <(ibstat -l 2>/dev/null)
            if [ -n "$active_rdma_ports" ]; then
                max_rdma_rate="$(awk -F'|' 'BEGIN {max=0} $2+0 > max {max=$2+0} END {print max}' <<<"$active_rdma_ports")"
                if awk -F'|' -v rate="$max_rdma_rate" '$2+0 == rate && $3 == "InfiniBand" {found=1} END {exit !found}' <<<"$active_rdma_ports"; then
                    selected_rdma_layer="InfiniBand"
                else
                    selected_rdma_layer="Ethernet"
                fi
                auto_hcas="$(
                    awk -F'|' -v rate="$max_rdma_rate" -v layer="$selected_rdma_layer" '
                        $2+0 == rate && $3 == layer {
                            selected = selected separator $1
                            separator = ","
                        }
                        END {print selected}
                    ' <<<"$active_rdma_ports"
                )"
                rdma_port_count="$(awk -F'|' -v rate="$max_rdma_rate" -v layer="$selected_rdma_layer" '$2+0 == rate && $3 == layer {count++} END {print count+0}' <<<"$active_rdma_ports")"
                export NCCL_IB_HCA="=${auto_hcas}"
                export ENACTIVE_NCCL_RDMA_SUMMARY="auto:${max_rdma_rate}Gb/s:${selected_rdma_layer}:${rdma_port_count}-port"
            else
                export ENACTIVE_NCCL_RDMA_SUMMARY="auto:no-active-rdma"
            fi
        fi

        if [[ "${NCCL_IB_HCA:-}" == =* ]] && command -v ibstat >/dev/null 2>&1; then
            IFS=',' read -r -a selected_hcas <<<"${NCCL_IB_HCA#=}"
            for selector in "${selected_hcas[@]}"; do
                hca="${selector%%:*}"
                port="${selector#*:}"
                if [ "$port" = "$selector" ]; then
                    port=1
                fi
                if ! [[ "$hca" =~ ^[A-Za-z0-9_.-]+$ && "$port" =~ ^[0-9]+$ ]] \
                    || ! ibstat "$hca" "$port" 2>/dev/null | grep -q "State: Active"; then
                    echo "NCCL_IB_HCA selects an unavailable port on $(hostname): ${selector}" >&2
                    exit 1
                fi
            done
        fi
        if [ -n "${NCCL_IB_HCA:-}" ] && [ -z "${ENACTIVE_NCCL_RDMA_SUMMARY:-}" ]; then
            export ENACTIVE_NCCL_RDMA_SUMMARY="explicit:${NCCL_IB_HCA}"
        fi
    fi

    if [ "$ENACTIVE_NCCL_TRANSPORT" = "tcp" ]; then
        export NCCL_IB_DISABLE=1
        export ENACTIVE_NCCL_RDMA_SUMMARY="tcp"
        unset NCCL_IB_HCA
        unset NCCL_NET_GDR_LEVEL
        unset NCCL_NET_GDR_READ
        unset NCCL_PXN_DISABLE
        unset NCCL_DMABUF_ENABLE
        unset NCCL_IB_PCI_RELAXED_ORDERING
        unset NCCL_IB_QPS_PER_CONNECTION
        unset NCCL_IB_SPLIT_DATA_ON_QPS
        unset NCCL_ALGO
        echo "============================================================" >&2
        echo "WARNING: ENACTIVE_NCCL_TRANSPORT=tcp is set." >&2
        echo "WARNING: NCCL InfiniBand/GDR has been disabled for this run." >&2
        echo "WARNING: Cross-node training may be much slower than IB native." >&2
        echo "WARNING: TCP interface: ${NCCL_SOCKET_IFNAME:-default interface}" >&2
        echo "============================================================" >&2
    fi
fi

if [ "$NUM_NODES" -gt 1 ] && [ -z "$OUTPUT_DIR_EXPLICIT" ]; then
    echo "Multi-node training requires an explicit local OUTPUT_DIR on every node." >&2
    exit 1
fi

prepare_accelerate_config() {
    PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" "$PYTHON_BIN" - "$1" "$2" "$3" "$NUM_NODES" "$TOTAL_GPUS" <<'PY'
import sys
from pathlib import Path

import yaml

from enactive.core.config.accelerate_materialization import (
    materialize_accelerate_config_for_model,
    resolve_accelerate_launch_world_size,
    resolved_accelerate_configs_match,
)
from enactive.core.config.yaml_io import read_yaml_mapping

model_path, accelerate_path, output_path = map(Path, sys.argv[1:4])
machines, processes = map(int, sys.argv[4:])
accelerate = read_yaml_mapping(accelerate_path)
try:
    resolve_accelerate_launch_world_size(accelerate, num_machines=machines, num_processes=processes)
except ValueError as exc:
    raise SystemExit(f"{accelerate_path}:\n{exc}") from exc
resolved = materialize_accelerate_config_for_model(accelerate, read_yaml_mapping(model_path))

output_path.parent.mkdir(parents=True, exist_ok=True)
if output_path.exists():
    if not resolved_accelerate_configs_match(read_yaml_mapping(output_path), resolved):
        raise SystemExit(f"resolved accelerate config differs from the existing run contract: {output_path}")
else:
    output_path.write_text(
        yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
print(output_path)
PY
}

# Component launchers source the same environment/topology setup, then supply
# their own training arguments. Direct execution continues with policy training.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    return 0
fi

TRAIN_SCRIPT="${TRAIN_SCRIPT:-${PROJECT_ROOT}/scripts/entrypoints/train/train_enactive.py}"
MODEL_CONFIG_FILE="${MODEL_CONFIG_FILE:-${PROJECT_ROOT}/scripts/configs/models/enactive_layerwise__qwen3_vl_action_video_vit_gen_state.yaml}"
TRAIN_RUNTIME_CONFIG_FILE="${TRAIN_RUNTIME_CONFIG_FILE:-${PROJECT_ROOT}/scripts/configs/runtime/vla__video_vit10_gen_mix_vlnbpe_nosummary.yaml}"
DATASET_CONFIG_FILE="${DATASET_CONFIG_FILE:-${PROJECT_ROOT}/scripts/configs/data/gr00t__seg_ce_r2r_rxr__h16.yaml}"

runtime_summary="$(PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" "$PYTHON_BIN" - "$TRAIN_RUNTIME_CONFIG_FILE" <<'PY'
import sys

from enactive.core.config.accelerate_materialization import preferred_accelerate_backend_for_training
from enactive.core.config.yaml_io import read_yaml_mapping

data = read_yaml_mapping(sys.argv[1])
training = data.get("training", {}) or {}
batch = training.get("per_device_train_batch_size", 1)
grad_acc = training.get("gradient_accumulation_steps", 1)
preferred = preferred_accelerate_backend_for_training(data)
print(batch, grad_acc, preferred)
PY
)"
read -r RUNTIME_BATCH_SIZE RUNTIME_GRAD_ACCUMULATION PREFERRED_ACCELERATE_BACKEND <<<"$runtime_summary"

BATCH_SIZE="${BATCH_SIZE:-$RUNTIME_BATCH_SIZE}"
GRADIENT_ACCUMULATION="${GRADIENT_ACCUMULATION:-$RUNTIME_GRAD_ACCUMULATION}"

if [ "$PREFERRED_ACCELERATE_BACKEND" = "fsdp-limit-all-gathers" ]; then
    if [ "$NUM_NODES" -gt 1 ]; then
        DEFAULT_ACCELERATE_CONFIG="${PROJECT_ROOT}/scripts/configs/runtime/accelerate/fsdp_hsdp_g${TOTAL_GPUS}_limit_all_gathers_multinode.yaml"
    else
        DEFAULT_ACCELERATE_CONFIG="${PROJECT_ROOT}/scripts/configs/runtime/accelerate/fsdp_full_shard_g${TOTAL_GPUS}_limit_all_gathers.yaml"
    fi
elif [ "$NUM_NODES" -gt 1 ]; then
    DEFAULT_ACCELERATE_CONFIG="${PROJECT_ROOT}/scripts/configs/runtime/accelerate/ds_zero2_g${TOTAL_GPUS}_multinode.yaml"
else
    DEFAULT_ACCELERATE_CONFIG="${PROJECT_ROOT}/scripts/configs/runtime/accelerate/ds_zero2_g${TOTAL_GPUS}.yaml"
fi
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-$DEFAULT_ACCELERATE_CONFIG}"

MODEL_STEM="$(basename "$MODEL_CONFIG_FILE" .yaml)"
RUNTIME_STEM="$(basename "$TRAIN_RUNTIME_CONFIG_FILE" .yaml)"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/output/${MODEL_STEM}_${RUNTIME_STEM}_$(date +%Y%m%d_%H%M%S)}"
INIT_CHECKPOINT="${INIT_CHECKPOINT:-}"
RESUME_CHECKPOINT="${RESUME_CHECKPOINT:-}"
if [[ -n "$INIT_CHECKPOINT" && -n "$RESUME_CHECKPOINT" || -z "$INIT_CHECKPOINT" && -z "$RESUME_CHECKPOINT" ]]; then
    echo "Set exactly one of INIT_CHECKPOINT and RESUME_CHECKPOINT." >&2
    exit 1
fi
if [ -n "$RESUME_CHECKPOINT" ]; then
    start_args=(--resume_from_checkpoint "$RESUME_CHECKPOINT")
    resume_checkpoint_trimmed="${RESUME_CHECKPOINT%/}"
    ENACTIVE_RESUME_CHECKPOINT_ID="$(basename "$resume_checkpoint_trimmed")"
    IGNORE_DATA_SKIP="${IGNORE_DATA_SKIP:-False}"
    echo "Resuming: IGNORE_DATA_SKIP=${IGNORE_DATA_SKIP}"
else
    start_args=(--init "$INIT_CHECKPOINT")
    ENACTIVE_RESUME_CHECKPOINT_ID="<none>"
    IGNORE_DATA_SKIP="${IGNORE_DATA_SKIP:-False}"
fi
export ENACTIVE_RESUME_CHECKPOINT_ID

if [ ! -f "$ACCELERATE_CONFIG" ]; then
    echo "Missing accelerate config: $ACCELERATE_CONFIG" >&2
    echo "Set ACCELERATE_CONFIG explicitly or add the matching topology under scripts/configs/runtime/accelerate/." >&2
    exit 1
fi

ACCELERATE_CONFIG="$(prepare_accelerate_config \
    "$MODEL_CONFIG_FILE" "$ACCELERATE_CONFIG" "${OUTPUT_DIR}/resolved_configs/accelerate.yaml")"

# Make the resolved launch contract visible to the Python-side cross-rank preflight,
# including when this script supplied a single-node default.
export MODEL_CONFIG_FILE DATASET_CONFIG_FILE TRAIN_RUNTIME_CONFIG_FILE ACCELERATE_CONFIG
export NUM_NODES NODE_RANK NUM_GPUS_PER_NODE MAIN_NODE_IP MASTER_PORT OUTPUT_DIR
export INIT_CHECKPOINT RESUME_CHECKPOINT

mkdir -p "$OUTPUT_DIR"
export WANDB_NAME="${WANDB_NAME:-$(basename "$OUTPUT_DIR")}"

echo "========================================"
echo "Starting Enactive training"
echo "========================================"
echo "Train script:          $TRAIN_SCRIPT"
echo "Model config:          $MODEL_CONFIG_FILE"
echo "Train runtime config:  $TRAIN_RUNTIME_CONFIG_FILE"
echo "Data config:           $DATASET_CONFIG_FILE"
echo "Accelerate config:     $ACCELERATE_CONFIG"
echo "Nodes:                 $NUM_NODES (rank=$NODE_RANK)"
echo "GPUs per node:         $NUM_GPUS_PER_NODE"
echo "Total GPU processes:   $TOTAL_GPUS"
echo "Preflight port:        $ENACTIVE_PREFLIGHT_PORT"
echo "Batch / grad accum:    $BATCH_SIZE / $GRADIENT_ACCUMULATION"
echo "CUDA allocator:        $PYTORCH_CUDA_ALLOC_CONF"
echo "NCCL socket interface: ${NCCL_SOCKET_IFNAME:-<auto>}"
echo "Gloo socket interface: ${GLOO_SOCKET_IFNAME:-<auto>}"
echo "NCCL IB HCAs:          ${NCCL_IB_HCA:-<auto>}"
echo "NCCL RDMA selection:   ${ENACTIVE_NCCL_RDMA_SUMMARY:-<auto>}"
echo "Output dir:            $OUTPUT_DIR"
echo "Initial weights:       ${INIT_CHECKPOINT:-<none>}"
echo "Resume checkpoint:     ${RESUME_CHECKPOINT:-<none>}"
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
    --model_config_path "$MODEL_CONFIG_FILE" \
    --train_runtime_config_path "$TRAIN_RUNTIME_CONFIG_FILE" \
    --vla_dataset_config_path "$DATASET_CONFIG_FILE" \
    "${start_args[@]}" \
    --ignore_data_skip "$IGNORE_DATA_SKIP" \
    --output_dir "$OUTPUT_DIR"

echo "========================================"
echo "Training completed."
echo "Checkpoints saved to: $OUTPUT_DIR"
echo "========================================"
