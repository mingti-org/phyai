#!/bin/bash
# Watch an Enactive training output directory and restart scripts/entrypoints/train/train_enactive.sh
# from the latest checkpoint when the training process disappears.
#
# Typical usage:
#   INIT_CHECKPOINT=/path/to/initial-policy \
#   OUTPUT_DIR=output/policy_pi_run \
#   MODEL_CONFIG_FILE=scripts/configs/models/enactive_layerwise__qwen3_vl_action_native_gen_state.yaml \
#   TRAIN_RUNTIME_CONFIG_FILE=scripts/configs/runtime/vla__summary_context.yaml \
#   DATASET_CONFIG_FILE=scripts/configs/data/gr00t__ce_r2r_rxr__h32.yaml \
#   TMUX_SESSION=run \
#   bash scripts/entrypoints/train/watchdog_train.sh
#
# The watchdog exits only when the versioned training completion record agrees
# with the finalized root policy manifest and Trainer state.

set -u

SCRIPT_PATH="${BASH_SOURCE[0]}"
while [ -L "$SCRIPT_PATH" ]; do
    SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
    SCRIPT_PATH="$(readlink "$SCRIPT_PATH")"
    [[ "$SCRIPT_PATH" != /* ]] && SCRIPT_PATH="$SCRIPT_DIR/$SCRIPT_PATH"
done
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
TMUX_SESSION="${TMUX_SESSION:-run}"
TMUX_WINDOW="${TMUX_WINDOW:-0}"
TMUX_WINDOW_NAME="${TMUX_WINDOW_NAME:-run}"
TARGET="${TMUX_TARGET:-${TMUX_SESSION}:${TMUX_WINDOW}}"

OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/output/policy_pi_vla_summary_watchdog_$(date +%Y%m%d_%H%M%S)}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-${PROJECT_ROOT}/scripts/entrypoints/train/train_enactive.sh}"
MODEL_CONFIG_FILE="${MODEL_CONFIG_FILE:-${PROJECT_ROOT}/scripts/configs/models/enactive_layerwise__qwen3_vl_action_native_gen_state.yaml}"
TRAIN_RUNTIME_CONFIG_FILE="${TRAIN_RUNTIME_CONFIG_FILE:-${PROJECT_ROOT}/scripts/configs/runtime/vla__summary_context.yaml}"
DATASET_CONFIG_FILE="${DATASET_CONFIG_FILE:-${PROJECT_ROOT}/scripts/configs/data/gr00t__ce_r2r_rxr__h32.yaml}"
WATCHDOG_PYTHON_BIN="${WATCHDOG_PYTHON_BIN:-${PROJECT_ROOT}/.venv/bin/python}"
WATCHDOG_TRAINING_COMPLETE_RECORD="${OUTPUT_DIR}/training_complete.json"

CHECK_INTERVAL="${CHECK_INTERVAL:-120}"
STARTUP_WAIT="${STARTUP_WAIT:-300}"
WATCHDOG_RESTART_ENABLED="${WATCHDOG_RESTART_ENABLED:-true}"
WATCHDOG_INITIAL_RESUME_CHECKPOINT="${WATCHDOG_INITIAL_RESUME_CHECKPOINT:-}"
WATCHDOG_COORDINATE_RESTART="${WATCHDOG_COORDINATE_RESTART:-false}"
WATCHDOG_PEER_HOSTS="${WATCHDOG_PEER_HOSTS:-}"
WATCHDOG_PEER_PROJECT_ROOT="${WATCHDOG_PEER_PROJECT_ROOT:-${PROJECT_ROOT}}"
WATCHDOG_PEER_PYTHON_BIN="${WATCHDOG_PEER_PYTHON_BIN:-${WATCHDOG_PEER_PROJECT_ROOT}/.venv/bin/python}"
WATCHDOG_PEER_OUTPUT_DIR="${WATCHDOG_PEER_OUTPUT_DIR:-${OUTPUT_DIR}}"
case "$WATCHDOG_PEER_OUTPUT_DIR" in
    /*) ;;
    *) WATCHDOG_PEER_OUTPUT_DIR="${WATCHDOG_PEER_PROJECT_ROOT%/}/${WATCHDOG_PEER_OUTPUT_DIR#./}" ;;
esac
NUM_NODES="${NUM_NODES:-}"
NUM_GPUS_PER_NODE="${NUM_GPUS_PER_NODE:-${NUM_GPUS:-}}"
WATCHDOG_EXPECTED_WORLD_SIZE="${WATCHDOG_EXPECTED_WORLD_SIZE:-}"
WATCHDOG_RESTART_MARKER="${WATCHDOG_RESTART_MARKER:-${OUTPUT_DIR}/.watchdog_resume_checkpoint}"
WATCHDOG_PEER_RESTART_MARKER="${WATCHDOG_PEER_RESTART_MARKER:-${WATCHDOG_PEER_OUTPUT_DIR}/.watchdog_resume_checkpoint}"
WATCHDOG_COMMIT_RECORD="${WATCHDOG_COMMIT_RECORD:-${OUTPUT_DIR}/.watchdog_resume_commit}"
WATCHDOG_PEER_COMMIT_RECORD="${WATCHDOG_PEER_COMMIT_RECORD:-${WATCHDOG_PEER_OUTPUT_DIR}/.watchdog_resume_commit}"
WATCHDOG_PROPOSAL_RECORD="${WATCHDOG_PROPOSAL_RECORD:-${OUTPUT_DIR}/.watchdog_resume_proposal}"
WATCHDOG_PEER_PROPOSAL_RECORD="${WATCHDOG_PEER_PROPOSAL_RECORD:-${WATCHDOG_PEER_OUTPUT_DIR}/.watchdog_resume_proposal}"
WATCHDOG_NODE_RANK="${WATCHDOG_NODE_RANK:-${NODE_RANK:-}}"
WATCHDOG_COORDINATOR_RANK="${WATCHDOG_COORDINATOR_RANK:-0}"
WATCHDOG_LEADER_ID="${WATCHDOG_LEADER_ID:-${HOSTNAME:-unknown}:${WATCHDOG_NODE_RANK:-unknown}}"
WATCHDOG_STARTED_MARKER="${WATCHDOG_STARTED_MARKER:-${OUTPUT_DIR}/.watchdog_training_started}"
WATCHDOG_CHECKPOINT_OBSERVED_MARKER="${WATCHDOG_CHECKPOINT_OBSERVED_MARKER:-${OUTPUT_DIR}/.watchdog_checkpoint_observed}"
WATCHDOG_SCRATCH_RESTART_COUNT_FILE="${WATCHDOG_SCRATCH_RESTART_COUNT_FILE:-${OUTPUT_DIR}/.watchdog_scratch_restart_count}"
WATCHDOG_RESTART_HISTORY="${WATCHDOG_RESTART_HISTORY:-${OUTPUT_DIR}/.watchdog_restart_history}"
WATCHDOG_LOCK_FILE="${WATCHDOG_LOCK_FILE:-${OUTPUT_DIR}/.watchdog.lock}"
WATCHDOG_REQUIRE_CONSISTENT_CHECKPOINT="${WATCHDOG_REQUIRE_CONSISTENT_CHECKPOINT:-${ENACTIVE_VALIDATE_DDP_CHECKPOINT:-true}}"
WATCHDOG_CONSISTENCY_MARKER="${WATCHDOG_CONSISTENCY_MARKER:-.ddp_consistent}"
WATCHDOG_STOP_ON_FATAL="${WATCHDOG_STOP_ON_FATAL:-true}"
WATCHDOG_FATAL_PATTERN="${WATCHDOG_FATAL_PATTERN:-DDP checkpoint consistency check failed|Do not resume from this checkpoint; ranks have diverged|Expected to have finished reduction|marked as ready twice|No API key configured}"
WATCHDOG_MAX_SCRATCH_RESTARTS="${WATCHDOG_MAX_SCRATCH_RESTARTS:-1}"
WATCHDOG_MAX_RESTARTS_IN_WINDOW="${WATCHDOG_MAX_RESTARTS_IN_WINDOW:-3}"
WATCHDOG_RESTART_WINDOW_SECONDS="${WATCHDOG_RESTART_WINDOW_SECONDS:-21600}"
WATCHDOG_RESTART_BACKOFF_SECONDS="${WATCHDOG_RESTART_BACKOFF_SECONDS:-300}"
WATCHDOG_RESTART_BACKOFF_MAX_SECONDS="${WATCHDOG_RESTART_BACKOFF_MAX_SECONDS:-1200}"
WATCHDOG_PEER_MISSING_THRESHOLD="${WATCHDOG_PEER_MISSING_THRESHOLD:-2}"

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

bool_enabled() {
    case "$(printf '%s' "${1:-}" | tr '[:upper:]' '[:lower:]')" in
        0|false|no|off) return 1 ;;
        *) return 0 ;;
    esac
}

validate_scratch_restart_limit() {
    case "$WATCHDOG_MAX_SCRATCH_RESTARTS" in
        0|1) return 0 ;;
        *)
            log "WATCHDOG_MAX_SCRATCH_RESTARTS must be 0 or 1, got ${WATCHDOG_MAX_SCRATCH_RESTARTS}."
            exit 1
            ;;
    esac
}

validate_coordination_identity() {
    [ "$WATCHDOG_COORDINATE_RESTART" = "true" ] || return 0
    [ -n "$WATCHDOG_PEER_HOSTS" ] || return 0
    case "$WATCHDOG_NODE_RANK" in
        ''|*[!0-9]*)
            log "Coordinated restart requires numeric NODE_RANK/WATCHDOG_NODE_RANK."
            exit 1
            ;;
    esac
    case "$WATCHDOG_COORDINATOR_RANK" in
        ''|*[!0-9]*)
            log "WATCHDOG_COORDINATOR_RANK must be a non-negative integer."
            exit 1
            ;;
    esac
    case "${NUM_NODES:-}" in
        ''|*[!0-9]*|0)
            log "Coordinated restart requires positive integer NUM_NODES."
            exit 1
            ;;
    esac
    case "${NUM_GPUS_PER_NODE:-}" in
        ''|*[!0-9]*|0)
            log "Coordinated restart requires positive integer NUM_GPUS_PER_NODE."
            exit 1
            ;;
    esac
    if [ -z "$WATCHDOG_EXPECTED_WORLD_SIZE" ]; then
        WATCHDOG_EXPECTED_WORLD_SIZE=$((NUM_NODES * NUM_GPUS_PER_NODE))
    fi
    case "$WATCHDOG_EXPECTED_WORLD_SIZE" in
        ''|*[!0-9]*|0)
            log "WATCHDOG_EXPECTED_WORLD_SIZE must be a positive integer."
            exit 1
            ;;
    esac
    case "$WATCHDOG_LEADER_ID" in
        ''|*[!A-Za-z0-9._:-]*)
            log "WATCHDOG_LEADER_ID must contain only ASCII letters, digits, '.', '_', ':', or '-'."
            exit 1
            ;;
    esac
    case "$WATCHDOG_PEER_MISSING_THRESHOLD" in
        ''|*[!0-9]*|0)
            log "WATCHDOG_PEER_MISSING_THRESHOLD must be a positive integer."
            exit 1
            ;;
    esac
}

is_coordination_leader() {
    [ "$WATCHDOG_COORDINATE_RESTART" = "true" ] \
        && [ -n "$WATCHDOG_PEER_HOSTS" ] \
        && [ "$WATCHDOG_NODE_RANK" = "$WATCHDOG_COORDINATOR_RANK" ]
}

acquire_watchdog_lock() {
    if ! command -v flock >/dev/null 2>&1; then
        log "flock is required to enforce one watchdog per output directory."
        exit 1
    fi
    mkdir -p "$(dirname "$WATCHDOG_LOCK_FILE")"
    exec 9>"$WATCHDOG_LOCK_FILE"
    if ! flock -n 9; then
        log "Another watchdog already owns ${WATCHDOG_LOCK_FILE}; exiting."
        exit 5
    fi
}

resolve_python_bin() {
    if [ -x "$WATCHDOG_PYTHON_BIN" ]; then
        return 0
    fi
    WATCHDOG_PYTHON_BIN="$(command -v python3 || true)"
    if [ -z "$WATCHDOG_PYTHON_BIN" ]; then
        log "Python 3 is required for strict policy checkpoint validation."
        exit 1
    fi
}

validate_policy_checkpoint() {
    local checkpoint_dir="$1"

    (
        cd "$PROJECT_ROOT" \
            && "$WATCHDOG_PYTHON_BIN" -m enactive.core.checkpoint.training_lifecycle \
                checkpoint "$checkpoint_dir"
    ) >/dev/null 2>&1
}

checkpoint_name_step() {
    local ckpt_name="$1"

    [[ "$ckpt_name" =~ ^checkpoint-(0|[1-9][0-9]*)$ ]] || return 1
    printf '%s\n' "${BASH_REMATCH[1]}"
}

# A non-shared-filesystem node may own only some distributed resume shards.
# Strictly complete checkpoints are candidates immediately.  FSDP node-local
# candidates also need the consistency marker; DeepSpeed ZeRO-2 node-local
# candidates use their own shard/topology contract instead.
checkpoint_sync_candidate() {
    local ckpt_name="$1" ckpt_dir step layout

    [ "$WATCHDOG_COORDINATE_RESTART" = "true" ] || return 1
    [ -n "$WATCHDOG_PEER_HOSTS" ] || return 1
    checkpoint_complete "$ckpt_name" && return 0
    step="$(checkpoint_name_step "$ckpt_name")" || return 1
    ckpt_dir="${OUTPUT_DIR}/${ckpt_name}"
    layout="$(local_checkpoint_layout_state "$ckpt_dir" "$step")" || return 1
    if [ "$layout" = "deepspeed" ]; then
        (
            cd "$PROJECT_ROOT" \
                && "$WATCHDOG_PYTHON_BIN" -m enactive.core.checkpoint.training_lifecycle \
                    node-local-save "$ckpt_dir" "$step" "$WATCHDOG_EXPECTED_WORLD_SIZE" "$NUM_GPUS_PER_NODE"
        ) >/dev/null 2>&1 || return 1
        return 0
    fi
    [ -f "${ckpt_dir}/${WATCHDOG_CONSISTENCY_MARKER}" ] || return 1
    (
        cd "$PROJECT_ROOT" \
            && "$WATCHDOG_PYTHON_BIN" -m enactive.core.checkpoint.training_lifecycle \
                sync-candidate "$ckpt_dir" "$step" "$WATCHDOG_EXPECTED_WORLD_SIZE"
    ) >/dev/null 2>&1 || return 1
    return 0
}

checkpoint_dir_complete() {
    local ckpt_dir="$1" ckpt_name step layout

    [ -d "$ckpt_dir" ] || return 1
    ckpt_name="${ckpt_dir##*/}"
    step="$(checkpoint_name_step "$ckpt_name")" || return 1
    layout="$(local_checkpoint_layout_state "$ckpt_dir" "$step")" || return 1
    validate_policy_checkpoint "$ckpt_dir" || return 1
    if bool_enabled "$WATCHDOG_REQUIRE_CONSISTENT_CHECKPOINT" && [ "$layout" != "deepspeed" ]; then
        [ -f "${ckpt_dir}/${WATCHDOG_CONSISTENCY_MARKER}" ] || return 1
    fi
}

checkpoint_complete() {
    local ckpt_name="$1"
    case "$ckpt_name" in
        */*) checkpoint_dir_complete "$ckpt_name" ;;
        *) checkpoint_dir_complete "${OUTPUT_DIR}/${ckpt_name}" ;;
    esac
}

checkpoint_node_local_deepspeed_ready() {
    local ckpt_name="$1" step layout
    local ckpt_dir="${OUTPUT_DIR}/${ckpt_name}"

    [ "$WATCHDOG_COORDINATE_RESTART" = "true" ] || return 1
    [ -n "$WATCHDOG_PEER_HOSTS" ] || return 1
    step="$(checkpoint_name_step "$ckpt_name")" || return 1
    layout="$(local_checkpoint_layout_state "$ckpt_dir" "$step")" || return 1
    [ "$layout" = "deepspeed" ] || return 1
    (
        cd "$PROJECT_ROOT" \
            && "$WATCHDOG_PYTHON_BIN" -m enactive.core.checkpoint.training_lifecycle \
                node-local-save "$ckpt_dir" "$step" "$WATCHDOG_EXPECTED_WORLD_SIZE" "$NUM_GPUS_PER_NODE"
    ) >/dev/null 2>&1
}

latest_checkpoint() {
    local ckpt

    for ckpt in $(find -L "$OUTPUT_DIR" -maxdepth 1 -name 'checkpoint-*' -printf '%f\n' 2>/dev/null | sort -Vr); do
        if checkpoint_complete "$ckpt" || checkpoint_sync_candidate "$ckpt"; then
            printf '%s\n' "$ckpt"
            return 0
        fi
    done
}

has_complete_local_checkpoint() {
    local ckpt

    for ckpt in $(find -L "$OUTPUT_DIR" -maxdepth 1 -name 'checkpoint-*' -printf '%f\n' 2>/dev/null | sort -Vr); do
        checkpoint_complete "$ckpt" && return 0
    done
    return 1
}

# While training is healthy, the watchdog only needs to remember that a
# checkpoint publication completed. The manifest is written last and the
# consistency marker is atomic; strict state validation still runs before any
# restart. Avoid repeatedly parsing large optimizer archives in the background.
has_published_checkpoint_record() {
    local ckpt ckpt_dir manifest marker step layout

    for ckpt in $(find -L "$OUTPUT_DIR" -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' 2>/dev/null | sort -Vr); do
        ckpt_dir="${OUTPUT_DIR}/${ckpt}"
        manifest="${ckpt_dir}/checkpoint_manifest.json"
        [ -f "$manifest" ] && [ ! -L "$manifest" ] && [ -s "$manifest" ] || continue
        step="$(checkpoint_name_step "$ckpt")" || continue
        layout="$(local_checkpoint_layout_state "$ckpt_dir" "$step")" || continue
        if bool_enabled "$WATCHDOG_REQUIRE_CONSISTENT_CHECKPOINT" && [ "$layout" != "deepspeed" ]; then
            marker="${ckpt_dir}/${WATCHDOG_CONSISTENCY_MARKER}"
            [ -f "$marker" ] && [ ! -L "$marker" ] && [ -s "$marker" ] || continue
        fi
        return 0
    done
    return 1
}

has_any_checkpoint_directory() {
    [ -n "$(find -L "$OUTPUT_DIR" -maxdepth 1 -type d -name 'checkpoint-*' -print -quit 2>/dev/null)" ]
}

has_higher_marked_checkpoint_directory() {
    local ckpt_name="$1" current_step candidate candidate_step

    current_step="$(checkpoint_name_step "$ckpt_name")" || return 0
    for candidate in $(find -L "$OUTPUT_DIR" -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' 2>/dev/null); do
        candidate_step="$(checkpoint_name_step "$candidate")" || continue
        [ -f "${OUTPUT_DIR}/${candidate}/${WATCHDOG_CONSISTENCY_MARKER}" ] || continue
        if (( 10#$candidate_step > 10#$current_step )); then
            return 0
        fi
    done
    return 1
}

resolve_checkpoint_name() {
    local value="$1"
    local ckpt_name

    [ -n "$value" ] || return 1
    ckpt_name="${value##*/}"
    case "$ckpt_name" in
        checkpoint-*) ;;
        *) return 1 ;;
    esac
    if checkpoint_complete "$ckpt_name" || checkpoint_sync_candidate "$ckpt_name"; then
        printf '%s\n' "$ckpt_name"
        return 0
    fi
    case "$value" in
        */*)
            if checkpoint_dir_complete "$value"; then
                printf '%s\n' "$value"
                return 0
            fi
            ;;
    esac
    return 1
}

peer_hosts() {
    printf '%s\n' "$WATCHDOG_PEER_HOSTS" | tr ',' ' '
}

peer_checkpoint_complete() {
    local peer="$1"
    local ckpt_name="$2"
    local step state quoted_root quoted_checkpoint quoted_python quoted_step
    local quoted_world_size quoted_local_world_size

    step="$(checkpoint_name_step "$ckpt_name")" || return 1
    state="$(peer_checkpoint_layout_state "$peer" "${WATCHDOG_PEER_OUTPUT_DIR}/${ckpt_name}" "$step")" \
        || return 1
    printf -v quoted_root '%q' "$WATCHDOG_PEER_PROJECT_ROOT"
    printf -v quoted_checkpoint '%q' "${WATCHDOG_PEER_OUTPUT_DIR}/${ckpt_name}"
    printf -v quoted_python '%q' "$WATCHDOG_PEER_PYTHON_BIN"
    printf -v quoted_step '%q' "$step"
    printf -v quoted_world_size '%q' "$WATCHDOG_EXPECTED_WORLD_SIZE"
    printf -v quoted_local_world_size '%q' "$NUM_GPUS_PER_NODE"
    if [ "$state" = "deepspeed" ]; then
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
            "set -eu; cd ${quoted_root}; python_bin=${quoted_python}; if [ ! -x \"\$python_bin\" ]; then python_bin=python3; fi; if \"\$python_bin\" -m enactive.core.checkpoint.training_lifecycle checkpoint ${quoted_checkpoint}; then exit 0; fi; \"\$python_bin\" -m enactive.core.checkpoint.training_lifecycle node-local-save ${quoted_checkpoint} ${quoted_step} ${quoted_world_size} ${quoted_local_world_size}" \
            >/dev/null 2>&1
        return
    fi
    if bool_enabled "$WATCHDOG_REQUIRE_CONSISTENT_CHECKPOINT"; then
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
            "set -eu; cd ${quoted_root}; python_bin=${quoted_python}; if [ ! -x \"\$python_bin\" ]; then python_bin=python3; fi; \"\$python_bin\" -m enactive.core.checkpoint.training_lifecycle checkpoint ${quoted_checkpoint} && \"\$python_bin\" -m enactive.core.checkpoint.training_lifecycle consistency-marker ${quoted_checkpoint} ${quoted_step} ${quoted_world_size}" \
            >/dev/null 2>&1
    else
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
            "cd ${quoted_root} || exit; python_bin=${quoted_python}; if [ ! -x \"\$python_bin\" ]; then python_bin=python3; fi; \"\$python_bin\" -m enactive.core.checkpoint.training_lifecycle checkpoint ${quoted_checkpoint}" \
            >/dev/null 2>&1
    fi
}

peer_training_complete() {
    local peer="$1"
    local quoted_root quoted_output quoted_python

    printf -v quoted_root '%q' "$WATCHDOG_PEER_PROJECT_ROOT"
    printf -v quoted_output '%q' "$WATCHDOG_PEER_OUTPUT_DIR"
    printf -v quoted_python '%q' "$WATCHDOG_PEER_PYTHON_BIN"
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
        "cd ${quoted_root} || exit; python_bin=${quoted_python}; if [ ! -x \"\$python_bin\" ]; then python_bin=python3; fi; \"\$python_bin\" -m enactive.core.checkpoint.training_lifecycle training-complete ${quoted_output}" \
        >/dev/null 2>&1
}

cluster_training_complete() {
    local peer

    [ "$WATCHDOG_COORDINATE_RESTART" = "true" ] || return 1
    [ -n "$WATCHDOG_PEER_HOSTS" ] || return 1
    for peer in $(peer_hosts); do
        if peer_training_complete "$peer"; then
            return 0
        fi
    done
    return 1
}

cluster_peers_training_running() {
    local peer pattern quoted_pattern

    is_coordination_leader || return 0
    pattern="[t]rain_enactive.py.*${WATCHDOG_PEER_OUTPUT_DIR##*/}|[a]ccelerate launch.*${WATCHDOG_PEER_OUTPUT_DIR##*/}"
    printf -v quoted_pattern '%q' "$pattern"
    for peer in $(peer_hosts); do
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
            "watchdog_training_process_probe=1; pgrep -af ${quoted_pattern} >/dev/null" \
            >/dev/null 2>&1 || return 1
    done
}

marker_checkpoint() {
    local ckpt_name

    [ -f "$WATCHDOG_RESTART_MARKER" ] || return 1
    ckpt_name="$(head -n 1 "$WATCHDOG_RESTART_MARKER" 2>/dev/null || true)"
    resolve_checkpoint_name "$ckpt_name"
}

marker_consensus_record() {
    local record generation leader_id step ckpt_name extra

    record="$(read_local_consensus_record "$WATCHDOG_RESTART_MARKER")" || return 1
    IFS=' ' read -r generation leader_id step ckpt_name extra <<< "$record"
    [ -z "${extra:-}" ] || return 1
    resolve_checkpoint_name "$ckpt_name" >/dev/null || return 1
    printf '%s\n' "$record"
}

request_peer_restart() {
    local generation="$1" leader_id="$2" step="$3" ckpt_name="$4"
    local peer pattern expected quoted_root quoted_marker quoted_proposal quoted_commit
    local quoted_expected quoted_pattern

    [ "$WATCHDOG_COORDINATE_RESTART" = "true" ] || return 0
    [ -n "$WATCHDOG_PEER_HOSTS" ] || return 0
    expected="$(canonical_consensus_record "$generation" "$leader_id" "$step" "$ckpt_name")" \
        || return 1

    pattern="[t]rain_enactive.py.*${WATCHDOG_PEER_OUTPUT_DIR##*/}|[a]ccelerate launch.*${WATCHDOG_PEER_OUTPUT_DIR##*/}"
    printf -v quoted_root '%q' "$WATCHDOG_PEER_PROJECT_ROOT"
    printf -v quoted_marker '%q' "$WATCHDOG_PEER_RESTART_MARKER"
    printf -v quoted_proposal '%q' "$WATCHDOG_PEER_PROPOSAL_RECORD"
    printf -v quoted_commit '%q' "$WATCHDOG_PEER_COMMIT_RECORD"
    printf -v quoted_expected '%q' "$expected"
    printf -v quoted_pattern '%q' "$pattern"

    for peer in $(peer_hosts); do
        log "Requesting peer restart on ${peer} from ${ckpt_name}"
        if ! ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
            "set -eu; watchdog_checkpoint_restart_publish=1; cd ${quoted_root}; marker=${quoted_marker}; proposal=${quoted_proposal}; commit=${quoted_commit}; expected=${quoted_expected}; [ -f \"\${proposal}\" ] && [ ! -L \"\${proposal}\" ] && [ \"\$(cat \"\${proposal}\")\" = \"\${expected}\" ]; [ -f \"\${commit}\" ] && [ ! -L \"\${commit}\" ] && [ \"\$(cat \"\${commit}\")\" = \"\${expected}\" ]; mkdir -p \"\$(dirname \"\${marker}\")\"; tmp=\"\${marker}.tmp.\$\$\"; printf '%s\\n' \"\${expected}\" > \"\${tmp}\"; mv \"\${tmp}\" \"\${marker}\"; pids=\$(pgrep -f ${quoted_pattern} || true); if [ -n \"\${pids}\" ]; then kill -TERM \${pids}; fi"; then
            log "Failed to request peer restart on ${peer}; deferring local restart."
            return 1
        fi
    done
}

# The checkpoint owner classifies both local and remote node state.
local_checkpoint_layout_state() {
    local checkpoint_dir="$1" step="$2"
    (
        cd "$PROJECT_ROOT" \
            && "$WATCHDOG_PYTHON_BIN" -m enactive.core.checkpoint.training_lifecycle \
                layout "$checkpoint_dir" "$step"
    )
}

peer_checkpoint_layout_state() {
    local peer="$1" checkpoint_dir="$2" step="$3"
    local quoted_root quoted_checkpoint quoted_python quoted_step state

    printf -v quoted_root '%q' "$WATCHDOG_PEER_PROJECT_ROOT"
    printf -v quoted_checkpoint '%q' "$checkpoint_dir"
    printf -v quoted_python '%q' "$WATCHDOG_PEER_PYTHON_BIN"
    printf -v quoted_step '%q' "$step"
    state="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
        "cd ${quoted_root} && ${quoted_python} -m enactive.core.checkpoint.training_lifecycle layout ${quoted_checkpoint} ${quoted_step}")" || {
        log "Peer ${peer} rejected the checkpoint layout at step ${step}."
        return 1
    }
    case "$state" in
        deepspeed|fsdp|plain|missing) printf '%s\n' "$state" ;;
        *)
            log "Peer ${peer} returned an invalid checkpoint layout state: ${state}"
            return 1
            ;;
    esac
}

validate_local_deepspeed_union() {
    local tag_dir="$1" entry name
    local model_states=0 optimizer_states=0

    [ -d "$tag_dir" ] && [ ! -L "$tag_dir" ] || return 1
    for entry in "${tag_dir}"/*; do
        if [ ! -e "$entry" ] && [ ! -L "$entry" ]; then
            continue
        fi
        if [ ! -f "$entry" ] || [ -L "$entry" ] || [ ! -s "$entry" ]; then
            log "Refusing non-regular, linked, or empty DeepSpeed state: ${entry}"
            return 1
        fi
        name="${entry##*/}"
        case "$name" in
            *_model_states.pt) model_states=$((model_states + 1)) ;;
            *_optim_states.pt) optimizer_states=$((optimizer_states + 1)) ;;
        esac
    done
    if (( model_states == 0 || optimizer_states == 0 )); then
        log "DeepSpeed resume requires both model and optimizer rank states in ${tag_dir}."
        return 1
    fi
}

local_trainer_state_fingerprint() {
    local checkpoint_dir="$1" step="$2"

    (
        cd "$PROJECT_ROOT" \
            && "$WATCHDOG_PYTHON_BIN" -m enactive.core.checkpoint.training_lifecycle \
                trainer-state-fingerprint "$checkpoint_dir" "$step"
    ) 2>/dev/null
}

peer_trainer_state_matches() {
    local peer="$1" checkpoint_dir="$2" step="$3" expected_fingerprint="$4"
    local quoted_root quoted_checkpoint quoted_python quoted_step quoted_fingerprint

    printf -v quoted_root '%q' "$WATCHDOG_PEER_PROJECT_ROOT"
    printf -v quoted_checkpoint '%q' "$checkpoint_dir"
    printf -v quoted_python '%q' "$WATCHDOG_PEER_PYTHON_BIN"
    printf -v quoted_step '%q' "$step"
    printf -v quoted_fingerprint '%q' "$expected_fingerprint"
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
        "set -eu; root=${quoted_root}; checkpoint=${quoted_checkpoint}; python_bin=${quoted_python}; step=${quoted_step}; expected_fingerprint=${quoted_fingerprint}; if [ ! -x \"\$python_bin\" ]; then python_bin=python3; fi; cd \"\$root\"; \"\$python_bin\" -m enactive.core.checkpoint.training_lifecycle trainer-state-fingerprint \"\$checkpoint\" \"\$step\" \"\$expected_fingerprint\"" \
        >/dev/null 2>&1
}

local_sync_candidates() {
    local ckpt

    for ckpt in $(find -L "$OUTPUT_DIR" -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' 2>/dev/null | sort -Vr); do
        checkpoint_sync_candidate "$ckpt" || continue
        printf '%s\n' "$ckpt"
    done
}

# A proposal ACK validates that a peer can resume the same checkpoint name.
# Rank-local FSDP peers attest DCP shards plus the consistency marker; rank-local
# DeepSpeed peers attest their own ZeRO-2 shards and may materialize local latest.
peer_checkpoint_proposal_ack() {
    local peer="$1" ckpt_name="$2" step="$3"
    local quoted_root quoted_checkpoint quoted_python quoted_step quoted_world_size
    local quoted_local_world_size state

    printf -v quoted_root '%q' "$WATCHDOG_PEER_PROJECT_ROOT"
    printf -v quoted_checkpoint '%q' "${WATCHDOG_PEER_OUTPUT_DIR}/${ckpt_name}"
    printf -v quoted_python '%q' "$WATCHDOG_PEER_PYTHON_BIN"
    printf -v quoted_step '%q' "$step"
    printf -v quoted_world_size '%q' "$WATCHDOG_EXPECTED_WORLD_SIZE"
    printf -v quoted_local_world_size '%q' "$NUM_GPUS_PER_NODE"
    state="$(peer_checkpoint_layout_state "$peer" "${WATCHDOG_PEER_OUTPUT_DIR}/${ckpt_name}" "$step")" \
        || return 1
    case "$state" in
        deepspeed)
            ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
                "set -eu; watchdog_checkpoint_proposal_ack=1; step=${quoted_step}; cd ${quoted_root}; python_bin=${quoted_python}; if [ ! -x \"\$python_bin\" ]; then python_bin=python3; fi; \"\$python_bin\" -m enactive.core.checkpoint.training_lifecycle node-local-save ${quoted_checkpoint} \"\$step\" ${quoted_world_size} ${quoted_local_world_size}" \
                >/dev/null 2>&1 || return 1
            ;;
        fsdp)
            ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
                "set -eu; watchdog_checkpoint_proposal_ack=1; step=${quoted_step}; cd ${quoted_root}; python_bin=${quoted_python}; if [ ! -x \"\$python_bin\" ]; then python_bin=python3; fi; \"\$python_bin\" -m enactive.core.checkpoint.training_lifecycle consistency-marker ${quoted_checkpoint} \"\$step\" ${quoted_world_size} && \"\$python_bin\" -m enactive.core.checkpoint.training_lifecycle node-local-save ${quoted_checkpoint} \"\$step\" ${quoted_world_size} ${quoted_local_world_size}" \
                >/dev/null 2>&1 || return 1
            ;;
        plain)
            ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
                "set -eu; watchdog_checkpoint_proposal_ack=1; step=${quoted_step}; cd ${quoted_root}; python_bin=${quoted_python}; if [ ! -x \"\$python_bin\" ]; then python_bin=python3; fi; \"\$python_bin\" -m enactive.core.checkpoint.training_lifecycle consistency-marker ${quoted_checkpoint} \"\$step\" ${quoted_world_size} && \"\$python_bin\" -m enactive.core.checkpoint.training_lifecycle sync-candidate ${quoted_checkpoint} \"\$step\" ${quoted_world_size}" \
                >/dev/null 2>&1 || return 1
            ;;
        missing)
            return 1
            ;;
    esac
    case "$state" in
        deepspeed|fsdp|plain) printf '%s\n' "$state" ;;
        *) return 1 ;;
    esac
}

cluster_consensus_checkpoint() {
    local ckpt step local_layout peer peer_layout agreed

    is_coordination_leader || return 1
    for ckpt in $(local_sync_candidates); do
        step="$(checkpoint_name_step "$ckpt")" || continue
        local_layout="$(local_checkpoint_layout_state "${OUTPUT_DIR}/${ckpt}" "$step")" \
            || continue
        agreed="true"
        for peer in $(peer_hosts); do
            peer_layout="$(peer_checkpoint_proposal_ack "$peer" "$ckpt" "$step")" || {
                agreed="false"
                break
            }
            if [ "$peer_layout" != "$local_layout" ]; then
                agreed="false"
                break
            fi
        done
        if [ "$agreed" = "true" ]; then
            printf '%s\n' "$ckpt"
            return 0
        fi
    done
    return 1
}

canonical_consensus_record() {
    local generation="$1" leader_id="$2" step="$3" ckpt_name="$4"

    case "$generation" in ''|*[!A-Za-z0-9._:-]*) return 1 ;; esac
    case "$leader_id" in ''|*[!A-Za-z0-9._:-]*) return 1 ;; esac
    case "$step" in ''|*[!0-9]*) return 1 ;; esac
    if [ "$step" != "0" ] && [ "${step#0}" != "$step" ]; then
        return 1
    fi
    [ "$ckpt_name" = "checkpoint-${step}" ] || return 1
    printf '%s %s %s %s\n' "$generation" "$leader_id" "$step" "$ckpt_name"
}

read_local_consensus_record() {
    local record_path="$1" generation leader_id step ckpt_name extra

    [ -f "$record_path" ] && [ ! -L "$record_path" ] || return 1
    IFS=' ' read -r generation leader_id step ckpt_name extra < "$record_path" || return 1
    [ -z "${extra:-}" ] || return 1
    canonical_consensus_record "$generation" "$leader_id" "$step" "$ckpt_name"
}

local_consensus_record_matches() {
    local record_path="$1" expected actual
    shift

    expected="$(canonical_consensus_record "$@")" || return 1
    actual="$(read_local_consensus_record "$record_path")" || return 1
    [ "$actual" = "$expected" ]
}

new_consensus_generation() {
    local step="$1" stamp

    stamp="$(date +%s%N 2>/dev/null || date +%s)"
    printf 'step%s-%s-%s-%s-%s\n' \
        "$step" "$WATCHDOG_LEADER_ID" "$stamp" "$$" "$RANDOM"
}

consensus_identity_for_checkpoint() {
    local ckpt_name="$1" step proposal committed generation leader_id old_step old_ckpt extra
    local committed_generation committed_leader committed_step committed_ckpt committed_extra

    step="$(checkpoint_name_step "$ckpt_name")" || return 1
    proposal="$(read_local_consensus_record "$WATCHDOG_PROPOSAL_RECORD")" || proposal=""
    committed="$(read_local_consensus_record "$WATCHDOG_COMMIT_RECORD")" || committed=""
    if [ -n "$proposal" ]; then
        IFS=' ' read -r generation leader_id old_step old_ckpt extra <<< "$proposal"
        if [ -z "${extra:-}" ] \
            && [ "$leader_id" = "$WATCHDOG_LEADER_ID" ] \
            && [ "$old_step" = "$step" ] \
            && [ "$old_ckpt" = "$ckpt_name" ]; then
            if [ -z "$committed" ] || [ "$proposal" = "$committed" ]; then
                printf '%s %s\n' "$generation" "$leader_id"
                return 0
            fi
            IFS=' ' read -r committed_generation committed_leader committed_step \
                committed_ckpt committed_extra <<< "$committed"
            if [ -z "${committed_extra:-}" ] \
                && [ "$committed_ckpt" = "checkpoint-${committed_step}" ] \
                && (( 10#$committed_step < 10#$step )); then
                printf '%s %s\n' "$generation" "$leader_id"
                return 0
            fi
        fi
    fi
    generation="$(new_consensus_generation "$step")" || return 1
    printf '%s %s\n' "$generation" "$WATCHDOG_LEADER_ID"
}

publish_local_proposal() {
    local generation="$1" leader_id="$2" step="$3" ckpt_name="$4"
    local expected existing committed old_generation old_leader old_step old_ckpt extra tmp

    expected="$(canonical_consensus_record "$generation" "$leader_id" "$step" "$ckpt_name")" \
        || return 1
    if [ -e "$WATCHDOG_PROPOSAL_RECORD" ] || [ -L "$WATCHDOG_PROPOSAL_RECORD" ]; then
        existing="$(read_local_consensus_record "$WATCHDOG_PROPOSAL_RECORD")" || return 1
        if [ "$existing" = "$expected" ]; then
            return 0
        fi
        committed="$(read_local_consensus_record "$WATCHDOG_COMMIT_RECORD")" || return 1
        [ "$existing" = "$committed" ] || return 1
        IFS=' ' read -r old_generation old_leader old_step old_ckpt extra <<< "$existing"
        (( 10#$old_step < 10#$step )) || return 1
    fi
    mkdir -p "$(dirname "$WATCHDOG_PROPOSAL_RECORD")" || return 1
    tmp="${WATCHDOG_PROPOSAL_RECORD}.tmp.$$"
    printf '%s\n' "$expected" > "$tmp" || return 1
    mv "$tmp" "$WATCHDOG_PROPOSAL_RECORD"
}

publish_cluster_proposal() {
    local generation="$1" leader_id="$2" step="$3" ckpt_name="$4" peer
    local expected quoted_record quoted_commit quoted_generation quoted_leader quoted_step quoted_ckpt

    expected="$(canonical_consensus_record "$generation" "$leader_id" "$step" "$ckpt_name")" \
        || return 1
    publish_local_proposal "$generation" "$leader_id" "$step" "$ckpt_name" || return 1
    printf -v quoted_record '%q' "$WATCHDOG_PEER_PROPOSAL_RECORD"
    printf -v quoted_commit '%q' "$WATCHDOG_PEER_COMMIT_RECORD"
    printf -v quoted_generation '%q' "$generation"
    printf -v quoted_leader '%q' "$leader_id"
    printf -v quoted_step '%q' "$step"
    printf -v quoted_ckpt '%q' "$ckpt_name"
    for peer in $(peer_hosts); do
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
            "set -eu; watchdog_checkpoint_proposal_publish=1; record=${quoted_record}; commit=${quoted_commit}; generation=${quoted_generation}; leader=${quoted_leader}; step=${quoted_step}; ckpt=${quoted_ckpt}; expected=\"\${generation} \${leader} \${step} \${ckpt}\"; mkdir -p \"\$(dirname \"\${record}\")\"; lock=\"\${record}.lock\"; mkdir \"\${lock}\" || exit 74; trap 'rmdir \"\${lock}\"' EXIT; if [ -e \"\${record}\" ] || [ -L \"\${record}\" ]; then [ -f \"\${record}\" ] && [ ! -L \"\${record}\" ] || exit 75; existing=\$(cat \"\${record}\"); if [ \"\${existing}\" = \"\${expected}\" ]; then exit 0; fi; [ -f \"\${commit}\" ] && [ ! -L \"\${commit}\" ] && [ \"\$(cat \"\${commit}\")\" = \"\${existing}\" ] || exit 76; read -r old_generation old_leader old_step old_ckpt extra <<EOF
\${existing}
EOF
case \"\${old_step}\" in ''|*[!0-9]*) exit 77 ;; esac; if [ \"\${old_step}\" != 0 ] && [ \"\${old_step#0}\" != \"\${old_step}\" ]; then exit 77; fi; [ -z \"\${extra:-}\" ] && [ \"\${old_ckpt}\" = checkpoint-\${old_step} ] && [ \"\${old_step}\" -lt \"\${step}\" ] || exit 78; fi; tmp=\"\${record}.tmp.\$\$\"; printf '%s\\n' \"\${expected}\" > \"\${tmp}\"; mv \"\${tmp}\" \"\${record}\"" \
            >/dev/null 2>&1 || return 1
    done
}

cluster_proposal_matches() {
    local generation="$1" leader_id="$2" step="$3" ckpt_name="$4" peer
    local expected quoted_record quoted_expected

    expected="$(canonical_consensus_record "$generation" "$leader_id" "$step" "$ckpt_name")" \
        || return 1
    local_consensus_record_matches "$WATCHDOG_PROPOSAL_RECORD" \
        "$generation" "$leader_id" "$step" "$ckpt_name" || return 1
    printf -v quoted_record '%q' "$WATCHDOG_PEER_PROPOSAL_RECORD"
    printf -v quoted_expected '%q' "$expected"
    for peer in $(peer_hosts); do
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
            "watchdog_checkpoint_proposal_readback=1; record=${quoted_record}; expected=${quoted_expected}; [ -f \"\${record}\" ] && [ ! -L \"\${record}\" ] && [ \"\$(cat \"\${record}\")\" = \"\${expected}\" ]" \
            >/dev/null 2>&1 || return 1
    done
}

stop_peers_after_consensus() {
    local generation="$1" leader_id="$2" step="$3" ckpt_name="$4" peer pattern
    local expected quoted_pattern quoted_record quoted_expected

    expected="$(canonical_consensus_record "$generation" "$leader_id" "$step" "$ckpt_name")" \
        || return 1
    pattern="[t]rain_enactive.py.*${WATCHDOG_PEER_OUTPUT_DIR##*/}|[a]ccelerate launch.*${WATCHDOG_PEER_OUTPUT_DIR##*/}"
    printf -v quoted_pattern '%q' "$pattern"
    printf -v quoted_record '%q' "$WATCHDOG_PEER_PROPOSAL_RECORD"
    printf -v quoted_expected '%q' "$expected"
    for peer in $(peer_hosts); do
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
            "set -eu; watchdog_checkpoint_consensus_stop=1; record=${quoted_record}; expected=${quoted_expected}; [ -f \"\${record}\" ] && [ ! -L \"\${record}\" ] && [ \"\$(cat \"\${record}\")\" = \"\${expected}\" ]; pids=\$(pgrep -f ${quoted_pattern} || true); if [ -n \"\${pids}\" ]; then kill -TERM \${pids}; fi" \
            >/dev/null 2>&1 || return 1
    done
}

publish_local_commit() {
    local generation="$1" leader_id="$2" step="$3" ckpt_name="$4"
    local expected existing old_generation old_leader old_step old_ckpt extra tmp

    expected="$(canonical_consensus_record "$generation" "$leader_id" "$step" "$ckpt_name")" \
        || return 1
    local_consensus_record_matches "$WATCHDOG_PROPOSAL_RECORD" \
        "$generation" "$leader_id" "$step" "$ckpt_name" || return 1
    if [ -e "$WATCHDOG_COMMIT_RECORD" ] || [ -L "$WATCHDOG_COMMIT_RECORD" ]; then
        existing="$(read_local_consensus_record "$WATCHDOG_COMMIT_RECORD")" || return 1
        if [ "$existing" = "$expected" ]; then
            return 0
        fi
        IFS=' ' read -r old_generation old_leader old_step old_ckpt extra <<< "$existing"
        (( 10#$old_step < 10#$step )) || return 1
    fi
    tmp="${WATCHDOG_COMMIT_RECORD}.tmp.$$"
    printf '%s\n' "$expected" > "$tmp" || return 1
    mv "$tmp" "$WATCHDOG_COMMIT_RECORD"
}

publish_cluster_commit() {
    local generation="$1" leader_id="$2" step="$3" ckpt_name="$4" peer
    local expected quoted_proposal quoted_commit quoted_expected quoted_step

    expected="$(canonical_consensus_record "$generation" "$leader_id" "$step" "$ckpt_name")" \
        || return 1
    publish_local_commit "$generation" "$leader_id" "$step" "$ckpt_name" || return 1
    printf -v quoted_proposal '%q' "$WATCHDOG_PEER_PROPOSAL_RECORD"
    printf -v quoted_commit '%q' "$WATCHDOG_PEER_COMMIT_RECORD"
    printf -v quoted_expected '%q' "$expected"
    printf -v quoted_step '%q' "$step"
    for peer in $(peer_hosts); do
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
            "set -eu; watchdog_checkpoint_commit_publish=1; proposal=${quoted_proposal}; commit=${quoted_commit}; expected=${quoted_expected}; step=${quoted_step}; mkdir -p \"\$(dirname \"\${commit}\")\"; lock=\"\${proposal}.lock\"; mkdir \"\${lock}\" || exit 71; trap 'rmdir \"\${lock}\"' EXIT; [ -f \"\${proposal}\" ] && [ ! -L \"\${proposal}\" ] && [ \"\$(cat \"\${proposal}\")\" = \"\${expected}\" ] || exit 72; if [ -e \"\${commit}\" ] || [ -L \"\${commit}\" ]; then [ -f \"\${commit}\" ] && [ ! -L \"\${commit}\" ] || exit 73; existing=\$(cat \"\${commit}\"); if [ \"\${existing}\" = \"\${expected}\" ]; then exit 0; fi; read -r old_generation old_leader old_step old_ckpt extra <<EOF
\${existing}
EOF
case \"\${old_step}\" in ''|*[!0-9]*) exit 74 ;; esac; if [ \"\${old_step}\" != 0 ] && [ \"\${old_step#0}\" != \"\${old_step}\" ]; then exit 74; fi; [ -z \"\${extra:-}\" ] && [ \"\${old_ckpt}\" = checkpoint-\${old_step} ] && [ \"\${old_step}\" -lt \"\${step}\" ] || exit 75; fi; tmp=\"\${commit}.tmp.\$\$\"; printf '%s\\n' \"\${expected}\" > \"\${tmp}\"; mv \"\${tmp}\" \"\${commit}\"" \
            >/dev/null 2>&1 || return 1
    done
}

cluster_commit_matches() {
    local generation="$1" leader_id="$2" step="$3" ckpt_name="$4" peer
    local expected quoted_proposal quoted_commit quoted_expected

    expected="$(canonical_consensus_record "$generation" "$leader_id" "$step" "$ckpt_name")" \
        || return 1
    local_consensus_record_matches "$WATCHDOG_COMMIT_RECORD" \
        "$generation" "$leader_id" "$step" "$ckpt_name" || return 1
    cluster_proposal_matches "$generation" "$leader_id" "$step" "$ckpt_name" || return 1
    printf -v quoted_proposal '%q' "$WATCHDOG_PEER_PROPOSAL_RECORD"
    printf -v quoted_commit '%q' "$WATCHDOG_PEER_COMMIT_RECORD"
    printf -v quoted_expected '%q' "$expected"
    for peer in $(peer_hosts); do
        ssh -o BatchMode=yes -o ConnectTimeout=5 "$peer" \
            "watchdog_checkpoint_commit_readback=1; proposal=${quoted_proposal}; commit=${quoted_commit}; expected=${quoted_expected}; [ -f \"\${proposal}\" ] && [ ! -L \"\${proposal}\" ] && [ \"\$(cat \"\${proposal}\")\" = \"\${expected}\" ] && [ -f \"\${commit}\" ] && [ ! -L \"\${commit}\" ] && [ \"\$(cat \"\${commit}\")\" = \"\${expected}\" ]" \
            >/dev/null 2>&1 || return 1
    done
}

# Before a coordinated resume, make the chosen checkpoint usable on every node.
# FSDP SHARDED_STATE_DICT gathers and broadcasts a DCP shard union.  DeepSpeed
# ZeRO node-local checkpoints keep per-node optimizer shards and are not merged.
sync_checkpoint_with_peers() {
    local ckpt_name="$1" peer peer_ckpt subdir local_state peer_state
    local step expected_tag local_ckpt local_subdir peer_subdir difference line extra_name
    local cluster_layout="" trainer_fingerprint=""
    local -a peers=()
    [ "$WATCHDOG_COORDINATE_RESTART" = "true" ] || return 0
    [ -n "$WATCHDOG_PEER_HOSTS" ] || return 0
    [ -n "$ckpt_name" ] || return 0
    step="$(checkpoint_name_step "$ckpt_name")" || {
        log "Refusing non-canonical checkpoint name during synchronization: ${ckpt_name}"
        return 1
    }
    expected_tag="global_step${step}"
    local_ckpt="${OUTPUT_DIR}/${ckpt_name}"
    [ -d "$local_ckpt" ] && [ ! -L "$local_ckpt" ] || return 1
    trainer_fingerprint="$(local_trainer_state_fingerprint "$local_ckpt" "$step")" \
        || return 1

    local_state="$(local_checkpoint_layout_state "$local_ckpt" "$step")" || return 1
    [ "$local_state" != "missing" ] || return 1
    cluster_layout="$local_state"
    for peer in $(peer_hosts); do
        peer_ckpt="${WATCHDOG_PEER_OUTPUT_DIR}/${ckpt_name}"
        peer_state="$(peer_checkpoint_layout_state "$peer" "$peer_ckpt" "$step")" \
            || return 1
        if [ "$peer_state" = "missing" ] || [ "$peer_state" != "$cluster_layout" ]; then
            log "Refusing mixed or missing checkpoint layout: local=${cluster_layout}, ${peer}=${peer_state}."
            return 1
        fi
        peers+=("$peer")
    done

    # The leader's validated root is authoritative.  Before changing either
    # side, reject same-name divergence and every peer-only root artifact except
    # explicitly rank-local RNG state.  A peer may be missing leader files;
    # those are filled during broadcast.
    for peer in "${peers[@]}"; do
        peer_ckpt="${WATCHDOG_PEER_OUTPUT_DIR}/${ckpt_name}"
        if ! difference="$(rsync -rnic --delete --exclude='*/' "${local_ckpt}/" "${peer}:${peer_ckpt}/")"; then
            log "Failed to inventory checkpoint root artifacts on ${peer}."
            return 1
        fi
        while IFS= read -r line; do
            [ -n "$line" ] || continue
            case "$line" in
                '>f+++++++++ '*|'<f+++++++++ '*)
                    # The peer is missing one authoritative leader artifact.
                    ;;
                \*deleting*)
                    extra_name="${line##* }"
                    [[ "$extra_name" =~ ^rng_state_[0-9]+\.pth$ ]] || {
                        log "Peer ${peer} has an unexpected root artifact: ${extra_name}."
                        return 1
                    }
                    ;;
                *' trainer_state.json')
                    peer_trainer_state_matches \
                        "$peer" "$peer_ckpt" "$step" "$trainer_fingerprint" || {
                        log "Peer ${peer} has incompatible resume state in trainer_state.json."
                        return 1
                    }
                    ;;
                *)
                    log "Checkpoint root inventory differs on ${peer}: ${line}"
                    return 1
                    ;;
            esac
        done <<< "$difference"
    done
    # Gather only proven rank-local root state.  Arbitrary peer root files are
    # never absorbed into the leader contract.
    for peer in "${peers[@]}"; do
        peer_ckpt="${WATCHDOG_PEER_OUTPUT_DIR}/${ckpt_name}"
        rsync -a --ignore-existing --include='rng_state_[0-9]*.pth' --exclude='*' \
            "${peer}:${peer_ckpt}/" "${local_ckpt}/" || {
            log "Failed to gather rank-local RNG state from ${peer}."
            return 1
        }
    done
    # Broadcast the authoritative root plus the gathered rank-local RNG union,
    # then require byte-identical file sets on every node.
    for peer in "${peers[@]}"; do
        peer_ckpt="${WATCHDOG_PEER_OUTPUT_DIR}/${ckpt_name}"
        rsync -ac --exclude='*/' "${local_ckpt}/" "${peer}:${peer_ckpt}/" || {
            log "Failed to broadcast checkpoint root artifacts to ${peer}."
            return 1
        }
    done
    for peer in "${peers[@]}"; do
        peer_ckpt="${WATCHDOG_PEER_OUTPUT_DIR}/${ckpt_name}"
        if ! difference="$(rsync -rnic --delete --exclude='*/' "${local_ckpt}/" "${peer}:${peer_ckpt}/")"; then
            log "Failed to verify checkpoint root artifacts on ${peer}."
            return 1
        fi
        if [ -n "$difference" ]; then
            log "Checkpoint root artifacts differ on ${peer}; refusing coordinated resume."
            return 1
        fi
    done

    if [ "$cluster_layout" = "fsdp" ]; then
        for subdir in pytorch_model_fsdp_0 optimizer_0; do
            local_subdir="${local_ckpt}/${subdir}"
            [ -d "$local_subdir" ] && [ ! -L "$local_subdir" ] || return 1
            # Gather the complete DCP shard union from all nodes first.
            for peer in "${peers[@]}"; do
                peer_ckpt="${WATCHDOG_PEER_OUTPUT_DIR}/${ckpt_name}"
                peer_subdir="${peer_ckpt}/${subdir}"
                rsync -a --ignore-existing "${peer}:${peer_subdir}/" "${local_subdir}/" || {
                    log "Failed to gather ${subdir} from ${peer}."
                    return 1
                }
            done
            # Only after every gather succeeds may the union be broadcast.
            for peer in "${peers[@]}"; do
                peer_ckpt="${WATCHDOG_PEER_OUTPUT_DIR}/${ckpt_name}"
                peer_subdir="${peer_ckpt}/${subdir}"
                rsync -a --ignore-existing "${local_subdir}/" "${peer}:${peer_subdir}/" || {
                    log "Failed to broadcast ${subdir} to ${peer}."
                    return 1
                }
            done
            for peer in "${peers[@]}"; do
                peer_ckpt="${WATCHDOG_PEER_OUTPUT_DIR}/${ckpt_name}"
                peer_subdir="${peer_ckpt}/${subdir}"
                if ! difference="$(rsync -rnic --delete "${local_subdir}/" "${peer}:${peer_subdir}/")"; then
                    log "Failed to verify ${subdir} on ${peer}."
                    return 1
                fi
                if [ -n "$difference" ]; then
                    log "${subdir} differs on ${peer}; refusing coordinated resume."
                    return 1
                fi
            done
        done
    elif [ "$cluster_layout" = "deepspeed" ]; then
        # DeepSpeed ZeRO node-local output intentionally differs by node. Each
        # peer ACK already validated its own tag; do not gather or broadcast a
        # synthetic cross-node union that DeepSpeed itself will not load.
        local_subdir="${local_ckpt}/${expected_tag}"
        validate_local_deepspeed_union "$local_subdir" || return 1
    fi
}

prepare_checkpoint_for_resume() {
    local ckpt_name="$1" peer

    [ -n "$ckpt_name" ] || return 0
    sync_checkpoint_with_peers "$ckpt_name" || return 1
    if checkpoint_complete "$ckpt_name"; then
        if [ "$WATCHDOG_COORDINATE_RESTART" = "true" ]; then
            for peer in $(peer_hosts); do
                peer_checkpoint_complete "$peer" "$ckpt_name" || return 1
            done
        fi
        return 0
    fi
    if checkpoint_node_local_deepspeed_ready "$ckpt_name"; then
        for peer in $(peer_hosts); do
            peer_checkpoint_complete "$peer" "$ckpt_name" || return 1
        done
        return 0
    fi
    return 1
}

is_finished() {
    [ -f "$WATCHDOG_TRAINING_COMPLETE_RECORD" ] || return 1
    (
        cd "$PROJECT_ROOT" \
            && "$WATCHDOG_PYTHON_BIN" -m enactive.core.checkpoint.training_lifecycle \
                training-complete "$OUTPUT_DIR"
    ) >/dev/null 2>&1
}

is_training_running() {
    pgrep -af "accelerate launch|train_enactive.py" 2>/dev/null \
        | grep -F -- "${OUTPUT_DIR}" >/dev/null 2>&1
}

fatal_error_seen() {
    tmux capture-pane -pt "$TARGET" -S -3000 2>/dev/null \
        | grep -E -q -- "$WATCHDOG_FATAL_PATTERN"
}

declare -a restart_timestamps=()

load_restart_timestamps() {
    local timestamp

    [ -f "$WATCHDOG_RESTART_HISTORY" ] || return 0
    while IFS= read -r timestamp; do
        case "$timestamp" in
            ''|*[!0-9]*) continue ;;
        esac
        restart_timestamps+=("$timestamp")
    done < "$WATCHDOG_RESTART_HISTORY"
}

persist_restart_timestamps() {
    local timestamp
    local tmp="${WATCHDOG_RESTART_HISTORY}.tmp.$$"

    mkdir -p "$(dirname "$WATCHDOG_RESTART_HISTORY")"
    : > "$tmp"
    for timestamp in "${restart_timestamps[@]}"; do
        printf '%s\n' "$timestamp" >> "$tmp"
    done
    mv "$tmp" "$WATCHDOG_RESTART_HISTORY"
}

mark_training_observed() {
    mkdir -p "$(dirname "$WATCHDOG_STARTED_MARKER")"
    if [ ! -f "$WATCHDOG_STARTED_MARKER" ]; then
        : > "$WATCHDOG_STARTED_MARKER"
    fi
    training_observed="true"
}

mark_checkpoint_observed() {
    mkdir -p "$(dirname "$WATCHDOG_CHECKPOINT_OBSERVED_MARKER")"
    if [ ! -f "$WATCHDOG_CHECKPOINT_OBSERVED_MARKER" ]; then
        : > "$WATCHDOG_CHECKPOINT_OBSERVED_MARKER"
    fi
    checkpoint_observed="true"
}

load_scratch_restart_count() {
    local stored_count

    scratch_restart_count=0
    [ -f "$WATCHDOG_SCRATCH_RESTART_COUNT_FILE" ] || return 0

    stored_count="$(head -n 1 "$WATCHDOG_SCRATCH_RESTART_COUNT_FILE" 2>/dev/null || true)"
    case "$stored_count" in
        ''|*[!0-9]*)
            scratch_restart_count=2147483647
            log "Invalid scratch restart count in ${WATCHDOG_SCRATCH_RESTART_COUNT_FILE}; failing closed."
            ;;
        *) scratch_restart_count="$stored_count" ;;
    esac
}

record_scratch_restart() {
    local tmp="${WATCHDOG_SCRATCH_RESTART_COUNT_FILE}.tmp.$$"

    scratch_restart_count=$((scratch_restart_count + 1))
    mkdir -p "$(dirname "$WATCHDOG_SCRATCH_RESTART_COUNT_FILE")"
    printf '%s\n' "$scratch_restart_count" > "$tmp"
    mv "$tmp" "$WATCHDOG_SCRATCH_RESTART_COUNT_FILE"
}

scratch_restart_limit_reached() {
    (( WATCHDOG_MAX_SCRATCH_RESTARTS >= 0 )) || return 1
    (( scratch_restart_count >= WATCHDOG_MAX_SCRATCH_RESTARTS ))
}

prune_restart_timestamps() {
    local now="$1"
    local timestamp
    local -a kept=()

    for timestamp in "${restart_timestamps[@]}"; do
        if (( now - timestamp < WATCHDOG_RESTART_WINDOW_SECONDS )); then
            kept+=("$timestamp")
        fi
    done
    restart_timestamps=("${kept[@]}")
    persist_restart_timestamps
}

restart_limit_reached() {
    local now="$1"

    (( WATCHDOG_MAX_RESTARTS_IN_WINDOW > 0 )) || return 1
    prune_restart_timestamps "$now"
    (( ${#restart_timestamps[@]} >= WATCHDOG_MAX_RESTARTS_IN_WINDOW ))
}

record_restart_and_backoff() {
    local now="$1"
    local attempt backoff

    restart_timestamps+=("$now")
    persist_restart_timestamps
    attempt="${#restart_timestamps[@]}"
    backoff="$WATCHDOG_RESTART_BACKOFF_SECONDS"
    while (( attempt > 1 && backoff < WATCHDOG_RESTART_BACKOFF_MAX_SECONDS )); do
        backoff=$((backoff * 2))
        attempt=$((attempt - 1))
    done
    if (( backoff > WATCHDOG_RESTART_BACKOFF_MAX_SECONDS )); then
        backoff="$WATCHDOG_RESTART_BACKOFF_MAX_SECONDS"
    fi
    restart_backoff_result="$backoff"
}

pending_wandb_key_file=""

discard_pending_wandb_key() {
    if [ -n "$pending_wandb_key_file" ]; then
        rm -f -- "$pending_wandb_key_file"
        pending_wandb_key_file=""
    fi
}

send_resume_command() {
    local ckpt_name="$1"
    local resume_arg=""
    local env_prefix=""
    local command launch_command var
    local -a launch=(bash "$TRAIN_SCRIPT")

    if [ -n "$ckpt_name" ]; then
        local resume_path="${OUTPUT_DIR}/${ckpt_name}"
        case "$ckpt_name" in
            */*) resume_path="$ckpt_name" ;;
        esac
        printf -v resume_arg 'INIT_CHECKPOINT= RESUME_CHECKPOINT=%q' "$resume_path"
        log "Resume checkpoint: ${resume_path}"
    else
        if [ -z "${INIT_CHECKPOINT:-}" ]; then
            log "No resumable checkpoint or INIT_CHECKPOINT available."
            exit 1
        fi
        printf -v resume_arg 'RESUME_CHECKPOINT= INIT_CHECKPOINT=%q' "$INIT_CHECKPOINT"
        log "Starting from initial weights: ${INIT_CHECKPOINT}"
    fi

    # Avoid sending Ctrl-C to the tmux pane on the first launch. On some panes
    # that leaves the terminal at a fresh prompt but drops the following
    # send-keys command.
    if is_training_running; then
        tmux send-keys -t "$TARGET" C-c 2>/dev/null || true
        sleep 2
    fi
    if [ -n "${WANDB_API_KEY:-}" ]; then
        discard_pending_wandb_key
        pending_wandb_key_file="$(mktemp -t enactive-watchdog-key.XXXXXXXX)" || return 1
        if [[ "$pending_wandb_key_file" != /* ]]; then
            pending_wandb_key_file="$PWD/$pending_wandb_key_file"
        fi
        printf '%s\0' "$WANDB_API_KEY" > "$pending_wandb_key_file" || return 1
        launch=(bash -c '
            IFS= read -r -d "" WANDB_API_KEY < "$1" || exit 1
            rm -f -- "$1" || exit 1
            export WANDB_API_KEY
            exec bash "$2"
        ' watchdog-launch "$pending_wandb_key_file" "$TRAIN_SCRIPT")
    fi
    for var in \
        CUDA_HOME \
        CUDA_VISIBLE_DEVICES \
        PATH \
        LD_LIBRARY_PATH \
        XDG_CACHE_HOME \
        TRITON_CACHE_DIR \
        HF_HOME \
        TORCH_HOME \
        WANDB_DIR \
        WANDB_MODE \
        WANDB_SILENT \
        WANDB_CONSOLE \
        WANDB__SERVICE_WAIT \
        WANDB_INIT_TIMEOUT \
        TOKENIZERS_PARALLELISM \
        PYTHONUNBUFFERED \
        NO_ALBUMENTATIONS_UPDATE \
        PYTORCH_CUDA_ALLOC_CONF \
        ENACTIVE_VALIDATE_DDP_CHECKPOINT \
        ENACTIVE_VALIDATE_DDP_EVERY_STEPS \
        ENACTIVE_DDP_CHECKSUM_DETAIL_TOPK \
        WATCHDOG_REQUIRE_CONSISTENT_CHECKPOINT \
        WATCHDOG_CONSISTENCY_MARKER \
        ENACTIVE_DDP_STATIC_GRAPH \
        ENACTIVE_PROFILE \
        ENACTIVE_PROFILE_INTERVAL \
        ENACTIVE_EMIT_DISCRETE_ACTION_TARGET \
        ENACTIVE_DISCRETE_ACTION_FORWARD_THRESHOLD_M \
        ENACTIVE_DISCRETE_ACTION_TURN_THRESHOLD_DEG \
        ENACTIVE_DISCRETE_ACTION_POSITIVE_YAW_ACTION \
        ENACTIVE_BATCH_MEMORY_BUDGET_POLICY \
        ENACTIVE_BATCH_MEMORY_BUDGET_MAX_COST \
        ENACTIVE_BATCH_MEMORY_BUDGET_MAX_PADDED_INPUT_TOKENS \
        ENACTIVE_BATCH_MEMORY_BUDGET_MIN_SAMPLES \
        ENACTIVE_BATCH_MEMORY_BUDGET_MIN_ACTION_SAMPLES \
        ENACTIVE_BATCH_MEMORY_BUDGET_ALLOW_ACTION_DROP \
        ENACTIVE_BATCH_MEMORY_BUDGET_DUMP_DIR \
        ENACTIVE_BATCH_MEMORY_BUDGET_DUMP_DECODED_CHARS \
        ENACTIVE_LONG_SAMPLE_POLICY \
        ENACTIVE_LONG_SAMPLE_DUMP_DIR \
        ENACTIVE_DUMP_FORWARD_ERROR_BATCH \
        ENACTIVE_SYNC_ACTION_TOKENIZER_CONFIG \
        ENACTIVE_NORM_STATS_CACHE_DIR \
        ENACTIVE_NORM_STATS_WORKERS \
        ENACTIVE_NORM_STATS_MAX_STEPS \
        ENACTIVE_NCCL_TRANSPORT \
        NUM_NODES \
        NODE_RANK \
        NUM_GPUS_PER_NODE \
        NUM_GPUS \
        MAIN_NODE_IP \
        MASTER_PORT \
        MAIN_NODE_PORT \
        NCCL_SOCKET_IFNAME \
        GLOO_SOCKET_IFNAME \
        NCCL_DEBUG \
        NCCL_DEBUG_SUBSYS \
        NCCL_IB_HCA \
        NCCL_IB_DISABLE \
        NCCL_NET_GDR_LEVEL \
        NCCL_NET_GDR_READ \
        NCCL_PXN_DISABLE \
        NCCL_IB_QPS_PER_CONNECTION \
        NCCL_IB_SPLIT_DATA_ON_QPS \
        NCCL_IB_PCI_RELAXED_ORDERING \
        NCCL_IB_ADAPTIVE_ROUTING \
        NCCL_IB_AR_THRESHOLD \
        NCCL_IB_TC \
        NCCL_IB_SL \
        NCCL_IB_TIMEOUT \
        NCCL_IB_RETRY_CNT \
        NCCL_IB_ECE_ENABLE \
        NCCL_DMABUF_ENABLE \
        NCCL_MIN_NCHANNELS \
        NCCL_MAX_NCHANNELS \
        NCCL_NCHANNELS_PER_NET_PEER \
        NCCL_BUFFSIZE \
        NCCL_NET_SHARED_BUFFERS \
        NCCL_NET_SHARED_COMMS \
        NCCL_NET_FORCE_FLUSH \
        NCCL_NET_MERGE_LEVEL \
        NCCL_NET_FORCE_MERGE \
        NCCL_P2P_PXN_LEVEL \
        NCCL_P2P_LEVEL \
        NCCL_P2P_DISABLE \
        NCCL_SHM_DISABLE \
        NCCL_CROSS_NIC \
        NCCL_IB_MERGE_NICS \
        NCCL_COLLNET_ENABLE \
        NCCL_PAT_ENABLE \
        NCCL_NVLS_ENABLE \
        NCCL_GRAPH_MIXING_SUPPORT \
        NCCL_ALGO \
        NCCL_PROTO \
        TORCH_NCCL_ASYNC_ERROR_HANDLING \
        TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC \
        DEEPSPEED_TIMEOUT \
        BATCH_SIZE \
        GRADIENT_ACCUMULATION \
        ACCELERATE_CONFIG \
        IGNORE_DATA_SKIP \
        WANDB_PROJECT \
        WANDB_NAME
    do
        if [ -n "${!var-}" ]; then
            printf -v env_prefix '%s%s=%q ' "$env_prefix" "$var" "${!var}"
        fi
    done
    printf -v launch_command '%q ' "${launch[@]}"
    printf -v command \
        'cd %q && %sOUTPUT_DIR=%q %s MODEL_CONFIG_FILE=%q TRAIN_RUNTIME_CONFIG_FILE=%q DATASET_CONFIG_FILE=%q %s' \
        "$PROJECT_ROOT" \
        "$env_prefix" \
        "$OUTPUT_DIR" \
        "$resume_arg" \
        "$MODEL_CONFIG_FILE" \
        "$TRAIN_RUNTIME_CONFIG_FILE" \
        "$DATASET_CONFIG_FILE" \
        "${launch_command% }"
    tmux send-keys -t "$TARGET" "$command" Enter
}

if ! command -v tmux >/dev/null 2>&1; then
    echo "tmux not found" >&2
    exit 1
fi

validate_scratch_restart_limit
validate_coordination_identity
resolve_python_bin
acquire_watchdog_lock

if ! tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
    TARGET="$(tmux new-session -d -P -F '#{session_name}:#{window_index}' -s "$TMUX_SESSION" -n "$TMUX_WINDOW_NAME")"
elif ! tmux list-panes -t "$TARGET" >/dev/null 2>&1; then
    TARGET="$(tmux new-window -d -P -F '#{session_name}:#{window_index}' -t "${TMUX_SESSION}:" -n "$TMUX_WINDOW_NAME")"
fi

trap 'status=$?; discard_pending_wandb_key; log "Watchdog exiting with status ${status}"; exit ${status}' EXIT

log "Watchdog started"
log "Target tmux: ${TARGET}"
log "Output dir: ${OUTPUT_DIR}"
log "Check interval: ${CHECK_INTERVAL}s"
log "Restart enabled: ${WATCHDOG_RESTART_ENABLED}"
log "Coordinate restart: ${WATCHDOG_COORDINATE_RESTART}"
log "Require consistent checkpoint: ${WATCHDOG_REQUIRE_CONSISTENT_CHECKPOINT}"
log "Stop on fatal: ${WATCHDOG_STOP_ON_FATAL}"
log "Scratch restart limit before first checkpoint: ${WATCHDOG_MAX_SCRATCH_RESTARTS}"
log "Restart limit: ${WATCHDOG_MAX_RESTARTS_IN_WINDOW} per ${WATCHDOG_RESTART_WINDOW_SECONDS}s"
if [ -n "$WATCHDOG_PEER_HOSTS" ]; then
    log "Peer hosts: ${WATCHDOG_PEER_HOSTS}"
fi

load_restart_timestamps
load_scratch_restart_count
training_observed="false"
if [ -f "$WATCHDOG_STARTED_MARKER" ]; then
    training_observed="true"
fi
checkpoint_observed="false"
if [ -f "$WATCHDOG_CHECKPOINT_OBSERVED_MARKER" ]; then
    checkpoint_observed="true"
fi
peer_missing_checks=0
while true; do
    peer_failure_detected="false"
    if is_training_running; then
        mark_training_observed
        if ! bool_enabled "$checkpoint_observed" && has_published_checkpoint_record; then
            mark_checkpoint_observed
        fi
        if is_coordination_leader && ! cluster_peers_training_running; then
            peer_missing_checks=$((peer_missing_checks + 1))
            if (( peer_missing_checks < WATCHDOG_PEER_MISSING_THRESHOLD )); then
                log "A peer training process is missing (${peer_missing_checks}/${WATCHDOG_PEER_MISSING_THRESHOLD}); confirming before coordinated restart."
                sleep "$CHECK_INTERVAL"
                continue
            fi
            log "A peer training process is missing on ${WATCHDOG_PEER_HOSTS}; starting coordinated checkpoint recovery."
            peer_failure_detected="true"
        else
            peer_missing_checks=0
            log "Training process is running."
            sleep "$CHECK_INTERVAL"
            continue
        fi
    fi

    if [ "$peer_failure_detected" != "true" ]; then
        if is_finished; then
            log "Validated training_complete.json; training is complete. Watchdog exits."
            exit 0
        elif cluster_training_complete; then
            log "A peer has a strictly validated training_complete.json; cluster training is complete. Watchdog exits."
            exit 0
        elif [ -f "$WATCHDOG_TRAINING_COMPLETE_RECORD" ]; then
            log "Training completion record exists but failed policy/state validation; refusing to restart."
            exit 6
        fi

        if bool_enabled "$WATCHDOG_STOP_ON_FATAL" && fatal_error_seen; then
            log "Fatal training error detected in ${TARGET}; not restarting automatically."
            exit 2
        fi
    fi

    if [ "$WATCHDOG_RESTART_ENABLED" != "true" ]; then
        log "Training process is not running; restart disabled on this node."
        sleep "$CHECK_INTERVAL"
        continue
    fi

    coordinate_peers="true"
    marker_pending="false"
    consensus_confirmed="false"
    selection_done="false"
    ckpt=""
    consensus_generation=""
    consensus_leader=""
    consensus_step=""
    if [ "$WATCHDOG_COORDINATE_RESTART" = "true" ] && [ -n "$WATCHDOG_PEER_HOSTS" ]; then
        if [ -f "$WATCHDOG_RESTART_MARKER" ]; then
            marker_record="$(marker_consensus_record || true)"
            IFS=' ' read -r consensus_generation consensus_leader consensus_step ckpt marker_extra \
                <<< "$marker_record"
            if [ -n "${marker_extra:-}" ] || [ -z "$ckpt" ] \
                || ! cluster_commit_matches "$consensus_generation" "$consensus_leader" \
                    "$consensus_step" "$ckpt"; then
                log "Leader restart marker has no matching all-node commit; waiting."
                sleep "$CHECK_INTERVAL"
                continue
            fi
            log "Using leader-committed resume checkpoint: ${ckpt}"
            coordinate_peers="false"
            marker_pending="true"
            selection_done="true"
        elif is_coordination_leader; then
            ckpt="$(cluster_consensus_checkpoint || true)"
            if [ -n "$ckpt" ]; then
                consensus_step="$(checkpoint_name_step "$ckpt")" || {
                    sleep "$CHECK_INTERVAL"
                    continue
                }
                consensus_identity="$(consensus_identity_for_checkpoint "$ckpt")" || {
                    sleep "$CHECK_INTERVAL"
                    continue
                }
                IFS=' ' read -r consensus_generation consensus_leader identity_extra \
                    <<< "$consensus_identity"
                if [ -n "${identity_extra:-}" ] || [ -z "$consensus_generation" ] \
                    || [ -z "$consensus_leader" ]; then
                    sleep "$CHECK_INTERVAL"
                    continue
                fi
                if ! publish_cluster_proposal "$consensus_generation" "$consensus_leader" \
                    "$consensus_step" "$ckpt" \
                    || ! cluster_proposal_matches "$consensus_generation" "$consensus_leader" \
                        "$consensus_step" "$ckpt"; then
                    log "Checkpoint proposal ACKs could not be published and read back on every node."
                    sleep "$CHECK_INTERVAL"
                    continue
                fi
                if ! stop_peers_after_consensus "$consensus_generation" "$consensus_leader" \
                    "$consensus_step" "$ckpt"; then
                    log "Checkpoint proposal was committed, but peer training could not be stopped."
                    sleep "$CHECK_INTERVAL"
                    continue
                fi
                log "All peers ACKed highest synchronized checkpoint: ${ckpt}"
                consensus_confirmed="true"
                selection_done="true"
                WATCHDOG_INITIAL_RESUME_CHECKPOINT=""
            elif has_any_checkpoint_directory || bool_enabled "$checkpoint_observed"; then
                log "No checkpoint step has proposal ACKs from every peer; leader waits."
                sleep "$CHECK_INTERVAL"
                continue
            fi
        elif has_any_checkpoint_directory || bool_enabled "$checkpoint_observed"; then
            log "Non-leader rank waits for the leader's committed checkpoint."
            sleep "$CHECK_INTERVAL"
            continue
        fi
    fi

    if [ "$selection_done" = "true" ]; then
        :
    elif [ -n "$WATCHDOG_INITIAL_RESUME_CHECKPOINT" ]; then
        requested_ckpt="$(resolve_checkpoint_name "$WATCHDOG_INITIAL_RESUME_CHECKPOINT" || true)"
        if [ -z "$requested_ckpt" ]; then
            if [ "$WATCHDOG_COORDINATE_RESTART" = "true" ] && [ -n "$WATCHDOG_PEER_HOSTS" ] && has_any_checkpoint_directory; then
                log "Requested initial checkpoint is incomplete locally; waiting for coordinated synchronization."
                sleep "$CHECK_INTERVAL"
                continue
            fi
            log "Requested initial resume checkpoint is not a complete policy checkpoint: ${WATCHDOG_INITIAL_RESUME_CHECKPOINT}"
            exit 1
        fi
        ckpt="$(latest_checkpoint || true)"
        if [ -n "$ckpt" ]; then
            if [ "$requested_ckpt" != "$ckpt" ]; then
                log "A newer complete checkpoint supersedes requested initial resume ${requested_ckpt}: ${ckpt}"
            else
                log "Using requested initial resume checkpoint: ${ckpt}"
            fi
        elif [ "$WATCHDOG_COORDINATE_RESTART" = "true" ]; then
            log "Requested initial checkpoint is not complete on every peer yet; waiting for a common checkpoint."
            sleep "$CHECK_INTERVAL"
            continue
        else
            ckpt="$requested_ckpt"
            log "Using requested initial resume checkpoint: ${ckpt}"
        fi
        WATCHDOG_INITIAL_RESUME_CHECKPOINT=""
        coordinate_peers="false"
    elif [ -f "$WATCHDOG_RESTART_MARKER" ]; then
        ckpt="$(marker_checkpoint || true)"
        if [ -z "$ckpt" ]; then
            log "Requested coordinated resume checkpoint is not complete: $(cat "$WATCHDOG_RESTART_MARKER" 2>/dev/null || true)"
            sleep "$CHECK_INTERVAL"
            continue
        fi
        log "Using coordinated resume checkpoint: ${ckpt}"
        marker_pending="true"
        coordinate_peers="false"
    else
        ckpt="$(latest_checkpoint || true)"
    fi
    if [ -n "$ckpt" ]; then
        mark_checkpoint_observed
    elif has_complete_local_checkpoint; then
        mark_checkpoint_observed
        log "A complete checkpoint exists locally, but no common coordinated checkpoint is ready; waiting."
        sleep "$CHECK_INTERVAL"
        continue
    elif has_any_checkpoint_directory; then
        if [ "$WATCHDOG_COORDINATE_RESTART" = "true" ] && [ -n "$WATCHDOG_PEER_HOSTS" ]; then
            log "Checkpoint directories exist but are not complete locally; waiting for coordinated synchronization."
            sleep "$CHECK_INTERVAL"
            continue
        fi
        log "Checkpoint directories exist, but none passes the policy manifest/state contract; refusing to restart from scratch."
        exit 4
    elif bool_enabled "$checkpoint_observed"; then
        log "A complete checkpoint was observed previously, but none is currently available; refusing to restart from scratch."
        exit 4
    elif bool_enabled "$training_observed"; then
        if scratch_restart_limit_reached; then
            log "Scratch restart limit reached (${WATCHDOG_MAX_SCRATCH_RESTARTS} before the first checkpoint); circuit breaker opens."
            exit 4
        fi
        record_scratch_restart
        log "No complete checkpoint yet; using automatic scratch retry ${scratch_restart_count}/${WATCHDOG_MAX_SCRATCH_RESTARTS}."
    fi
    if ! prepare_checkpoint_for_resume "$ckpt"; then
        log "Checkpoint ${ckpt} is not complete on every node after synchronization; waiting."
        sleep "$CHECK_INTERVAL"
        continue
    fi
    if [ -n "$ckpt" ] && [ "$WATCHDOG_COORDINATE_RESTART" = "true" ] && [ -n "$WATCHDOG_PEER_HOSTS" ]; then
        if [ "$consensus_confirmed" = "true" ]; then
            if ! publish_cluster_commit "$consensus_generation" "$consensus_leader" \
                "$consensus_step" "$ckpt"; then
                log "Failed to publish the all-node checkpoint commit; no restart is allowed."
                sleep "$CHECK_INTERVAL"
                continue
            fi
        fi
        if ! cluster_commit_matches "$consensus_generation" "$consensus_leader" \
            "$consensus_step" "$ckpt"; then
            log "Checkpoint commit readback differs across nodes; no restart is allowed."
            sleep "$CHECK_INTERVAL"
            continue
        fi
    fi
    restart_backoff="$STARTUP_WAIT"
    if bool_enabled "$training_observed"; then
        restart_now="$(date +%s)"
        if restart_limit_reached "$restart_now"; then
            log "Restart limit reached (${WATCHDOG_MAX_RESTARTS_IN_WINDOW} within ${WATCHDOG_RESTART_WINDOW_SECONDS}s); watchdog exits."
            exit 3
        fi
        record_restart_and_backoff "$restart_now"
        restart_backoff="$restart_backoff_result"
    fi
    log "Training process is not running; restarting."
    if [ "$coordinate_peers" = "true" ] && [ -n "$ckpt" ] \
        && ! request_peer_restart "$consensus_generation" "$consensus_leader" \
            "$consensus_step" "$ckpt"; then
        sleep "$CHECK_INTERVAL"
        continue
    fi
    if [ -n "$ckpt" ] && [ "$WATCHDOG_COORDINATE_RESTART" = "true" ] && [ -n "$WATCHDOG_PEER_HOSTS" ] \
        && ! cluster_commit_matches "$consensus_generation" "$consensus_leader" \
            "$consensus_step" "$ckpt"; then
        log "Checkpoint commit changed before local launch; refusing to launch."
        sleep "$CHECK_INTERVAL"
        continue
    fi
    if ! send_resume_command "$ckpt"; then
        log "Failed to send the training command to ${TARGET}."
        exit 1
    fi
    if [ "$marker_pending" = "true" ]; then
        rm -f "$WATCHDOG_RESTART_MARKER"
    fi
    mark_training_observed
    log "Restart command sent. Waiting ${restart_backoff}s for initialization."
    sleep "$restart_backoff"
done
