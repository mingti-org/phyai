#!/usr/bin/env bash
# Run one Habitat split across all nodes in the current Slurm allocation.
set -uo pipefail

if [[ "$#" -ne 6 ]]; then
  echo "Usage: $0 <experiment-launch.sh> <benchmark> <split> <target> <habitat-config> <output>" >&2
  exit 2
fi

readonly ENTRYPOINT="$1"
readonly BENCHMARK="$2"
readonly SPLIT="$3"
readonly TARGET="$4"
readonly HABITAT_CONFIG="$5"
readonly OUTPUT="$6"
readonly NODE_COUNT="${EVAL_NODE_COUNT:-4}"
readonly GPUS_PER_NODE="${EVAL_GPUS_PER_NODE:-8}"
readonly CPUS_PER_TASK="${EVAL_CPUS_PER_TASK:-176}"

[[ -f "$ENTRYPOINT" ]] || {
  echo "Evaluator entrypoint does not exist: $ENTRYPOINT" >&2
  exit 2
}

srun --label --exact --kill-on-bad-exit=0 \
  --nodes="$NODE_COUNT" \
  --ntasks="$NODE_COUNT" \
  --ntasks-per-node=1 \
  --cpus-per-task="$CPUS_PER_TASK" \
  --gpus-per-task="$GPUS_PER_NODE" \
  --gpu-bind=none \
  bash "$ENTRYPOINT" __eval_distributed_node__ \
    "$BENCHMARK" "$SPLIT" "$TARGET" "$HABITAT_CONFIG" "$OUTPUT"
exit "${PIPESTATUS[0]}"
