#!/usr/bin/env bash
# One finite OVON pass; deploy_client owns native results and exit status.
set -eu
: "${OVON_ROOT:?OVON_ROOT is required}"
: "${OVON_PYTHON:?OVON_PYTHON is required}"
: "${OVON_SCENES_DIR:?OVON_SCENES_DIR is required}"
if [[ "${TARGET:-0}" != 0 ]]; then
  echo "OVON single-environment pass requires TARGET=0" >&2
  exit 2
fi
extra=()
for pair in \
  "--env-config|${OVON_CONFIG:-}" \
  "--env-profile|${OVON_PROFILE:-}" \
  "--episode-indices-file|${OVON_EPISODE_INDICES_FILE:-}"; do
  value="${pair#*|}"
  [[ -z "$value" ]] || extra+=("${pair%%|*}" "$value")
done
if [[ "${OVON_COLLECTION:-0}" == 1 ]]; then
  : "${OVON_SUBSET_ROOT:?OVON_SUBSET_ROOT is required for collection}"
  : "${OVON_SELECTION_IDENTITY:?OVON_SELECTION_IDENTITY is required for collection}"
  extra+=(
    --ovon-collection
    --ovon-subset-root "$OVON_SUBSET_ROOT"
    --ovon-selection-identity "$OVON_SELECTION_IDENTITY"
    --replay-teacher-mode ovon_navmesh_objectnav_v1
  )
fi
if [[ "${ENACTIVE_SIM_SAVE_SNAPSHOTS:-0}" == 1 ]]; then
  extra+=(--save-snapshots)
fi
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OVON_SCENES_DIR OVON_SCENE_DATASET_CONFIG
client_python="${ENACTIVE_CLIENT_PYTHON:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$client_python" ]]; then
  echo "OVON client Python is not executable: $client_python" >&2
  exit 2
fi
CUDA_VISIBLE_DEVICES="$GPU" EGL_VISIBLE_DEVICES="$GPU" \
exec "$client_python" scripts/entrypoints/realworld/deploy_client.py \
  --backend ovon --navigation-task objectnav --action-chunking sync \
  --timeout 0 \
  --server-url "http://127.0.0.1:$PORT/act" \
  --server-debug-output "$OUT/enactive_server_snapshots" --output "$OUT" \
  --env-root "$OVON_ROOT" --env-python "$OVON_PYTHON" \
  --num-episodes "${OVON_NUM_EPISODES:-1}" --eval-split "${OVON_SPLIT:-val_seen}" \
  --env-seed "${OVON_SEED:-7}" --action-execute-horizon "${OVON_ACTION_EXECUTE_HORIZON:-8}" \
  "${extra[@]}" >> "$OUT/client.log" 2>&1
