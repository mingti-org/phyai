#!/usr/bin/env bash
# One finite pass; deploy_client owns native results and the exit status.
set -eu
: "${HM3D_ROOT:?HM3D_ROOT is required}"
: "${HM3D_PYTHON:?HM3D_PYTHON is required}"
if [[ "${TARGET:-0}" != 0 ]]; then
  echo "HM3D single-environment pass requires TARGET=0" >&2
  exit 2
fi
extra=()
for pair in \
  "--env-config|${HM3D_CONFIG:-}" \
  "--env-profile|${HM3D_PROFILE:-}" \
  "--episode-indices-file|${HM3D_EPISODE_INDICES_FILE:-}" \
  "--env-max-steps|${HM3D_MAX_STEPS:-}"; do
  value="${pair#*|}"
  [[ -z "$value" ]] || extra+=("${pair%%|*}" "$value")
done
if [[ "${HM3D_COLLECTION:-0}" == 1 ]]; then
  : "${HM3D_SUBSET_ROOT:?HM3D_SUBSET_ROOT is required for collection}"
  : "${HM3D_SELECTION_IDENTITY:?HM3D_SELECTION_IDENTITY is required for collection}"
  extra+=(
    --hm3d-collection
    --hm3d-subset-root "$HM3D_SUBSET_ROOT"
    --hm3d-selection-identity "$HM3D_SELECTION_IDENTITY"
    --replay-teacher-mode hm3d_navmesh_objectnav_v1
  )
fi
if [[ "${ENACTIVE_SIM_SAVE_SNAPSHOTS:-0}" == 1 ]]; then
  extra+=(--save-snapshots)
fi
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
client_python="${ENACTIVE_CLIENT_PYTHON:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$client_python" ]]; then
  echo "HM3D client Python is not executable: $client_python" >&2
  exit 2
fi
CUDA_VISIBLE_DEVICES="$GPU" EGL_VISIBLE_DEVICES="$GPU" \
exec "$client_python" scripts/entrypoints/realworld/deploy_client.py \
  --backend hm3d --navigation-task objectnav --action-chunking sync \
  --timeout 0 \
  --server-url "http://127.0.0.1:$PORT/act" \
  --server-debug-output "$OUT/enactive_server_snapshots" --output "$OUT" \
  --env-root "$HM3D_ROOT" --env-python "$HM3D_PYTHON" \
  --num-episodes "${HM3D_NUM_EPISODES:-3}" --eval-split "${HM3D_SPLIT:-val_mini}" \
  --env-seed "${HM3D_SEED:-7}" --action-execute-horizon "${HM3D_ACTION_EXECUTE_HORIZON:-8}" \
  "${extra[@]}" >> "$OUT/client.log" 2>&1
