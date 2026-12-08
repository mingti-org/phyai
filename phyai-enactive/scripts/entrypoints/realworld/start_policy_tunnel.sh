#!/usr/bin/env bash
set -Eeuo pipefail

SSH_TARGET="${ENACTIVE_POLICY_SSH_TARGET:-}"
LOCAL_BIND="${ENACTIVE_POLICY_LOCAL_BIND:-127.0.0.1}"
LOCAL_PORT="${ENACTIVE_POLICY_LOCAL_PORT:-9998}"
REMOTE_BIND="${ENACTIVE_POLICY_REMOTE_BIND:-127.0.0.1}"
REMOTE_PORT="${ENACTIVE_POLICY_REMOTE_PORT:-9998}"

if ! command -v ssh >/dev/null 2>&1; then
  echo "[policy-tunnel] ssh is required." >&2
  exit 127
fi
if [[ -z "$SSH_TARGET" ]]; then
  echo "[policy-tunnel] set ENACTIVE_POLICY_SSH_TARGET to the policy host (user@host)." >&2
  exit 64
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "[policy-tunnel] flock is required." >&2
  exit 127
fi

LOCK_ROOT="${XDG_RUNTIME_DIR:-/tmp}"
if [[ ! -d "$LOCK_ROOT" || ! -w "$LOCK_ROOT" ]]; then
  LOCK_ROOT=/tmp
fi
LOCK_FILE="$LOCK_ROOT/enactive-policy-tunnel-${UID}-${LOCAL_PORT}.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[policy-tunnel] another managed tunnel is already using local port $LOCAL_PORT." >&2
  exit 75
fi

if command -v ss >/dev/null 2>&1; then
  EXISTING_LISTENER="$(ss -H -ltnp "sport = :$LOCAL_PORT" 2>/dev/null || true)"
  if [[ -n "$EXISTING_LISTENER" ]]; then
    echo "[policy-tunnel] local port $LOCAL_PORT is already occupied; refusing to replace it:" >&2
    echo "$EXISTING_LISTENER" >&2
    exit 98
  fi
fi

echo "[policy-tunnel] ${LOCAL_BIND}:${LOCAL_PORT} -> ${REMOTE_BIND}:${REMOTE_PORT} via ${SSH_TARGET}"
echo "[policy-tunnel] keep this terminal open; press Ctrl-C to stop this tunnel."

exec ssh -N -T \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=3 \
  -L "${LOCAL_BIND}:${LOCAL_PORT}:${REMOTE_BIND}:${REMOTE_PORT}" \
  "$SSH_TARGET"
