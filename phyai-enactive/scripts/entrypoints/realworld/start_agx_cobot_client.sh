#!/usr/bin/env bash
set -Eeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
ENACTIVE_BIN="${ENACTIVE_CLIENT_BIN:-$REPO_ROOT/.client-env/bin/enactive}"
CLIENT_PYTHON="$(dirname "$ENACTIVE_BIN")/python"
SERVER_URL="${ENACTIVE_POLICY_SERVER_URL:-http://127.0.0.1:9998/act}"
SERVER_STATUS_URL="${SERVER_URL%/act}/"
EXPECTED_CHECKPOINT="${ENACTIVE_EXPECTED_CHECKPOINT:-}"
OUTPUT="${ENACTIVE_AGX_COBOT_OUTPUT:-outputs/deploy/agx_cobot}"
ACTION_EXECUTE_HORIZON="${ENACTIVE_ACTION_EXECUTE_HORIZON:-22}"
ACTION_CHUNKING="${ENACTIVE_ACTION_CHUNKING:-auto}"
RTC_STRATEGY="${ENACTIVE_RTC_STRATEGY:-auto}"
RTC_MAX_PREFIX_STEPS="${ENACTIVE_RTC_MAX_PREFIX_STEPS:-}"
DASHBOARD_PORT="${ENACTIVE_DASHBOARD_PORT:-8080}"
MAX_ACT_CALLS="${ENACTIVE_MAX_ACT_CALLS:-10000}"
EPISODES="${ENACTIVE_EPISODES:-1}"

if [[ ! -x "$ENACTIVE_BIN" ]]; then
  echo "[agx-cobot-client] Enactive executable not found: $ENACTIVE_BIN" >&2
  echo "[agx-cobot-client] set ENACTIVE_CLIENT_BIN to the intended enactive executable." >&2
  exit 127
fi
if [[ ! -x "$CLIENT_PYTHON" ]]; then
  echo "[agx-cobot-client] Python executable not found beside Enactive: $CLIENT_PYTHON" >&2
  exit 127
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "[agx-cobot-client] curl is required for the policy-server preflight." >&2
  exit 127
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "[agx-cobot-client] flock is required." >&2
  exit 127
fi

LOCK_ROOT="${XDG_RUNTIME_DIR:-/tmp}"
if [[ ! -d "$LOCK_ROOT" || ! -w "$LOCK_ROOT" ]]; then
  LOCK_ROOT=/tmp
fi
LOCK_FILE="$LOCK_ROOT/enactive-agx-cobot-launcher-${UID}.lock"
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  echo "[agx-cobot-client] another managed AGX Cobot client is already running." >&2
  exit 75
fi

echo "[agx-cobot-client] checking policy server: $SERVER_STATUS_URL"
SERVER_STATUS="$(curl -sS --fail --max-time 5 "$SERVER_STATUS_URL")" || {
  echo "[agx-cobot-client] policy-server preflight failed; motion will not be enabled." >&2
  exit 1
}
SERVER_CHECKPOINT="$(printf '%s' "$SERVER_STATUS" | "$CLIENT_PYTHON" -c '
import json
import sys

payload = json.load(sys.stdin)
if not isinstance(payload, dict):
    raise SystemExit("policy-server status must be a JSON object")
for field in ("checkpoint", "checkpoint_id", "checkpoint_sha256"):
    checkpoint = payload.get(field)
    if checkpoint:
        print(checkpoint)
        break
else:
    raise SystemExit(
        "policy-server status does not contain checkpoint, checkpoint_id, or checkpoint_sha256"
    )
')" || {
  echo "[agx-cobot-client] invalid Enactive policy-server status; motion will not be enabled." >&2
  exit 1
}

echo "[agx-cobot-client] server checkpoint: $SERVER_CHECKPOINT"
if [[ -n "$EXPECTED_CHECKPOINT" && "$SERVER_CHECKPOINT" != "$EXPECTED_CHECKPOINT" ]]; then
  echo "[agx-cobot-client] checkpoint mismatch; motion will not be enabled." >&2
  echo "[agx-cobot-client] expected: $EXPECTED_CHECKPOINT" >&2
  echo "[agx-cobot-client] actual:   $SERVER_CHECKPOINT" >&2
  exit 1
fi

echo "[agx-cobot-client] client preflight passed; output=$OUTPUT"
cd "$REPO_ROOT"
CLIENT_ARGS=(
  online client
  --backend agx_cobot \
  --server-url "$SERVER_URL" \
  --dashboard \
  --dashboard-port "$DASHBOARD_PORT" \
  --action-execute-horizon "$ACTION_EXECUTE_HORIZON" \
  --action-chunking "$ACTION_CHUNKING" \
  --rtc-strategy "$RTC_STRATEGY" \
  --max-act-calls "$MAX_ACT_CALLS" \
  --episodes "$EPISODES" \
  --output "$OUTPUT" \
)
if [[ -n "$RTC_MAX_PREFIX_STEPS" ]]; then
  CLIENT_ARGS+=(--rtc-max-prefix-steps "$RTC_MAX_PREFIX_STEPS")
fi
echo "[agx-cobot-client] client motion defaults to enabled; pass --disable-motion for observation-only mode."
exec "$ENACTIVE_BIN" "${CLIENT_ARGS[@]}" "$@"
