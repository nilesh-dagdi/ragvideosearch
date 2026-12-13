#!/usr/bin/env bash
# Ensure the vaultstack stack is up, wait until healthy, then tunnel the app to
# localhost.  Run on your laptop:
#   ./scripts/connect_vaultstack.sh <user>@<host> [port]
# Requires SSH access. Starting the services only succeeds as the account that
# owns them (nilesh); for other users this still forwards a running stack.
set -euo pipefail
TARGET="${1:?usage: connect_vaultstack.sh <user>@<host> [port]}"
PORT="${2:-${SCENESEEK_API_PORT:-8100}}"

echo "[1/3] ensuring services are running (ignored if not the owner) ..."
ssh -o BatchMode=yes "$TARGET" \
  "systemctl --user start sceneseek-embed sceneseek-asr sceneseek-api" 2>/dev/null || true

echo "[2/3] waiting for http://localhost:$PORT to be healthy ..."
for _ in $(seq 1 20); do
  if ssh -o BatchMode=yes "$TARGET" "curl -s -m 4 http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"status"'; then
    break
  fi
  sleep 3
done
H=$(ssh -o BatchMode=yes "$TARGET" "curl -s -m 4 http://127.0.0.1:$PORT/health" 2>/dev/null || echo '{}')
echo "    health: $H"

echo "[3/3] tunneling  http://localhost:$PORT  ->  $TARGET:$PORT  (Ctrl+C to stop)"
exec ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L "${PORT}:127.0.0.1:${PORT}" "$TARGET"
