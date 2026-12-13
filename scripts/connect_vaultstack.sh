#!/usr/bin/env bash
# Open the SceneSeek app locally via a tunnel to vaultstack.
#   ./scripts/connect_vaultstack.sh <user>@<host> [port]
# then browse http://localhost:8100  (Ctrl+C to stop).
set -euo pipefail
TARGET="${1:?usage: connect_vaultstack.sh <user>@<host> [port]}"
PORT="${2:-${SCENESEEK_API_PORT:-8100}}"
echo "tunnelling http://localhost:$PORT -> ${TARGET} (port $PORT)"
exec ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
    -L "${PORT}:127.0.0.1:${PORT}" "$TARGET"
