#!/usr/bin/env bash
# Launch the SceneSeek model server on vaultstack (foreground).
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-$HOME/embed-venv/bin/python}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-11435}"
exec "$PYTHON" -m uvicorn server:app --host "$HOST" --port "$PORT"
