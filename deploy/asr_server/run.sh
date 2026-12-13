#!/usr/bin/env bash
# Launch the SceneSeek ASR server on vaultstack (foreground).
# CTranslate2 needs CUDA 12 runtime libs even though the host toolkit is CUDA 13,
# so we prepend the pip-installed nvidia wheel lib dirs to LD_LIBRARY_PATH.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-$HOME/asr-venv/bin/python}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-11436}"
NVLIB="$HOME/asr-venv/lib/python3.12/site-packages/nvidia"
if [ -d "$NVLIB" ]; then
    EXTRA="$(ls -d "$NVLIB"/*/lib 2>/dev/null | paste -sd: -)"
    export LD_LIBRARY_PATH="${EXTRA}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
exec "$PYTHON" -m uvicorn server:app --host "$HOST" --port "$PORT"
