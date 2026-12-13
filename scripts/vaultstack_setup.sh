#!/usr/bin/env bash
# One-shot vaultstack setup for SceneSeek. Run ON vaultstack after the repo is
# cloned to ~/sceneseek/app (see scripts/vaultstack_migrate.ps1 on the laptop).
#
# Creates the app venv, installs deps, writes .env, and installs/enables/starts
# the three systemd *user* services (embed :11435, asr :11436, api :8100).
# Idempotent: safe to re-run.
set -euo pipefail

APP="${APP:-$HOME/sceneseek/app}"
PORT="${API_PORT:-8100}"
UNITS="$HOME/.config/systemd/user"

echo "==> app venv + deps"
cd "$APP"
if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -e .

echo "==> .env"
if [ ! -f .env ]; then
    cat > .env <<ENV
SCENESEEK_PATHS__DATA_DIR=$HOME/sceneseek/data
SCENESEEK_LIMITS__MAX_UPLOAD_MB=20480
SCENESEEK_CLIPS__FFMPEG_DIR=/usr/bin
SCENESEEK_ASR__ENABLED=true
ENV
fi
mkdir -p "$HOME/sceneseek/data"

echo "==> systemd user units (api :$PORT)"
mkdir -p "$UNITS"
for svc in sceneseek-embed sceneseek-asr sceneseek-api; do
    cp "$APP/deploy/systemd/$svc.service" "$UNITS/$svc.service"
done
# Allow overriding the API port without editing the unit by hand.
sed -i "s/--port 8100/--port $PORT/" "$UNITS/sceneseek-api.service"

systemctl --user daemon-reload
systemctl --user enable --now sceneseek-embed.service
systemctl --user enable --now sceneseek-asr.service
systemctl --user enable --now sceneseek-api.service

echo "==> status"
systemctl --user --no-pager --full status sceneseek-embed.service sceneseek-asr.service sceneseek-api.service | grep -E "Active:|●" || true
echo "health: $(curl -s -m 5 "http://127.0.0.1:$PORT/health" || echo 'api not up yet')"
echo "Done. Colleague access: ssh -N -L $PORT:127.0.0.1:$PORT <user>@vaultstackai"
