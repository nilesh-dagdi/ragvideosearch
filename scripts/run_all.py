"""Start the full local SceneSeek stack with one command.

Run from anywhere inside the repo:

    uv run python scripts/run_all.py

It brings up, in order:
  1. Qdrant          (docker compose up -d qdrant, if not already healthy)
  2. Model tunnel    (SSH local-forward to vaultstack for SigLIP/BGE-M3 + Ollama)
  3. Health report   (Qdrant, embed server, Ollama)
  4. API             (uvicorn on 127.0.0.1:8000, foreground; Ctrl+C stops it)

The remote model server must already be running for indexing/search. Pass
``--deploy`` to copy and (re)start it over SSH first (slow on the first run).
Use ``--no-qdrant`` / ``--no-tunnel`` / ``--no-api`` to skip individual steps.
"""

from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
QDRANT_HEALTH = "http://127.0.0.1:6333/healthz"
EMBED_HEALTH = "http://127.0.0.1:11435/health"
OLLAMA_TAGS = "http://127.0.0.1:11434/api/tags"


def _ok(url: str, timeout: float = 2.0) -> bool:
    try:
        response = httpx.get(url, timeout=timeout)
        return response.status_code < 400
    except httpx.HTTPError:
        return False


def _wait(url: str, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if _ok(url):
            return True
        time.sleep(1.0)
    return _ok(url)


def _powershell() -> str:
    for name in ("pwsh", "powershell"):
        path = shutil.which(name)
        if path is not None:
            return path
    raise SystemExit("PowerShell not found; needed for the tunnel/deploy scripts.")


def _run_ps(script: Path, *args: str) -> None:
    command = [
        _powershell(),
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
        *args,
    ]
    subprocess.run(command, cwd=ROOT, check=True)


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def ensure_qdrant() -> None:
    if _ok(QDRANT_HEALTH):
        print("[qdrant] already up")
        return
    print("[qdrant] starting (docker compose up -d qdrant) ...")
    try:
        subprocess.run(["docker", "compose", "up", "-d", "qdrant"], cwd=ROOT, check=True)
    except FileNotFoundError:
        raise SystemExit("Docker not found; install Docker Desktop or use --no-qdrant.") from None
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"docker compose failed (exit {exc.returncode}).") from exc
    if _wait(QDRANT_HEALTH, 60):
        print("[qdrant] ready")
    else:
        print("[qdrant] WARNING: not healthy yet; check `docker ps`")


def ensure_tunnel(deploy: bool, wait_s: int) -> None:
    if _ok(EMBED_HEALTH) and _ok(OLLAMA_TAGS):
        print("[tunnel] already up")
        return
    if deploy:
        print("[tunnel] deploying model server then opening tunnel ...")
        _run_ps(ROOT / "scripts" / "deploy_model_server.ps1")
        return
    print("[tunnel] opening SSH local-forward ...")
    _run_ps(ROOT / "scripts" / "model_tunnel.ps1", "-WaitSeconds", str(wait_s))
    if not (_ok(EMBED_HEALTH) and _ok(OLLAMA_TAGS)):
        print(
            "[tunnel] WARNING: endpoints not ready. Is the model server running?\n"
            "          Start it with: uv run python scripts/run_all.py --deploy\n"
            "          (or: .\\tasks.ps1 deploy)"
        )


def report_health() -> None:
    checks = [
        ("Qdrant", QDRANT_HEALTH),
        ("Embed server", EMBED_HEALTH),
        ("Ollama", OLLAMA_TAGS),
    ]
    for label, url in checks:
        status = "OK  " if _ok(url) else "DOWN"
        print(f"[{status}] {label:<12} {url}")


def serve(host: str, port: int, *, reload: bool) -> int:
    if not _port_free(host, port):
        print(f"[api] WARNING: {host}:{port} is already in use")
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "sceneseek.api.main:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    if reload:
        command.append("--reload")
    print(f"[api] starting: {' '.join(command)}")
    process = subprocess.Popen(command, cwd=ROOT)
    api_health = f"http://{host}:{port}/health"
    if _wait(api_health, 30):
        print(f"[api] ready at http://{host}:{port} (docs at /docs)")
    else:
        print("[api] not responding yet; check the logs above")
    try:
        return process.wait()
    except KeyboardInterrupt:
        print("\n[api] stopping ...")
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Start the local SceneSeek stack")
    parser.add_argument("--host", default="127.0.0.1", help="API bind host")
    parser.add_argument("--port", type=int, default=8000, help="API port")
    parser.add_argument("--reload", action="store_true", help="uvicorn auto-reload")
    parser.add_argument(
        "--deploy", action="store_true", help="deploy/restart the remote model server first"
    )
    parser.add_argument("--no-qdrant", action="store_true", help="skip starting Qdrant")
    parser.add_argument("--no-tunnel", action="store_true", help="skip the SSH tunnel")
    parser.add_argument("--no-api", action="store_true", help="bring up deps only")
    parser.add_argument("--skip-health", action="store_true", help="skip the health report")
    parser.add_argument(
        "--tunnel-wait", type=int, default=45, help="seconds to wait for the tunnel"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print("Starting SceneSeek local stack ...")
    if not args.no_qdrant:
        ensure_qdrant()
    if not args.no_tunnel:
        ensure_tunnel(args.deploy, args.tunnel_wait)
    if not args.skip_health:
        report_health()
    if args.no_api:
        return 0
    return serve(args.host, args.port, reload=args.reload)


if __name__ == "__main__":
    raise SystemExit(main())
