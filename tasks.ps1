# SceneSeek task runner for Windows (mirror of the Makefile targets).
# Usage:  .\tasks.ps1 <task>
param(
    [Parameter(Position = 0)]
    [ValidateSet("install", "lint", "format", "type", "test", "test-cov", "up", "down", "tunnel", "deploy", "deploy-asr", "deploy-all", "connect", "probe", "eval", "server", "health", "clean", "help")]
    [string]$Task = "help"
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

function Step([string]$Name) { Write-Host "==> $Name" -ForegroundColor Cyan }

switch ($Task) {
    "install" {
        Step "install python 3.12 + deps"
        uv python install 3.12
        uv sync --extra dev
    }
    "lint" {
        Step "ruff check"
        uv run ruff check src tests eval scripts
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        Step "ruff format --check"
        uv run ruff format --check src tests eval scripts
    }
    "format" {
        Step "ruff format"
        uv run ruff format src tests eval scripts
        uv run ruff check --fix src tests eval scripts
    }
    "type" {
        Step "mypy"
        uv run mypy
    }
    "test" {
        Step "pytest"
        uv run pytest
    }
    "test-cov" {
        Step "pytest with coverage"
        uv run pytest --cov --cov-report=term-missing
    }
    "up" {
        Step "start qdrant"
        docker compose up -d qdrant
        Step "wait for qdrant"
        $ok = $false
        for ($i = 0; $i -lt 60; $i++) {
            try {
                $r = Invoke-RestMethod -Uri "http://127.0.0.1:6333/healthz" -TimeoutSec 2
                if ($r) { $ok = $true; break }
            } catch { Start-Sleep -Seconds 1 }
        }
        if ($ok) { Write-Host "qdrant ready" -ForegroundColor Green } else { Write-Warning "qdrant did not become ready" }
    }
    "down" {
        Step "stop compose services"
        docker compose down
    }
    "tunnel" {
        Step "open model tunnel"
        & (Join-Path $PSScriptRoot "scripts/model_tunnel.ps1")
    }
    "deploy" {
        Step "deploy model server to vaultstack"
        & (Join-Path $PSScriptRoot "scripts/deploy_model_server.ps1")
    }
    "deploy-asr" {
        Step "deploy ASR server to vaultstack"
        & (Join-Path $PSScriptRoot "scripts/deploy_asr_server.ps1")
    }
    "deploy-all" {
        Step "deploy model + ASR servers to vaultstack"
        & (Join-Path $PSScriptRoot "scripts/deploy_model_server.ps1")
        & (Join-Path $PSScriptRoot "scripts/deploy_asr_server.ps1")
    }
    "connect" {
        Step "tunnel vaultstack-hosted app to localhost:8100"
        & (Join-Path $PSScriptRoot "scripts/colleague_tunnel.ps1")
    }
    "probe" {
        Step "probe ollama logprobs + structured output"
        uv run python scripts/probe_ollama.py
    }
    "eval" {
        Step "run evaluation"
        uv run python eval/run_eval.py
    }
    "server" {
        Step "run api"
        uv run uvicorn sceneseek.api.main:app --reload --port 8000
    }
    "health" {
        foreach ($url in @("http://127.0.0.1:11435/health", "http://127.0.0.1:11436/health", "http://127.0.0.1:11434/api/tags", "http://127.0.0.1:6333/healthz")) {
            try {
                $r = Invoke-RestMethod -Uri $url -TimeoutSec 3
                Write-Host "OK   $url" -ForegroundColor Green
            } catch {
                Write-Host "DOWN $url" -ForegroundColor Red
            }
        }
    }
    "clean" {
        Remove-Item -Recurse -Force .pytest_cache, .mypy_cache, .ruff_cache, data/clips, data/cache -ErrorAction SilentlyContinue
    }
    default {
        Write-Host "tasks: install | lint | format | type | test | test-cov | up | down | tunnel | deploy | deploy-asr | deploy-all | connect | probe | eval | server | health | clean"
    }
}
