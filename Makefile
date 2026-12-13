PY ?= uv run

.PHONY: install lint format type test up down tunnel deploy deploy-asr deploy-all eval server connect clean

install:
	uv python install 3.12
	uv sync --extra dev

tunnel:
	pwsh -NoProfile -File scripts/model_tunnel.ps1

deploy:
	pwsh -NoProfile -File scripts/deploy_model_server.ps1

deploy-asr:
	pwsh -NoProfile -File scripts/deploy_asr_server.ps1

deploy-all: deploy deploy-asr

# Tunnel the vaultstack-hosted app to localhost:8100 (pass USER=<their-user>)
connect:
	pwsh -NoProfile -File scripts/colleague_tunnel.ps1 -SshUser $(USER)

lint:
	uv run ruff check src tests eval scripts
	uv run ruff format --check src tests eval scripts

format:
	uv run ruff format src tests eval scripts
	uv run ruff check --fix src tests eval scripts

type:
	uv run mypy

test:
	uv run pytest

test-cov:
	uv run pytest --cov --cov-report=term-missing

up:
	docker compose up -d qdrant

down:
	docker compose down

eval:
	uv run python eval/run_eval.py

server:
	uv run uvicorn sceneseek.api.main:app --reload --port 8000

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache data/clips data/cache
