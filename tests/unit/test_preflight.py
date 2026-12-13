from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from sceneseek.domain.errors import ModelUnavailableError
from sceneseek.models.preflight import ensure_models_ready

_EMBED_OK = {
    "status": "ok",
    "models": {"siglip": {"loaded": True}, "bge": {"loaded": True}},
}


class FakeJson:
    def __init__(
        self, payload: dict[str, Any] | None = None, error: Exception | None = None
    ) -> None:
        self._payload = payload or {}
        self._error = error

    async def get_json(self, path: str) -> dict[str, Any]:
        if self._error is not None:
            raise self._error
        return self._payload


def _settings() -> Any:
    return SimpleNamespace(
        vlm=SimpleNamespace(model="qwen2.5vl:7b", base_url="http://vlm"),
        embed_server=SimpleNamespace(base_url="http://embed"),
    )


async def _run(vlm: Any, embed: Any) -> None:
    await ensure_models_ready(_settings(), vlm_client=vlm, embed_client=embed)


@pytest.mark.asyncio
async def test_preflight_passes_when_models_are_loaded() -> None:
    await _run(
        FakeJson({"models": [{"name": "qwen2.5vl:7b"}]}),
        FakeJson(_EMBED_OK),
    )


@pytest.mark.asyncio
async def test_preflight_rejects_missing_vlm_model() -> None:
    with pytest.raises(ModelUnavailableError, match="not found"):
        await _run(
            FakeJson({"models": [{"name": "other:latest"}]}),
            FakeJson(_EMBED_OK),
        )


@pytest.mark.asyncio
async def test_preflight_rejects_unloaded_embedders() -> None:
    health = {"status": "ok", "models": {"siglip": {"loaded": True}, "bge": {"loaded": False}}}
    with pytest.raises(ModelUnavailableError, match="not ready"):
        await _run(FakeJson({"models": [{"name": "qwen2.5vl:7b"}]}), FakeJson(health))


@pytest.mark.asyncio
async def test_preflight_rejects_unreachable_vlm() -> None:
    with pytest.raises(ModelUnavailableError, match="unreachable"):
        await _run(FakeJson(error=RuntimeError("connection refused")), FakeJson(_EMBED_OK))
