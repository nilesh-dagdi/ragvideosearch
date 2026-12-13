from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from sceneseek.domain.errors import ModelUnavailableError
from sceneseek.models.preflight import asr_available, ensure_models_ready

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
        asr=SimpleNamespace(enabled=False, base_url="http://asr"),
    )


def _asr_settings() -> Any:
    return SimpleNamespace(
        vlm=SimpleNamespace(model="qwen2.5vl:7b", base_url="http://vlm"),
        embed_server=SimpleNamespace(base_url="http://embed"),
        asr=SimpleNamespace(enabled=True, base_url="http://asr"),
    )


_ASR_LOADED = {"status": "ok", "loaded": True, "model": "large-v3"}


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


@pytest.mark.asyncio
async def test_preflight_asr_ignored_when_enabled_but_unavailable() -> None:
    # ASR is optional: ensure_models_ready must not raise even if the ASR client
    # is missing or the model is not loaded (visual indexing still proceeds).
    await ensure_models_ready(
        _asr_settings(),
        vlm_client=FakeJson({"models": [{"name": "qwen2.5vl:7b"}]}),
        embed_client=FakeJson(_EMBED_OK),
        asr_client=None,
    )
    await ensure_models_ready(
        _asr_settings(),
        vlm_client=FakeJson({"models": [{"name": "qwen2.5vl:7b"}]}),
        embed_client=FakeJson(_EMBED_OK),
        asr_client=FakeJson({"status": "ok", "loaded": False}),
    )


@pytest.mark.asyncio
async def test_asr_available_true_when_loaded() -> None:
    assert await asr_available(_asr_settings(), FakeJson(_ASR_LOADED)) is True


@pytest.mark.asyncio
async def test_asr_available_false_when_disabled_or_missing() -> None:
    assert await asr_available(_settings(), FakeJson(_ASR_LOADED)) is False
    assert await asr_available(_asr_settings(), None) is False


@pytest.mark.asyncio
async def test_asr_available_false_when_unloaded_or_unreachable() -> None:
    assert (
        await asr_available(_asr_settings(), FakeJson({"status": "ok", "loaded": False})) is False
    )
    assert await asr_available(_asr_settings(), FakeJson(error=RuntimeError("refused"))) is False
