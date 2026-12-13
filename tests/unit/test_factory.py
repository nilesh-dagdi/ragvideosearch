from __future__ import annotations

from sceneseek.config import load_settings
from sceneseek.models.factory import build_models
from sceneseek.models.transcribe import RemoteTranscriber


async def test_build_models_wires_asr_when_enabled() -> None:
    settings = load_settings(asr={"enabled": True})
    bundle = build_models(settings)
    try:
        assert isinstance(bundle.transcriber, RemoteTranscriber)
        assert bundle.asr_client is not None
    finally:
        await bundle.aclose()


async def test_build_models_no_asr_when_disabled() -> None:
    settings = load_settings(asr={"enabled": False})
    bundle = build_models(settings)
    try:
        assert bundle.transcriber is None
        assert bundle.asr_client is None
    finally:
        await bundle.aclose()
