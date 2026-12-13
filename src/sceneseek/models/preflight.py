"""Fast readiness checks before a long indexing job starts."""

from __future__ import annotations

from typing import Any

import structlog

from sceneseek.config import Settings
from sceneseek.domain.errors import ModelUnavailableError
from sceneseek.models.http import RemoteHttpClient

logger = structlog.get_logger(__name__)


def vlm_models_from_tags(tags: dict[str, Any]) -> set[str]:
    models = tags.get("models")
    if not isinstance(models, list):
        return set()
    return {
        entry["name"]
        for entry in models
        if isinstance(entry, dict) and isinstance(entry.get("name"), str)
    }


def embed_health_ready(health: dict[str, Any]) -> bool:
    if health.get("status") != "ok":
        return False
    models = health.get("models")
    if not isinstance(models, dict):
        return False
    for key in ("siglip", "bge"):
        entry = models.get(key)
        if not isinstance(entry, dict) or not entry.get("loaded"):
            return False
    return True


def asr_health_ready(health: dict[str, Any]) -> bool:
    return bool(health.get("status") == "ok" and health.get("loaded"))


async def ensure_models_ready(
    settings: Settings,
    *,
    vlm_client: RemoteHttpClient,
    embed_client: RemoteHttpClient,
    asr_client: RemoteHttpClient | None = None,
) -> None:
    """Raise ``ModelUnavailableError`` unless the VLM and embedders are loaded."""
    try:
        tags = await vlm_client.get_json("/api/tags")
    except Exception as exc:
        raise ModelUnavailableError(
            f"VLM server unreachable at {settings.vlm.base_url}: {exc}"
        ) from exc
    available = sorted(vlm_models_from_tags(tags))
    if settings.vlm.model not in available:
        listed = ", ".join(available[:5]) or "none"
        raise ModelUnavailableError(
            f"VLM model {settings.vlm.model!r} not found at {settings.vlm.base_url}; "
            f"available: {listed}"
        )

    try:
        health = await embed_client.get_json("/health")
    except Exception as exc:
        raise ModelUnavailableError(
            f"embed server unreachable at {settings.embed_server.base_url}: {exc}"
        ) from exc
    if not embed_health_ready(health):
        reason = health.get("error") or health.get("status") or "models not loaded"
        raise ModelUnavailableError(
            f"embed server not ready at {settings.embed_server.base_url}: {reason}"
        )


async def asr_available(settings: Settings, asr_client: RemoteHttpClient | None) -> bool:
    """Best-effort ASR readiness. ASR is optional: never raises, only reports."""
    if not settings.asr.enabled or asr_client is None:
        return False
    try:
        health = await asr_client.get_json("/health")
    except Exception as exc:
        logger.info("asr_unavailable", base_url=settings.asr.base_url, error=str(exc)[:160])
        return False
    return asr_health_ready(health)
