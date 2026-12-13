"""Liveness/readiness endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from starlette.responses import Response

from sceneseek.api.deps import get_context
from sceneseek.api.schemas import HealthResponse
from sceneseek.metrics import metrics_response
from sceneseek.models.http import RemoteHttpClient
from sceneseek.models.preflight import asr_health_ready, embed_health_ready, vlm_models_from_tags
from sceneseek.pipeline.indexing import compute_index_version

router = APIRouter(tags=["health"])


@router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return metrics_response()


async def _get(client: RemoteHttpClient, path: str) -> dict[str, Any] | None:
    try:
        return await client.get_json(path)
    except Exception:
        return None


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    context = get_context(request)
    qdrant = await context.vectors.ping()
    embed_health = await _get(context.models.embed_client, "/health")
    tags = await _get(context.models.vlm_client, "/api/tags")
    embed_server = embed_health is not None and embed_health_ready(embed_health)
    ollama = tags is not None
    vlm_model = context.settings.vlm.model
    vlm_model_present = tags is not None and vlm_model in vlm_models_from_tags(tags)
    asr_enabled = context.settings.asr.enabled
    asr_client = getattr(context.models, "asr_client", None)
    asr_health = (
        await _get(asr_client, "/health") if (asr_enabled and asr_client is not None) else None
    )
    asr = asr_health is not None
    asr_model = context.settings.asr.model if asr_enabled else None
    asr_model_present = asr_health is not None and asr_health_ready(asr_health)
    index_version = compute_index_version(
        context.settings,
        caption_prompt_version=context.models.caption_prompt_version,
    )
    status_ok = qdrant and embed_server and vlm_model_present
    return HealthResponse(
        status="ok" if status_ok else "degraded",
        qdrant=qdrant,
        embed_server=embed_server,
        ollama=ollama,
        vlm_model=vlm_model,
        vlm_model_present=vlm_model_present,
        asr_enabled=asr_enabled,
        asr=asr,
        asr_model=asr_model,
        asr_model_present=asr_model_present,
        index_version=index_version,
    )
