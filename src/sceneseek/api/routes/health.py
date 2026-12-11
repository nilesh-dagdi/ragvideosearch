"""Liveness/readiness endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request
from starlette.responses import Response

from sceneseek.api.deps import get_context
from sceneseek.api.schemas import HealthResponse
from sceneseek.metrics import metrics_response
from sceneseek.models.http import RemoteHttpClient
from sceneseek.pipeline.indexing import compute_index_version

router = APIRouter(tags=["health"])


@router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return metrics_response()


async def _check(client: RemoteHttpClient, path: str) -> bool:
    try:
        await client.get_json(path)
    except Exception:
        return False
    return True


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    context = get_context(request)
    qdrant = await context.vectors.ping()
    embed_server = await _check(context.models.embed_client, "/health")
    ollama = await _check(context.models.vlm_client, "/api/tags")
    index_version = compute_index_version(
        context.settings,
        caption_prompt_version=context.models.caption_prompt_version,
    )
    return HealthResponse(
        status="ok" if qdrant and embed_server and ollama else "degraded",
        qdrant=qdrant,
        embed_server=embed_server,
        ollama=ollama,
        index_version=index_version,
    )
