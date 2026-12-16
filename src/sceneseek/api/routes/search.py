"""Search endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request

from sceneseek.api.deps import get_context
from sceneseek.api.schemas import SearchRequest, SearchResponse
from sceneseek.deps import build_search_engine
from sceneseek.domain.errors import NotFoundError
from sceneseek.pipeline.indexing import compute_index_version

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
async def search(request: Request, body: SearchRequest) -> SearchResponse:
    context = get_context(request)
    version = compute_index_version(
        context.settings,
        caption_prompt_version=context.models.caption_prompt_version,
    )
    if body.video_id is not None:
        row = await context.metadata.get_video(body.video_id)
        if row is None:
            raise NotFoundError(f"video {body.video_id} not found")
        version = row.index_version or version

    engine = build_search_engine(context, version)
    hits = await engine.search(
        body.query,
        video_id=body.video_id,
        top_k=body.top_k,
        rerank=body.rerank,
        channels=body.channels,
        debug=body.debug,
    )
    return SearchResponse(query=body.query, results=hits)
