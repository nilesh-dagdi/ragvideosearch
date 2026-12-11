"""Clip streaming endpoint (supports HTTP Range via FileResponse)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse

from sceneseek.api.deps import get_context
from sceneseek.clips.cutter import ClipCutter
from sceneseek.metrics import observe_clip

router = APIRouter(tags=["clips"])


@router.get("/clips/{video_id}")
async def get_clip(
    request: Request,
    video_id: str,
    start: Annotated[float, Query(ge=0.0)],
    end: Annotated[float, Query(gt=0.0)],
) -> FileResponse:
    context = get_context(request)
    cutter = ClipCutter(context.settings, files=context.files, metadata=context.metadata)
    result = await cutter.cut(video_id, start, end)
    observe_clip(result.cached)
    return FileResponse(
        result.path,
        media_type="video/mp4",
        filename=f"{video_id[:8]}_{result.start_s:.1f}_{result.end_s:.1f}.mp4",
    )
