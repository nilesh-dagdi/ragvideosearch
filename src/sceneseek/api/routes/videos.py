"""Video upload, listing, status, and deletion."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from fastapi import APIRouter, BackgroundTasks, File, Request, Response, UploadFile, status

from sceneseek.api.deps import IndexRunner, get_context, get_index_runner
from sceneseek.api.schemas import VideoCreateResponse, VideoOut
from sceneseek.deps import AppContext
from sceneseek.domain.errors import NotFoundError, UnsupportedMediaError
from sceneseek.ingest.probe import probe_video
from sceneseek.store.metadata import VideoRow

router = APIRouter(tags=["videos"])


async def _read_upload(upload: UploadFile) -> AsyncIterator[bytes]:
    while chunk := await upload.read(1 << 20):
        yield chunk


async def _run_index(context: AppContext, video_id: str, runner: IndexRunner) -> None:
    await runner(context, video_id)


@router.post("/videos", status_code=status.HTTP_202_ACCEPTED, response_model=VideoCreateResponse)
async def upload_video(
    request: Request,
    background: BackgroundTasks,
    file: UploadFile = File(...),
) -> VideoCreateResponse:
    context = get_context(request)
    content_type = file.content_type or ""
    if content_type and not (
        content_type.startswith("video/") or content_type == "application/octet-stream"
    ):
        raise UnsupportedMediaError(f"unsupported content type: {content_type}")

    filename = file.filename or "upload"
    stored = await context.files.save_video(_read_upload(file), filename)
    relative = context.files.relative(stored.path)
    try:
        meta = await asyncio.to_thread(probe_video, stored.path, context.settings.clips.ffmpeg_dir)
    except BaseException:
        context.files.delete(relative)
        raise

    row = VideoRow(
        id=stored.id,
        filename=filename,
        path=relative,
        duration_s=meta.duration_s,
        fps=meta.fps,
        width=meta.width,
        height=meta.height,
        status="queued",
    )
    await context.metadata.add_video(row)
    background.add_task(_run_index, context, row.id, get_index_runner(request))
    return VideoCreateResponse(video_id=row.id)


@router.get("/videos", response_model=list[VideoOut])
async def list_videos(request: Request) -> list[VideoOut]:
    context = get_context(request)
    rows = await context.metadata.list_videos()
    return [VideoOut.model_validate(row) for row in rows]


@router.get("/videos/{video_id}", response_model=VideoOut)
async def get_video(request: Request, video_id: str) -> VideoOut:
    context = get_context(request)
    row = await context.metadata.get_video(video_id)
    if row is None:
        raise NotFoundError(f"video {video_id} not found")
    return VideoOut.model_validate(row)


@router.delete("/videos/{video_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_video(request: Request, video_id: str) -> Response:
    context = get_context(request)
    row = await context.metadata.get_video(video_id)
    if row is None:
        raise NotFoundError(f"video {video_id} not found")

    clips = await context.metadata.list_clips(video_id)
    await context.vectors.delete_video(video_id)
    for clip in clips:
        context.files.delete(clip.path)
    context.files.delete(row.path)
    await context.metadata.delete_video(video_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
