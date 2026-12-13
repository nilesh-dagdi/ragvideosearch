"""Indexing background tasks with timeouts, requeue, and metrics."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta

import structlog

from sceneseek.config import IndexConfig, get_settings
from sceneseek.deps import AppContext, build_context, build_indexer
from sceneseek.domain.errors import IndexingError
from sceneseek.metrics import ACTIVE_JOBS, observe_index
from sceneseek.models.preflight import ensure_models_ready
from sceneseek.pipeline.indexing import IndexingResult

logger = structlog.get_logger("sceneseek.worker")


def resolve_index_timeout(index: IndexConfig, duration_s: float) -> float:
    """Return the indexing budget for a video.

    An explicit positive ``timeout_s`` wins. A value of ``0`` scales the budget
    with the source duration so multi-hour videos are not killed mid-index,
    while short clips keep the minimum budget.
    """
    if index.timeout_s > 0:
        return index.timeout_s
    return max(
        index.min_timeout_s,
        duration_s * index.timeout_factor + index.timeout_grace_s,
    )


async def index_with_context(context: AppContext, video_id: str) -> IndexingResult:
    """Index using an existing application context (API background task).

    Wrapped in ``asyncio.timeout`` so a hung job (model server, ffmpeg, Qdrant)
    cannot run forever; on timeout the row is marked ``failed``.
    """
    await ensure_models_ready(
        context.settings,
        vlm_client=context.models.vlm_client,
        embed_client=context.models.embed_client,
        asr_client=getattr(context.models, "asr_client", None),
    )
    timeout_s = context.settings.index.timeout_s
    if timeout_s <= 0:
        row = await context.metadata.get_video(video_id)
        duration_s = row.duration_s if row is not None else 0.0
        timeout_s = resolve_index_timeout(context.settings.index, duration_s)
    started = time.perf_counter()
    ACTIVE_JOBS.inc()
    try:
        async with asyncio.timeout(timeout_s):
            result = await build_indexer(context).index(video_id)
    except TimeoutError as exc:
        observe_index("failed", time.perf_counter() - started, done=0, failed=0)
        await context.metadata.update_video(
            video_id,
            status="failed",
            error=f"indexing timed out after {timeout_s:.0f}s",
        )
        raise IndexingError(f"indexing timed out for {video_id}") from exc
    else:
        observe_index(
            result.status,
            time.perf_counter() - started,
            done=result.segments_done,
            failed=result.segments_failed,
        )
        return result
    finally:
        ACTIVE_JOBS.dec()


async def requeue_stuck_jobs(context: AppContext) -> list[str]:
    """Mark abandoned jobs back to ``queued`` so they get retried on startup."""
    before = datetime.now(UTC) - timedelta(seconds=context.settings.index.requeue_stale_s)
    stuck = await context.metadata.list_stuck_videos(before)
    ids: list[str] = []
    for row in stuck:
        await context.metadata.update_video(row.id, status="queued", error=None)
        ids.append(row.id)
        logger.info("requeued_stuck_job", video_id=row.id, previous_status=row.status)
    return ids


async def run_indexing(video_id: str) -> IndexingResult:
    """Standalone task that builds and tears down its own context (CLI/worker)."""
    settings = get_settings()
    context = await build_context(settings)
    try:
        return await index_with_context(context, video_id)
    finally:
        await context.aclose()
