"""Indexing background tasks."""

from __future__ import annotations

from sceneseek.config import get_settings
from sceneseek.deps import AppContext, build_context, build_indexer
from sceneseek.pipeline.indexing import IndexingResult


async def index_with_context(context: AppContext, video_id: str) -> IndexingResult:
    """Index using an existing application context (API background task)."""
    return await build_indexer(context).index(video_id)


async def run_indexing(video_id: str) -> IndexingResult:
    """Standalone task that builds and tears down its own context (CLI/worker)."""
    settings = get_settings()
    context = await build_context(settings)
    try:
        return await index_with_context(context, video_id)
    finally:
        await context.aclose()
