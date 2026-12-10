"""Indexing background task."""

from __future__ import annotations

from sceneseek.config import get_settings
from sceneseek.deps import build_context
from sceneseek.pipeline.indexing import Indexer, IndexingResult


async def run_indexing(video_id: str) -> IndexingResult:
    settings = get_settings()
    context = await build_context(settings)
    try:
        indexer = Indexer(
            settings,
            metadata=context.metadata,
            vectors=context.vectors,
            files=context.files,
            image_embedder=context.models.image_embedder,
            text_embedder=context.models.text_embedder,
            captioner=context.models.captioner,
            caption_prompt_version=context.models.caption_prompt_version,
        )
        return await indexer.index(video_id)
    finally:
        await context.aclose()
