"""Shared helper for integration tests: a fully wired indexing environment."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
from qdrant_client import AsyncQdrantClient

from sceneseek.config import Settings, get_settings, load_settings
from sceneseek.domain.models import Caption, SegmentFrames
from sceneseek.ingest.probe import probe_video
from sceneseek.models.fakes import (
    FakeCaptioner,
    FakeImageEmbedder,
    FakeReranker,
    FakeTextEmbedder,
)
from sceneseek.pipeline.indexing import Indexer
from sceneseek.store.files import FileStore
from sceneseek.store.metadata import MetadataStore, VideoRow
from sceneseek.store.vector import QdrantVectorStore


class CountingCaptioner:
    def __init__(self, inner: FakeCaptioner) -> None:
        self._inner = inner
        self.calls = 0

    async def caption(self, segments: Sequence[SegmentFrames]) -> list[Caption | None]:
        self.calls += len(segments)
        return await self._inner.caption(segments)


@dataclass
class Env:
    settings: Settings
    files: FileStore
    metadata: MetadataStore
    vectors: QdrantVectorStore
    image_embedder: FakeImageEmbedder
    text_embedder: FakeTextEmbedder
    reranker: FakeReranker
    captioner: CountingCaptioner
    indexer: Indexer
    video_id: str


async def _file_chunks(path: Path) -> AsyncIterator[bytes]:
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 16):
            yield chunk


async def make_index_env(
    tmp_path: Path,
    sample_video: Path,
    *,
    vector_mode: str = "mean",
    max_failed_ratio: float = 0.2,
    fail_indices: set[int] | None = None,
) -> Env:
    settings = load_settings(
        paths={"data_dir": str(tmp_path)},
        segmentation={"vector_mode": vector_mode},
        index={"max_failed_ratio": max_failed_ratio},
        # Tests exercise plumbing, not calibrated thresholds; disable the
        # precision gates so deterministic fake vectors still return hits.
        search={
            "speech_enabled": False,
            "visual_min_score": 0.0,
            "caption_min_score": 0.0,
            "min_score": 0.0,
            "rerank_min_prob": 0.0,
        },
    )
    settings.ensure_dirs()

    base = get_settings()
    client = AsyncQdrantClient(url=base.qdrant.url, timeout=30)
    try:
        await client.get_collections()
    except Exception as exc:  # pragma: no cover - environment dependent
        await client.close()
        pytest.skip(f"qdrant not reachable: {exc}")

    suffix = uuid.uuid4().hex[:8]
    vectors = QdrantVectorStore(
        base.qdrant.url,
        segments_collection=f"segments_idx_{suffix}",
        frames_collection=f"frames_idx_{suffix}",
        client=client,
    )
    metadata = MetadataStore(settings.db_path)
    files = FileStore(
        settings.data_dir,
        allowed_ext=settings.limits.allowed_ext,
        max_bytes=settings.limits.max_upload_mb * 1024 * 1024,
    )
    stored = await files.save_video(_file_chunks(sample_video), sample_video.name)
    meta = probe_video(stored.path, settings.clips.ffmpeg_dir)
    video_id = stored.id
    await metadata.add_video(
        VideoRow(
            id=video_id,
            filename=sample_video.name,
            path=files.relative(stored.path),
            duration_s=meta.duration_s,
            fps=meta.fps,
            width=meta.width,
            height=meta.height,
        )
    )
    image_embedder = FakeImageEmbedder(dim=8)
    text_embedder = FakeTextEmbedder(dim=4)
    reranker = FakeReranker()
    captioner = CountingCaptioner(FakeCaptioner(fail_indices=fail_indices))
    indexer = Indexer(
        settings,
        metadata=metadata,
        vectors=vectors,
        files=files,
        image_embedder=image_embedder,
        text_embedder=text_embedder,
        captioner=captioner,
        caption_prompt_version="test-caption-v1",
    )
    return Env(
        settings=settings,
        files=files,
        metadata=metadata,
        vectors=vectors,
        image_embedder=image_embedder,
        text_embedder=text_embedder,
        reranker=reranker,
        captioner=captioner,
        indexer=indexer,
        video_id=video_id,
    )


async def cleanup_env(env: Env) -> None:
    await env.vectors.delete_collections()
    await env.vectors.aclose()
    env.metadata.close()
