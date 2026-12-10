from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import AsyncQdrantClient

from sceneseek.config import Settings, get_settings, load_settings
from sceneseek.domain.models import Caption, SegmentFrames
from sceneseek.ingest.probe import probe_video
from sceneseek.models.fakes import FakeCaptioner, FakeImageEmbedder, FakeTextEmbedder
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
    captioner: CountingCaptioner
    indexer: Indexer
    video_id: str


async def _file_chunks(path: Path) -> AsyncIterator[bytes]:
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 16):
            yield chunk


async def _make_env(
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
    )
    settings.ensure_dirs()

    base = get_settings()
    client = AsyncQdrantClient(url=base.qdrant.url)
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
    captioner = CountingCaptioner(FakeCaptioner(fail_indices=fail_indices))
    indexer = Indexer(
        settings,
        metadata=metadata,
        vectors=vectors,
        files=files,
        image_embedder=FakeImageEmbedder(dim=8),
        text_embedder=FakeTextEmbedder(dim=4),
        captioner=captioner,
        caption_prompt_version="test-caption-v1",
    )
    return Env(
        settings=settings,
        files=files,
        metadata=metadata,
        vectors=vectors,
        captioner=captioner,
        indexer=indexer,
        video_id=video_id,
    )


async def _cleanup(env: Env) -> None:
    await env.vectors.delete_collections()
    await env.vectors.aclose()
    env.metadata.close()


@pytest.mark.asyncio
async def test_index_is_idempotent_and_uses_caption_cache(
    tmp_path: Path, sample_video: Path
) -> None:
    env = await _make_env(tmp_path, sample_video)
    try:
        first = await env.indexer.index(env.video_id)
        assert first.status == "ready"
        assert first.segments_total == first.segments_done > 0
        assert first.segments_failed == 0
        assert env.captioner.calls == first.segments_total

        assert (
            await env.vectors.count_segments(
                video_id=env.video_id, index_version=first.index_version
            )
            == first.segments_total
        )
        assert await env.vectors.count_frames(video_id=env.video_id) == 0

        row = await env.metadata.get_video(env.video_id)
        assert row is not None
        assert row.status == "ready"
        assert row.index_version == first.index_version
        segments = await env.metadata.list_segments(env.video_id)
        assert len(segments) == first.segments_total

        hits = await env.vectors.search_segments(
            visual=np.ones(8, dtype=np.float32),
            caption=np.ones(4, dtype=np.float32),
            limit=10,
            video_id=env.video_id,
            index_version=first.index_version,
        )
        assert len(hits) == first.segments_total
        assert all(hit.caption is not None for hit in hits)

        calls_before = env.captioner.calls
        second = await env.indexer.index(env.video_id)
        assert second.status == "ready"
        assert second.segments_done == first.segments_done
        assert env.captioner.calls == calls_before
        assert (
            await env.vectors.count_segments(
                video_id=env.video_id, index_version=second.index_version
            )
            == first.segments_total
        )
    finally:
        await _cleanup(env)


@pytest.mark.asyncio
async def test_per_frame_mode_writes_frame_vectors(tmp_path: Path, sample_video: Path) -> None:
    env = await _make_env(tmp_path, sample_video, vector_mode="per_frame")
    try:
        result = await env.indexer.index(env.video_id)
        assert result.status == "ready"
        expected_frames = result.segments_done * env.settings.segmentation.frames_per_segment
        assert (
            await env.vectors.count_frames(
                video_id=env.video_id, index_version=result.index_version
            )
            == expected_frames
        )
        hits = await env.vectors.search_frames(
            visual=np.ones(8, dtype=np.float32),
            limit=5,
            video_id=env.video_id,
            index_version=result.index_version,
        )
        assert len(hits) == 5
    finally:
        await _cleanup(env)


@pytest.mark.asyncio
async def test_failure_ratio_fails_video(tmp_path: Path, sample_video: Path) -> None:
    env = await _make_env(tmp_path, sample_video, max_failed_ratio=0.0, fail_indices={0})
    try:
        result = await env.indexer.index(env.video_id)
        assert result.status == "failed"
        assert result.segments_failed == 1
        assert result.segments_done == result.segments_total - 1

        row = await env.metadata.get_video(env.video_id)
        assert row is not None
        assert row.status == "failed"
        assert row.error is not None
        assert (
            await env.vectors.count_segments(
                video_id=env.video_id, index_version=result.index_version
            )
            == result.segments_done
        )
    finally:
        await _cleanup(env)
