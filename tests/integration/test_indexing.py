from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.integration.index_env import cleanup_env, make_index_env


@pytest.mark.asyncio
async def test_index_is_idempotent_and_uses_caption_cache(
    tmp_path: Path, sample_video: Path
) -> None:
    env = await make_index_env(tmp_path, sample_video)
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
        await cleanup_env(env)


@pytest.mark.asyncio
async def test_per_frame_mode_writes_frame_vectors(tmp_path: Path, sample_video: Path) -> None:
    env = await make_index_env(tmp_path, sample_video, vector_mode="per_frame")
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
        await cleanup_env(env)


@pytest.mark.asyncio
async def test_failure_ratio_fails_video(tmp_path: Path, sample_video: Path) -> None:
    env = await make_index_env(tmp_path, sample_video, max_failed_ratio=0.0, fail_indices={0})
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
        await cleanup_env(env)
