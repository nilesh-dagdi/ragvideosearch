from __future__ import annotations

from pathlib import Path

import pytest

from sceneseek.domain.errors import NotFoundError
from sceneseek.store.metadata import (
    ClipRow,
    MetadataStore,
    SegmentRow,
    VideoRow,
)


@pytest.fixture
def store(tmp_path: Path) -> MetadataStore:
    store = MetadataStore(tmp_path / "meta.db")
    yield store
    store.close()


def _video(video_id: str = "v1") -> VideoRow:
    return VideoRow(
        id=video_id,
        filename="movie.mp4",
        path="videos/v1.mp4",
        duration_s=12.0,
        fps=25.0,
        width=320,
        height=240,
    )


@pytest.mark.asyncio
async def test_video_crud_and_progress(store: MetadataStore) -> None:
    await store.add_video(_video())

    fetched = await store.get_video("v1")
    assert fetched is not None
    assert fetched.status == "queued"

    updated = await store.update_video(
        "v1", status="ready", segments_total=4, segments_done=4, index_version="v1-abc"
    )
    assert updated.status == "ready"
    assert updated.segments_done == 4

    assert [video.id for video in await store.list_videos()] == ["v1"]


@pytest.mark.asyncio
async def test_update_rejects_unknown_field(store: MetadataStore) -> None:
    await store.add_video(_video())
    with pytest.raises(ValueError):
        await store.update_video("v1", bogus=1)


@pytest.mark.asyncio
async def test_update_missing_video_raises(store: MetadataStore) -> None:
    with pytest.raises(NotFoundError):
        await store.update_video("nope", status="failed")


@pytest.mark.asyncio
async def test_segments_merge_by_id(store: MetadataStore) -> None:
    await store.add_video(_video())
    row = SegmentRow(id="s1", video_id="v1", idx=0, start_s=0.0, end_s=1.0)
    await store.upsert_segment(row)
    await store.upsert_segment(
        SegmentRow(
            id="s1",
            video_id="v1",
            idx=0,
            start_s=0.0,
            end_s=1.0,
            caption_json='{"summary": "updated"}',
        )
    )

    segments = await store.list_segments("v1")
    assert len(segments) == 1
    assert segments[0].caption_json == '{"summary": "updated"}'


@pytest.mark.asyncio
async def test_delete_video_cascades(store: MetadataStore) -> None:
    await store.add_video(_video())
    await store.upsert_segments(
        [
            SegmentRow(id="s1", video_id="v1", idx=0, start_s=0.0, end_s=1.0),
            SegmentRow(id="s2", video_id="v1", idx=1, start_s=1.0, end_s=2.0),
        ]
    )
    await store.add_clip(
        ClipRow(id="c1", video_id="v1", start_s=0.0, end_s=1.0, path="clips/c1.mp4")
    )

    assert await store.delete_video("v1") is True
    assert await store.get_video("v1") is None
    assert await store.list_segments("v1") == []
    assert await store.list_clips("v1") == []
    assert await store.delete_video("v1") is False


@pytest.mark.asyncio
async def test_clip_roundtrip(store: MetadataStore) -> None:
    await store.add_video(_video())
    await store.add_clip(
        ClipRow(id="c1", video_id="v1", start_s=2.0, end_s=5.0, path="clips/c1.mp4")
    )

    clip = await store.get_clip("c1")
    assert clip is not None
    assert clip.end_s == 5.0
    assert [row.id for row in await store.list_clips("v1")] == ["c1"]
