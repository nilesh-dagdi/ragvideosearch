from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import numpy as np
import pytest
from numpy.typing import NDArray
from qdrant_client import AsyncQdrantClient

from sceneseek.config import get_settings
from sceneseek.domain.errors import StorageError
from sceneseek.domain.models import Caption, caption_text
from sceneseek.store.vector import FramePoint, QdrantVectorStore, SegmentPoint


def _point(
    video_id: str,
    index: int,
    visual: list[float],
    caption_vec: list[float],
    summary: str,
) -> SegmentPoint:
    caption = Caption(summary=summary, tags=[summary])
    segment_id = f"{video_id}-{index}"
    return SegmentPoint(
        video_id=video_id,
        segment_id=segment_id,
        index=index,
        start_s=float(index),
        end_s=float(index + 1),
        index_version="v1-test",
        vector_mode="mean",
        caption=caption,
        caption_text=caption_text(caption),
        visual=_array(visual),
        caption_vector=_array(caption_vec),
    )


def _array(values: list[float]) -> NDArray[np.float32]:
    return np.asarray(values, dtype=np.float32)


@pytest.fixture
async def store() -> AsyncIterator[QdrantVectorStore]:
    settings = get_settings()
    suffix = uuid.uuid4().hex[:8]
    client = AsyncQdrantClient(url=settings.qdrant.url, timeout=30)
    try:
        await client.get_collections()
    except Exception as exc:  # pragma: no cover - environment dependent
        await client.close()
        pytest.skip(f"qdrant not reachable at {settings.qdrant.url}: {exc}")
    store = QdrantVectorStore(
        settings.qdrant.url,
        segments_collection=f"segments_test_{suffix}",
        frames_collection=f"frames_test_{suffix}",
        client=client,
    )
    await store.ensure_collections(visual_dim=4, text_dim=3)
    yield store
    await store.delete_collections()
    await store.aclose()


@pytest.mark.asyncio
async def test_idempotent_upsert_and_filtered_search(store: QdrantVectorStore) -> None:
    points = [
        _point("v1", 0, [1, 0, 0, 0], [0, 1, 0], "red"),
        _point("v2", 0, [0, 1, 0, 0], [1, 0, 0], "blue"),
        _point("v2", 1, [0, 0, 1, 0], [0, 0, 1], "green"),
    ]
    await store.upsert_segments(points)
    await store.upsert_segments(points)
    assert await store.count_segments() == 3

    hits = await store.search_segments(
        visual=_array([1, 0, 0, 0]),
        caption=_array([0, 1, 0]),
        limit=5,
    )
    assert hits[0].segment_id == "v1-0"
    assert hits[0].caption is not None
    assert hits[0].caption.summary == "red"

    filtered = await store.search_segments(
        visual=_array([1, 0, 0, 0]),
        caption=_array([1, 0, 0]),
        limit=5,
        video_id="v2",
    )
    assert filtered
    assert {hit.video_id for hit in filtered} == {"v2"}


@pytest.mark.asyncio
async def test_rrf_fusion_returns_both_modalities(store: QdrantVectorStore) -> None:
    await store.upsert_segments(
        [
            _point("v1", 0, [1, 0, 0, 0], [0, 1, 0], "visual-match"),
            _point("v2", 0, [0, 1, 0, 0], [1, 0, 0], "caption-match"),
            _point("v2", 1, [0, 0, 0, 1], [0, 0, 1], "unrelated"),
        ]
    )

    hits = await store.search_segments(
        visual=_array([1, 0, 0, 0]),
        caption=_array([1, 0, 0]),
        limit=3,
    )

    ids = {hit.segment_id for hit in hits}
    assert {"v1-0", "v2-0"} <= ids
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_exact_threshold_recall_keeps_low_ranked_candidate(store: QdrantVectorStore) -> None:
    points = [_point("v1", index, [1, 0, 0, 0], [1, 0, 0], f"top-{index}") for index in range(30)]
    points.append(_point("v1", 30, [0.5, 0.866, 0, 0], [0, 1, 0], "rank-31"))
    await store.upsert_segments(points)

    capped = await store.search_segments(
        visual=_array([1, 0, 0, 0]),
        caption=_array([1, 0, 0]),
        limit=30,
        exact=True,
        visual_threshold=0.10,
        caption_threshold=0.50,
    )
    assert "v1-30" not in {hit.segment_id for hit in capped}

    exhaustive = await store.search_segments(
        visual=_array([1, 0, 0, 0]),
        caption=_array([1, 0, 0]),
        limit=31,
        exact=True,
        visual_threshold=0.10,
        caption_threshold=0.50,
    )
    assert "v1-30" in {hit.segment_id for hit in exhaustive}

    visual_only = await store.search_segments_by(
        using="visual",
        vector=_array([1, 0, 0, 0]),
        limit=31,
        exact=True,
        score_threshold=0.10,
    )
    assert "v1-30" in {hit.segment_id for hit in visual_only}


@pytest.mark.asyncio
async def test_frames_upsert_search_and_delete(store: QdrantVectorStore) -> None:
    await store.upsert_frames(
        [
            FramePoint("v1", "v1-0", 0, 0.5, "v1-test", _array([1, 0, 0, 0])),
            FramePoint("v1", "v1-0", 0, 1.0, "v1-test", _array([0, 1, 0, 0])),
        ]
    )
    assert await store.count_frames(video_id="v1") == 2

    hits = await store.search_frames(visual=_array([1, 0, 0, 0]), limit=2)
    assert hits
    assert hits[0].frame_ts == 0.5

    exact_hits = await store.search_frames(
        visual=_array([1, 0, 0, 0]),
        limit=2,
        exact=True,
        score_threshold=0.5,
    )
    assert exact_hits
    assert exact_hits[0].frame_ts == 0.5

    await store.delete_video("v1")
    assert await store.count_frames(video_id="v1") == 0


@pytest.mark.asyncio
async def test_dim_mismatch_raises(store: QdrantVectorStore) -> None:
    with pytest.raises(StorageError):
        await store.ensure_dims(visual_dim=4, text_dim=99)
    await store.ensure_dims(visual_dim=4, text_dim=3)
