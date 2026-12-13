from __future__ import annotations

import uuid
from collections.abc import AsyncIterator

import numpy as np
import pytest
from numpy.typing import NDArray
from qdrant_client import AsyncQdrantClient

from sceneseek.config import get_settings
from sceneseek.ids import speech_chunk_id
from sceneseek.store.vector import QdrantVectorStore, SpeechPoint


def _array(values: list[float]) -> NDArray[np.float32]:
    return np.asarray(values, dtype=np.float32)


def _point(video_id: str, index: int, vector: list[float], text: str) -> SpeechPoint:
    return SpeechPoint(
        video_id=video_id,
        chunk_id=speech_chunk_id(video_id, index, "sp-v1"),
        index=index,
        start_s=float(index),
        end_s=float(index) + 1.0,
        index_version="sp-v1",
        text=text,
        lang="en",
        vector=_array(vector),
    )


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
        segments_collection=f"segments_sp_{suffix}",
        frames_collection=f"frames_sp_{suffix}",
        speech_collection=f"speech_sp_{suffix}",
        client=client,
    )
    await store.ensure_speech(text_dim=3)
    yield store
    await store.delete_collections()
    await store.aclose()


@pytest.mark.asyncio
async def test_speech_upsert_search_and_delete(store: QdrantVectorStore) -> None:
    points = [
        _point("v1", 0, [1, 0, 0], "the quick brown fox"),
        _point("v2", 0, [0, 1, 0], "a different sentence"),
    ]
    await store.upsert_speech(points)
    assert await store.count_speech() == 2

    hits = await store.search_speech(vector=_array([1, 0, 0]), limit=2)
    assert hits[0].chunk_id == speech_chunk_id("v1", 0, "sp-v1")
    assert hits[0].text == "the quick brown fox"

    filtered = await store.search_speech(vector=_array([0, 1, 0]), limit=2, video_id="v2")
    assert {hit.video_id for hit in filtered} == {"v2"}

    await store.delete_video("v1")
    assert await store.count_speech(video_id="v1") == 0
