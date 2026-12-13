from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from sceneseek.domain.errors import ModelNotFoundError
from sceneseek.pipeline.indexing import Indexer


class FlakyChunk:
    def __init__(self, fail_batches: list[list[int]]) -> None:
        self._fail_batches = fail_batches
        self.calls: list[list[int]] = []

    async def __call__(self, video_id: str, batch: Any) -> tuple[int, int]:
        indices = [segment.index for segment in batch]
        self.calls.append(indices)
        if indices in self._fail_batches:
            raise RuntimeError("boom")
        return len(indices), 0


class ModelMissingChunk:
    async def __call__(self, video_id: str, batch: Any) -> tuple[int, int]:
        raise ModelNotFoundError("model missing")


def _indexer(chunk: Any) -> Indexer:
    indexer = Indexer.__new__(Indexer)

    async def process(video_id: str, batch: Any) -> tuple[int, int]:
        return await chunk(video_id, batch)

    indexer._process_batch_once = process  # type: ignore[method-assign]
    return indexer


def _segments(count: int) -> list[Any]:
    return [SimpleNamespace(index=index) for index in range(count)]


@pytest.mark.asyncio
async def test_failed_chunk_is_split_and_retried() -> None:
    chunk = FlakyChunk([[0, 1, 2, 3]])
    indexer = _indexer(chunk)

    done, failed = await indexer._process_batch("video", _segments(4))

    assert (done, failed) == (4, 0)
    assert chunk.calls == [[0, 1, 2, 3], [0, 1], [2, 3]]


@pytest.mark.asyncio
async def test_single_failing_segment_is_not_retried_forever() -> None:
    chunk = FlakyChunk([[0]])
    indexer = _indexer(chunk)

    done, failed = await indexer._process_batch("video", _segments(1))

    assert (done, failed) == (0, 1)
    assert chunk.calls == [[0]]


@pytest.mark.asyncio
async def test_missing_model_aborts_instead_of_splitting() -> None:
    indexer = _indexer(ModelMissingChunk())

    with pytest.raises(ModelNotFoundError):
        await indexer._process_batch("video", _segments(4))


@pytest.mark.asyncio
async def test_split_survives_repeated_failures_on_one_half() -> None:
    chunk = FlakyChunk([[0, 1, 2, 3], [0, 1]])
    indexer = _indexer(chunk)

    done, failed = await indexer._process_batch("video", _segments(4))

    assert (done, failed) == (4, 0)
    assert chunk.calls == [[0, 1, 2, 3], [0, 1], [0], [1], [2, 3]]
