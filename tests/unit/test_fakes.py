from __future__ import annotations

import numpy as np
import pytest

from sceneseek.domain.models import Frame, SegmentFrames
from sceneseek.models.base import Captioner, ImageEmbedder, Reranker, TextEmbedder
from sceneseek.models.fakes import (
    FakeCaptioner,
    FakeImageEmbedder,
    FakeReranker,
    FakeTextEmbedder,
)


def _segments(n: int = 3) -> list[SegmentFrames]:
    return [
        SegmentFrames(
            video_id="vid",
            index=i,
            start_s=float(i),
            end_s=float(i + 1),
            frames=(Frame(timestamp_s=float(i), image_jpeg=b"jpeg-%d" % i),),
        )
        for i in range(n)
    ]


def test_fakes_satisfy_protocols() -> None:
    assert isinstance(FakeImageEmbedder(), ImageEmbedder)
    assert isinstance(FakeTextEmbedder(), TextEmbedder)
    assert isinstance(FakeCaptioner(), Captioner)
    assert isinstance(FakeReranker(), Reranker)


async def test_image_embedder_shapes_and_normalization() -> None:
    embedder = FakeImageEmbedder(dim=8)
    images = [b"a", b"b", b"c"]
    matrix = await embedder.embed_images(images)
    assert matrix.shape == (3, 8)
    assert matrix.dtype == np.float32
    norms = np.linalg.norm(matrix, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    texts = await embedder.embed_text(["hello", "world"])
    assert texts.shape == (2, 8)


async def test_fake_embedding_is_deterministic() -> None:
    embedder = FakeImageEmbedder(dim=8)
    first = await embedder.embed_images([b"same"])
    second = await embedder.embed_images([b"same"])
    assert np.array_equal(first, second)


async def test_empty_input_returns_empty_matrix() -> None:
    embedder = FakeTextEmbedder(dim=4)
    matrix = await embedder.embed([])
    assert matrix.shape == (0, 4)


async def test_registered_vector_is_used() -> None:
    embedder = FakeImageEmbedder(dim=4)
    embedder.register_image(b"img", [1, 0, 0, 0])
    matrix = await embedder.embed_images([b"img"])
    assert np.allclose(matrix[0], [1, 0, 0, 0], atol=1e-5)

    text_embedder = FakeTextEmbedder(dim=4)
    text_embedder.register("query", [0, 1, 0, 0])
    vec = await text_embedder.embed(["query"])
    assert np.allclose(vec[0], [0, 1, 0, 0], atol=1e-5)


async def test_captioner_and_failures() -> None:
    captioner = FakeCaptioner(fail_indices={1})
    caps = await captioner.caption(_segments(3))
    assert len(caps) == 3
    assert caps[0] is not None
    assert caps[1] is None
    assert caps[2] is not None
    assert caps[0] is not None
    assert caps[0].people[0].emotion == "neutral"


async def test_reranker_range_and_forced_scores() -> None:
    reranker = FakeReranker()
    scores = await reranker.score("boy is sad", _segments(3))
    assert len(scores) == 3
    assert all(0.0 <= s <= 1.0 for s in scores)

    forced = FakeReranker(force_scores=[0.1, 0.9, 0.5])
    assert await forced.score("q", _segments(3)) == [0.1, 0.9, 0.5]


async def test_reranker_force_length_mismatch() -> None:
    with pytest.raises(ValueError):
        await FakeReranker(force_scores=[0.1]).score("q", _segments(3))
