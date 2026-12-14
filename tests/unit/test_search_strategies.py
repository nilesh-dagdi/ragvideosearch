from __future__ import annotations

from typing import Any

import pytest

from sceneseek.config import load_settings
from sceneseek.models.fakes import FakeImageEmbedder, FakeReranker, FakeTextEmbedder
from sceneseek.pipeline.search import SearchEngine
from sceneseek.store.metadata import SegmentRow
from sceneseek.store.vector import FrameHit, SegmentHit


def _hit(segment_id: str, score: float, index: int = 0) -> SegmentHit:
    return SegmentHit(
        segment_id=segment_id,
        video_id="video-1",
        index=index,
        start_s=float(index * 4),
        end_s=float(index * 4 + 4),
        score=score,
        caption=None,
    )


class StubVectors:
    def __init__(self) -> None:
        self.fused = [_hit("seg-a", 0.9), _hit("seg-b", 0.5, 2)]
        self.visual = [_hit("seg-a", 0.8), _hit("seg-b", 0.7, 2)]
        self.caption = [_hit("seg-b", 0.95, 2), _hit("seg-a", 0.2)]
        self.frames = [
            FrameHit("video-1", "seg-a", 0, 1.0, 0.6),
            FrameHit("video-1", "seg-a", 0, 3.0, 0.85),
            FrameHit("video-1", "seg-b", 2, 9.0, 0.4),
        ]

    async def search_segments(self, **_: Any) -> list[SegmentHit]:
        return list(self.fused)

    async def search_segments_by(self, *, using: str, **_: Any) -> list[SegmentHit]:
        return list(self.visual if using == "visual" else self.caption)

    async def search_frames(self, **_: Any) -> list[FrameHit]:
        return list(self.frames)


class StubMetadata:
    async def list_segments(self, video_id: str) -> list[SegmentRow]:
        return [
            SegmentRow(
                id="seg-a",
                video_id=video_id,
                idx=0,
                start_s=0.0,
                end_s=4.0,
                caption_json='{"summary": "row a"}',
            ),
            SegmentRow(
                id="seg-b",
                video_id=video_id,
                idx=2,
                start_s=8.0,
                end_s=12.0,
                caption_json=None,
            ),
        ]


def _engine() -> SearchEngine:
    settings = load_settings(
        search={
            "rerank": False,
            "speech_enabled": False,
            # Strategy mechanics are independent of calibrated precision gates.
            "visual_min_score": 0.0,
            "caption_min_score": 0.0,
            "min_score": 0.0,
        }
    )
    return SearchEngine(
        settings,
        metadata=StubMetadata(),  # type: ignore[arg-type]
        vectors=StubVectors(),  # type: ignore[arg-type]
        image_embedder=FakeImageEmbedder(8),
        text_embedder=FakeTextEmbedder(4),
        reranker=FakeReranker(),
        index_version="test",
    )


async def test_visual_only_strategy() -> None:
    hits = await _engine().search("query", strategy="visual")
    assert [hit.segment_id for hit in hits] == ["seg-a", "seg-b"]
    assert all(hit.matched_by == ["visual"] for hit in hits)


async def test_caption_only_strategy() -> None:
    hits = await _engine().search("query", strategy="caption")
    assert [hit.segment_id for hit in hits] == ["seg-b", "seg-a"]
    assert all(hit.matched_by == ["caption"] for hit in hits)


async def test_per_frame_strategy_aggregates_best_frame() -> None:
    hits = await _engine().search("query", strategy="per_frame", top_k=5)
    assert [hit.segment_id for hit in hits] == ["seg-a", "seg-b"]
    assert hits[0].score >= hits[1].score
    assert hits[0].explain["visual"] >= hits[1].explain["visual"]
    assert hits[0].caption is not None
    assert hits[0].caption.summary == "row a"
    assert hits[0].matched_by == ["visual"]


async def test_per_frame_returns_empty_without_frame_points() -> None:
    engine = _engine()
    assert isinstance(engine, SearchEngine)
    vectors = StubVectors()
    vectors.frames = []
    engine._vectors = vectors  # type: ignore[assignment]
    hits = await engine.search("query", strategy="per_frame")
    assert hits == []


def test_search_rejects_invalid_candidate_k() -> None:
    with pytest.raises(ValueError):
        load_settings(search={"candidate_k": 0})
