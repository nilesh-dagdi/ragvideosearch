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
        self.segment_count_override: int | None = None
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def search_segments(self, **kwargs: Any) -> list[SegmentHit]:
        self.calls.append(("search_segments", kwargs))
        return list(self.fused)

    async def search_segments_by(self, *, using: str, **kwargs: Any) -> list[SegmentHit]:
        self.calls.append((f"search_segments_by:{using}", kwargs))
        return list(self.visual if using == "visual" else self.caption)

    async def search_frames(self, **kwargs: Any) -> list[FrameHit]:
        self.calls.append(("search_frames", kwargs))
        return list(self.frames)

    async def count_segments(self, **_: Any) -> int:
        if self.segment_count_override is not None:
            return self.segment_count_override
        return max(len(self.fused), len(self.visual), len(self.caption))

    async def count_frames(self, **_: Any) -> int:
        return len(self.frames)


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
    for hit in hits:
        steps = [step.step for step in hit.breakdown]
        assert "2. Visual cosine (SigLIP)" in steps
        assert "6. Retrieval score" in steps
        assert hit.breakdown[-1].value == pytest.approx(hit.score)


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


def _engine_and_vectors() -> tuple[SearchEngine, StubVectors]:
    engine = _engine()
    vectors = StubVectors()
    engine._vectors = vectors  # type: ignore[assignment]
    return engine, vectors


async def test_exact_mode_scans_all_segments_with_thresholds() -> None:
    engine, vectors = _engine_and_vectors()
    vectors.segment_count_override = 800

    await engine.search("query", strategy="fusion", top_k=5)

    calls = dict(vectors.calls)
    fused_call = calls["search_segments"]
    assert fused_call["exact"] is True
    assert fused_call["limit"] == 800
    assert fused_call["visual_threshold"] == pytest.approx(engine._settings.search.visual_min_score)
    assert fused_call["caption_threshold"] == pytest.approx(
        engine._settings.search.caption_min_score
    )
    visual_call = calls["search_segments_by:visual"]
    assert visual_call["exact"] is True
    assert visual_call["limit"] == 800
    assert visual_call["score_threshold"] == pytest.approx(engine._settings.search.visual_min_score)
    caption_call = calls["search_segments_by:caption"]
    assert caption_call["score_threshold"] == pytest.approx(
        engine._settings.search.caption_min_score
    )


async def test_candidate_mode_falls_back_to_deep_ann_above_threshold() -> None:
    engine, vectors = _engine_and_vectors()
    vectors.segment_count_override = engine._settings.search.candidate_exact_max_segments + 1

    await engine.search("query", strategy="fusion", top_k=5)

    call = dict(vectors.calls)["search_segments"]
    assert call["exact"] is False
    assert call["limit"] == engine._settings.search.candidate_deep_k


async def test_exact_candidate_step_is_logged() -> None:
    engine, vectors = _engine_and_vectors()
    vectors.segment_count_override = 800

    hits = await engine.search("query", strategy="fusion", top_k=5)

    step = hits[0].breakdown[0]
    assert step.inputs["exact"] == 1.0
    assert step.inputs["segments_scanned"] == 800.0
    assert "exact scan of 800 segments" in step.formula


async def test_per_frame_exact_scan_uses_frame_count() -> None:
    engine, vectors = _engine_and_vectors()
    vectors.segment_count_override = 800

    await engine.search("query", strategy="per_frame", top_k=5)

    call = dict(vectors.calls)["search_frames"]
    assert call["exact"] is True
    assert call["limit"] == len(vectors.frames)
    assert call["score_threshold"] == pytest.approx(engine._settings.search.visual_min_score)


def test_rerank_count_defaults_to_thirty() -> None:
    assert load_settings().search.rerank_count == 30
