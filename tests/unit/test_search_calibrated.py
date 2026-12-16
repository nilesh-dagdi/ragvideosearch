from __future__ import annotations

import io
from collections.abc import Sequence

import pytest
from PIL import Image

from sceneseek.config import load_settings
from sceneseek.domain.models import Frame, RerankJudgment, SegmentFrames
from sceneseek.ingest.frames import _select_diverse_frames
from sceneseek.models.fakes import FakeImageEmbedder, FakeTextEmbedder
from sceneseek.pipeline.calibration import (
    CalibrationParams,
    ModalityScore,
    calibrate_modality,
    fuse_modalities,
    robust_stats,
)
from sceneseek.pipeline.search import SearchEngine
from sceneseek.store.vector import SegmentHit


def _segment_hit(segment_id: str, index: int, score: float) -> SegmentHit:
    start = float(index * 3)
    return SegmentHit(
        video_id="video-1",
        segment_id=segment_id,
        index=index,
        start_s=start,
        end_s=start + 2.0,
        score=score,
        caption=None,
    )


def _jpeg(color: tuple[int, int, int]) -> bytes:
    image = Image.new("RGB", (12, 12), color)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


class StubMetadata:
    async def get_video(self, video_id: str) -> None:
        return None


class StubVectors:
    def __init__(
        self,
        *,
        visual: Sequence[SegmentHit],
        caption: Sequence[SegmentHit],
    ) -> None:
        self.visual = list(visual)
        self.caption = list(caption)
        self.calls: list[tuple[str, dict[str, object]]] = []

    async def count_segments(self, **_: object) -> int:
        return len({hit.segment_id for hit in [*self.visual, *self.caption]})

    async def search_segments_by(self, *, using: str, **kwargs: object) -> list[SegmentHit]:
        self.calls.append((using, kwargs))
        return list(self.visual if using == "visual" else self.caption)

    async def search_segments(self, **_: object) -> list[SegmentHit]:
        return []


class StubReranker:
    def __init__(
        self,
        *,
        judgments: dict[int, RerankJudgment] | None = None,
        default: RerankJudgment | None = None,
        raise_error: Exception | None = None,
    ) -> None:
        self.judgments = judgments or {}
        self.default = default or RerankJudgment(
            status="ok",
            match=True,
            reported_confidence=1.0,
            probability=1.0,
            probability_source="reported",
        )
        self.raise_error = raise_error
        self.calls = 0
        self.items = 0

    async def score(self, query: str, items: Sequence[SegmentFrames]) -> list[float]:
        return [1.0 for _ in items]

    async def score_evidence(
        self,
        query: str,
        items: Sequence[SegmentFrames],
        *,
        rewrites: Sequence[str] = (),
    ) -> list[RerankJudgment]:
        del query, rewrites
        self.calls += 1
        self.items += len(items)
        if self.raise_error is not None:
            raise self.raise_error
        return [self.judgments.get(item.index, self.default) for item in items]


def _engine(
    *,
    visual: Sequence[SegmentHit],
    caption: Sequence[SegmentHit],
    reranker: StubReranker | None = None,
    **search: object,
) -> tuple[SearchEngine, StubVectors]:
    settings = load_settings(
        search={
            "pipeline": "calibrated",
            "speech_enabled": False,
            "final_min_score": 0.0,
            "merge_gap_s": 0.0,
            "max_clip_s": 2.0,
            "rerank_count": 30,
            **search,
        }
    )
    vectors = StubVectors(visual=visual, caption=caption)
    engine = SearchEngine(
        settings,
        metadata=StubMetadata(),  # type: ignore[arg-type]
        vectors=vectors,  # type: ignore[arg-type]
        image_embedder=FakeImageEmbedder(8),
        text_embedder=FakeTextEmbedder(4),
        reranker=reranker or StubReranker(),  # type: ignore[arg-type]
        index_version="test",
    )

    async def fake_frames(hits: Sequence[SegmentHit]) -> list[SegmentFrames]:
        return [
            SegmentFrames(
                video_id=hit.video_id,
                index=hit.index,
                start_s=hit.start_s,
                end_s=hit.end_s,
                frames=(Frame(hit.start_s, b"ignored"),),
            )
            for hit in hits
        ]

    engine._load_rerank_frames = fake_frames  # type: ignore[method-assign]
    return engine, vectors


def test_single_candidate_z_is_zero_and_uses_absolute_score() -> None:
    params = CalibrationParams(baseline=0.2, alpha=20, relative_beta=10)
    scores, stats = calibrate_modality([0.2], params)
    assert stats.count == 1
    assert stats.median == pytest.approx(0.2)
    assert stats.mad == pytest.approx(0.0)
    assert scores[0].z == pytest.approx(0.0)
    assert scores[0].calibrated == pytest.approx(0.5, abs=1e-9)


def test_identical_pool_mad_zero_does_not_inflate_relative_position() -> None:
    params = CalibrationParams(baseline=0.5, alpha=10, relative_beta=100)
    scores, stats = calibrate_modality([0.4, 0.4, 0.4], params)
    assert stats.mad == pytest.approx(0.0)
    assert [score.z for score in scores] == [pytest.approx(0.0)] * 3
    assert len({round(score.calibrated or 0.0, 12) for score in scores}) == 1


def test_missing_modality_is_not_included_in_stats_or_treated_as_zero() -> None:
    params = CalibrationParams(baseline=0.1, alpha=20, relative_beta=0)
    scores, stats = calibrate_modality([0.5, None, 0.3], params)
    assert stats.count == 2
    assert not scores[1].available
    assert scores[1].calibrated is None
    assert scores[1].raw is None


def test_fusion_rewards_agreement_without_requiring_both_modalities() -> None:
    both = fuse_modalities(
        ModalityScore(available=True, calibrated=0.80),
        ModalityScore(available=True, calibrated=0.70),
        agreement_weight=0.25,
    )
    visual_only = fuse_modalities(
        ModalityScore(available=True, calibrated=0.80),
        None,
        agreement_weight=0.25,
    )
    assert both.score == pytest.approx(0.975)
    assert visual_only.score == pytest.approx(0.80)
    assert visual_only.contributing_modalities == ("visual",)


def test_poor_candidate_pool_remains_low_from_absolute_scores() -> None:
    pool = [0.11, 0.12, 0.12]
    stats = robust_stats(pool)
    assert stats.count == 3
    params = CalibrationParams(baseline=0.25, alpha=20, relative_beta=0.4)
    calibrated, _ = calibrate_modality(pool, params)
    assert max(score.calibrated or 0.0 for score in calibrated) < 0.35


async def test_calibrated_fusion_ranks_agreeing_candidate_above_single_modality() -> None:
    visual = [
        _segment_hit("agree", 2, 0.30),
        _segment_hit("visual-strong", 0, 0.30),
        _segment_hit("caption-strong", 1, 0.15),
    ]
    caption = [
        _segment_hit("agree", 2, 0.65),
        _segment_hit("visual-strong", 0, 0.45),
        _segment_hit("caption-strong", 1, 0.65),
    ]
    engine, _ = _engine(
        visual=visual,
        caption=caption,
        rerank=False,
        visual_baseline=0.20,
        visual_alpha=20,
        caption_baseline=0.55,
        caption_alpha=15,
        relative_score_beta=0.0,
        fusion_agreement_weight=0.25,
    )

    hits = await engine.search("query", top_k=3, pipeline="calibrated")
    assert [hit.segment_id for hit in hits] == ["agree", "visual-strong", "caption-strong"]
    agree = hits[0]
    assert "visual" in agree.matched_by and "caption" in agree.matched_by
    assert agree.diagnostics is None
    agree_debug = await engine.search("query", top_k=3, pipeline="calibrated", debug=True)
    assert agree_debug[0].diagnostics is not None
    assert agree_debug[0].diagnostics["caption_available"] is True


async def test_calibrated_pipeline_returns_empty_for_poor_pool_after_final_gate() -> None:
    visual = [_segment_hit("a", 0, 0.02), _segment_hit("b", 1, 0.01)]
    caption = [_segment_hit("a", 0, 0.20), _segment_hit("b", 1, 0.18)]
    engine, _ = _engine(
        visual=visual,
        caption=caption,
        rerank=False,
        visual_baseline=0.25,
        visual_alpha=20,
        caption_baseline=0.55,
        caption_alpha=15,
        relative_score_beta=0.0,
        final_min_score=0.45,
    )

    hits = await engine.search("no match", top_k=5, pipeline="calibrated")
    assert hits == []


async def test_structured_rerank_rejects_without_allowing_retrieval_to_override() -> None:
    visual = [
        _segment_hit("false-but-high", 0, 0.30),
        _segment_hit("true-but-lower", 1, 0.25),
    ]
    caption = [
        _segment_hit("false-but-high", 0, 0.65),
        _segment_hit("true-but-lower", 1, 0.55),
    ]
    reranker = StubReranker(
        judgments={
            0: RerankJudgment(
                status="rejected",
                match=False,
                reported_confidence=0.10,
                probability=0.10,
                reason="No visible evidence",
            )
        }
    )
    engine, _ = _engine(
        visual=visual,
        caption=caption,
        reranker=reranker,
        rerank=True,
        rerank_count=2,
        visual_baseline=0.20,
        visual_alpha=20,
        caption_baseline=0.55,
        caption_alpha=15,
        relative_score_beta=0.0,
    )

    hits = await engine.search("query", top_k=2, pipeline="calibrated")
    assert [hit.segment_id for hit in hits] == ["true-but-lower"]
    assert reranker.calls == 1


@pytest.mark.parametrize("policy,expected", [("drop", []), ("retrieval_only", ["candidate"])])
async def test_rerank_error_policy_preserves_or_excludes_candidates(
    policy: str,
    expected: list[str],
) -> None:
    reranker = StubReranker(
        default=RerankJudgment(
            status="error",
            error="timeout",
        )
    )
    engine, _ = _engine(
        visual=[_segment_hit("candidate", 0, 0.30)],
        caption=[],
        reranker=reranker,
        rerank=True,
        rerank_error_policy=policy,
        visual_baseline=0.20,
        visual_alpha=20,
        caption_baseline=0.55,
        caption_alpha=15,
        relative_score_beta=0.0,
    )

    hits = await engine.search("query", top_k=1, pipeline="calibrated")
    assert [hit.segment_id for hit in hits] == expected


async def test_unselected_candidates_are_explicitly_not_reranked() -> None:
    visual = [
        _segment_hit("top", 0, 0.30),
        _segment_hit("second", 1, 0.25),
        _segment_hit("third", 2, 0.20),
    ]
    caption: list[SegmentHit] = []
    reranker = StubReranker(
        default=RerankJudgment(status="ok", match=True, probability=1.0)
    )
    engine, _ = _engine(
        visual=visual,
        caption=caption,
        reranker=reranker,
        rerank=True,
        rerank_count=1,
        include_unreranked_in_results=False,
        visual_baseline=0.20,
        visual_alpha=20,
        caption_baseline=0.55,
        caption_alpha=15,
        relative_score_beta=0.0,
    )

    hits = await engine.search("query", top_k=3, pipeline="calibrated")
    assert [hit.segment_id for hit in hits] == ["top"]
    assert reranker.items == 1

    include_engine, _ = _engine(
        visual=visual,
        caption=caption,
        reranker=reranker,
        rerank=True,
        rerank_count=1,
        include_unreranked_in_results=True,
        visual_baseline=0.20,
        visual_alpha=20,
        caption_baseline=0.55,
        caption_alpha=15,
        relative_score_beta=0.0,
    )
    included = await include_engine.search("query", top_k=3, pipeline="calibrated")
    assert [hit.segment_id for hit in included] == ["top", "second", "third"]


async def test_calibrated_candidate_retrieval_skips_legacy_hard_gates() -> None:
    visual = [_segment_hit("below-legacy-gate", 0, 0.05)]
    caption = [_segment_hit("below-legacy-gate", 0, 0.65)]
    engine, vectors = _engine(
        visual=visual,
        caption=caption,
        rerank=False,
        visual_baseline=0.0,
        visual_alpha=1.0,
        caption_baseline=0.5,
        caption_alpha=10.0,
        relative_score_beta=0.0,
        visual_min_score=0.10,
        caption_min_score=0.55,
    )

    hits = await engine.search("query", top_k=1, pipeline="calibrated")
    assert [hit.segment_id for hit in hits] == ["below-legacy-gate"]
    for _, kwargs in vectors.calls:
        assert kwargs["score_threshold"] is None


def test_diverse_frame_selection_spreads_across_segment() -> None:
    frames = [
        Frame(float(index), _jpeg((index * 30, 20, 20))) for index in range(10)
    ]
    selected = _select_diverse_frames(
        frames,
        target_count=3,
        start_s=0.0,
        end_s=10.0,
        min_diff=0.0,
    )
    assert [frame.timestamp_s for frame in selected] == [2.0, 5.0, 8.0]


def test_diverse_frame_selection_falls_back_when_all_frames_are_identical() -> None:
    frames = [Frame(float(index), _jpeg((10, 10, 10))) for index in range(10)]
    selected = _select_diverse_frames(
        frames,
        target_count=3,
        start_s=0.0,
        end_s=10.0,
        min_diff=0.9,
    )
    assert [frame.timestamp_s for frame in selected] == [2.0, 5.0, 8.0]
