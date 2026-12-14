from __future__ import annotations

import pytest

from sceneseek.domain.errors import InvalidInputError
from sceneseek.domain.models import MatchedBy, SearchHit
from sceneseek.pipeline.search import (
    blend_scores,
    merge_hits,
    normalize_query,
    normalize_scores,
)


def _hit(
    video_id: str,
    index: int,
    start_s: float,
    end_s: float,
    score: float,
    *,
    matched_by: list[MatchedBy] | None = None,
    explain: dict[str, float] | None = None,
) -> SearchHit:
    return SearchHit(
        video_id=video_id,
        segment_id=f"{video_id}-{index}",
        index=index,
        start_s=start_s,
        end_s=end_s,
        score=score,
        matched_by=matched_by or ["fusion"],
        explain=explain or {"retrieval_norm": score},
    )


def test_normalize_query() -> None:
    assert normalize_query("  a   sad\tboy \n") == "a sad boy"
    with pytest.raises(InvalidInputError):
        normalize_query("   ")


def test_normalize_scores() -> None:
    assert normalize_scores([]) == []
    assert normalize_scores([0.5, 0.5]) == [1.0, 1.0]
    assert normalize_scores([0.0, 5.0, 10.0]) == [0.0, 0.5, 1.0]


def test_blend_scores() -> None:
    assert blend_scores([1.0, 0.0], [0.0, 1.0], 0.0) == [1.0, 0.0]
    assert blend_scores([1.0, 0.0], [0.0, 1.0], 1.0) == [0.0, 1.0]
    assert blend_scores([1.0, 0.0], [0.0, 1.0], 0.5) == [0.5, 0.5]
    with pytest.raises(ValueError):
        blend_scores([1.0], [0.0, 1.0], 0.5)


def test_merge_adjacent_within_gap() -> None:
    hits = [
        _hit("v1", 0, 0.0, 2.0, 0.9),
        _hit("v1", 1, 2.5, 4.0, 0.5),
    ]
    merged = merge_hits(hits, merge_gap_s=1.0, max_clip_s=10.0)
    assert len(merged) == 1
    assert merged[0].start_s == 0.0
    assert merged[0].end_s == 4.0
    assert merged[0].score == 0.9
    assert merged[0].explain["merged_segments"] == 2.0


def test_does_not_merge_across_gap() -> None:
    hits = [
        _hit("v1", 0, 0.0, 2.0, 0.9),
        _hit("v1", 1, 3.5, 5.0, 0.8),
    ]
    merged = merge_hits(hits, merge_gap_s=1.0, max_clip_s=10.0)
    assert len(merged) == 2


def test_does_not_exceed_max_clip_length() -> None:
    hits = [
        _hit("v1", 0, 0.0, 4.0, 0.9),
        _hit("v1", 1, 4.5, 9.0, 0.8),
    ]
    merged = merge_hits(hits, merge_gap_s=1.0, max_clip_s=6.0)
    assert len(merged) == 2
    assert all(hit.end_s - hit.start_s <= 6.0 for hit in merged)


def test_merge_is_per_video() -> None:
    hits = [
        _hit("v1", 0, 0.0, 2.0, 0.9),
        _hit("v2", 0, 2.0, 4.0, 0.8),
    ]
    merged = merge_hits(hits, merge_gap_s=5.0, max_clip_s=15.0)
    assert len(merged) == 2
    assert [hit.video_id for hit in merged] == ["v1", "v2"]


def test_merge_sorts_by_score() -> None:
    hits = [
        _hit("v1", 0, 0.0, 2.0, 0.2),
        _hit("v2", 0, 0.0, 2.0, 0.95),
    ]
    merged = merge_hits(hits, merge_gap_s=1.0, max_clip_s=10.0)
    assert [hit.score for hit in merged] == [0.95, 0.2]


def test_merge_keeps_speech_and_visual_streams_separate() -> None:
    hits = [
        _hit("v1", 0, 0.0, 2.0, 0.95),
        _hit("v1", 1, 2.2, 4.0, 0.64, matched_by=["speech"]),
    ]
    merged = merge_hits(hits, merge_gap_s=1.0, max_clip_s=10.0)
    assert len(merged) == 2
    assert {hit.matched_by[0] for hit in merged} == {"fusion", "speech"}
    assert [hit.score for hit in merged] == [0.95, 0.64]


def test_merge_preserves_best_fused_rank() -> None:
    hits = [
        _hit("v1", 0, 0.0, 2.0, 0.30, explain={"fused_rank": 2.0}),
        _hit("v1", 1, 2.2, 4.0, 0.90, explain={"fused_rank": 1.0}),
    ]
    merged = merge_hits(hits, merge_gap_s=1.0, max_clip_s=10.0)
    assert len(merged) == 1
    assert merged[0].score == 0.90
    assert merged[0].explain["fused_rank"] == 1.0


def test_merge_sorts_by_fused_rank_before_score() -> None:
    hits = [
        _hit("v1", 0, 0.0, 2.0, 0.99, explain={"fused_rank": 2.0}),
        _hit("v2", 0, 0.0, 2.0, 0.60, explain={"fused_rank": 1.0}),
    ]
    merged = merge_hits(hits, merge_gap_s=1.0, max_clip_s=10.0)
    assert [hit.video_id for hit in merged] == ["v2", "v1"]
