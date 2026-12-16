"""Regression tests for P0 precision: gating, rerank coverage, speech isolation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pytest

from sceneseek.config import load_settings
from sceneseek.domain.models import Frame, SearchHit, SegmentFrames
from sceneseek.models.fakes import FakeImageEmbedder, FakeTextEmbedder
from sceneseek.pipeline.search import SearchEngine
from sceneseek.store.metadata import SpeechSearchHit
from sceneseek.store.vector import SegmentHit, SpeechHit


@dataclass(frozen=True)
class Cand:
    segment_id: str
    index: int
    visual: float
    caption: float


def _segment_hit(cand: Cand, score: float) -> SegmentHit:
    return SegmentHit(
        segment_id=cand.segment_id,
        video_id="video",
        index=cand.index,
        start_s=cand.index * 4.0,
        end_s=cand.index * 4.0 + 0.5,
        score=score,
        caption=None,
    )


class StubVectors:
    def __init__(self, candidates: Sequence[Cand]) -> None:
        self._candidates = list(candidates)
        self.speech_calls = 0
        self.speech_hits: list[SpeechHit] = []
        self.speech_vectors: list[Any] = []

    async def search_segments(self, **_: Any) -> list[SegmentHit]:
        return [
            _segment_hit(cand, 1.0 / (60 + rank + 1)) for rank, cand in enumerate(self._candidates)
        ]

    async def search_segments_by(self, *, using: str, **_: Any) -> list[SegmentHit]:
        values = [
            (cand, cand.visual if using == "visual" else cand.caption) for cand in self._candidates
        ]
        values.sort(key=lambda item: -item[1])
        return [_segment_hit(cand, value) for cand, value in values]

    async def count_segments(self, **_: Any) -> int:
        return len(self._candidates)

    async def count_frames(self, **_: Any) -> int:
        return len(self._candidates) * 5

    async def search_speech(self, *, vector: Any, **_: Any) -> list[SpeechHit]:
        self.speech_calls += 1
        self.speech_vectors.append(vector)
        return list(self.speech_hits)


class StubMetadata:
    def __init__(self) -> None:
        self.speech_calls = 0
        self.lexical: list[SpeechSearchHit] = []
        self.lexical_queries: list[str] = []

    async def get_video(self, video_id: str) -> None:
        return None

    async def search_speech(self, query: str, **__: Any) -> list[SpeechSearchHit]:
        self.speech_calls += 1
        self.lexical_queries.append(query)
        return list(self.lexical)

    async def list_words(self, *_: Any, **__: Any) -> list[Any]:
        return []


class RecordingReranker:
    def __init__(self, prob: float = 1.0) -> None:
        self._prob = prob
        self.calls = 0
        self.items = 0

    async def score(self, query: str, items: Sequence[SegmentFrames]) -> list[float]:
        self.calls += 1
        self.items += len(items)
        return [self._prob for _ in items]


class RecordingTranslator:
    def __init__(self, translation: str | None) -> None:
        self._translation = translation
        self.calls = 0

    async def translate(self, text: str) -> str | None:
        self.calls += 1
        return self._translation


async def _fake_load_frames(hits: Sequence[SegmentHit]) -> list[SegmentFrames]:
    return [
        SegmentFrames(
            video_id=hit.video_id,
            index=hit.index,
            start_s=hit.start_s,
            end_s=hit.end_s,
            frames=(Frame(timestamp_s=hit.start_s, image_jpeg=b"x"),),
        )
        for hit in hits
    ]


def _engine(
    vectors: StubVectors,
    metadata: StubMetadata,
    reranker: RecordingReranker,
    speech_translator: Any = None,
    **search: Any,
) -> SearchEngine:
    settings = load_settings(
        search={"speech_enabled": False, "speech_query_aliases": False, **search},
    )
    engine = SearchEngine(
        settings,
        metadata=metadata,  # type: ignore[arg-type]
        vectors=vectors,  # type: ignore[arg-type]
        image_embedder=FakeImageEmbedder(8),
        text_embedder=FakeTextEmbedder(4),
        reranker=reranker,  # type: ignore[arg-type]
        index_version="test",
        speech_translator=speech_translator,
    )
    engine._load_frames = _fake_load_frames  # type: ignore[method-assign]
    return engine


@pytest.mark.asyncio
async def test_false_positive_rank_one_is_gated_out() -> None:
    # The fused/RRF rank-1 candidate has the highest fused score but weak raw
    # cosines; it must not be returned just because it was ranked first.
    candidates = [
        Cand("noise", 0, visual=0.04, caption=0.18),
        Cand("dog", 1, visual=0.26, caption=0.52),
    ]
    reranker = RecordingReranker(prob=1.0)
    engine = _engine(StubVectors(candidates), StubMetadata(), reranker)

    hits = await engine.search("dog", top_k=5)

    assert [hit.segment_id for hit in hits] == ["dog"]
    assert "rerank" in hits[0].matched_by


@pytest.mark.asyncio
async def test_no_match_query_returns_empty_and_skips_rerank() -> None:
    candidates = [
        Cand("n0", 0, visual=0.07, caption=0.26),
        Cand("n1", 1, visual=0.05, caption=0.21),
    ]
    reranker = RecordingReranker(prob=1.0)
    engine = _engine(StubVectors(candidates), StubMetadata(), reranker)

    hits = await engine.search("dog", top_k=10)

    assert hits == []
    # Pre-gating happens before reranking, so no wasted VLM inference.
    assert reranker.calls == 0


@pytest.mark.asyncio
async def test_visual_and_caption_thresholds_are_independent() -> None:
    candidates = [
        Cand("caption_only", 0, visual=0.05, caption=0.60),
        Cand("visual_only", 1, visual=0.20, caption=0.20),
        Cand("neither", 2, visual=0.05, caption=0.10),
    ]
    engine = _engine(
        StubVectors(candidates),
        StubMetadata(),
        RecordingReranker(prob=1.0),
        rerank=False,
        min_score=0.0,
        visual_min_score=0.1,
        caption_min_score=0.55,
    )

    fused = await engine.search("query", top_k=5, strategy="fusion")
    assert {hit.segment_id for hit in fused} == {"caption_only", "visual_only"}

    visual = await engine.search("query", top_k=5, strategy="visual")
    assert [hit.segment_id for hit in visual] == ["visual_only"]

    caption = await engine.search("query", top_k=5, strategy="caption")
    assert [hit.segment_id for hit in caption] == ["caption_only"]


@pytest.mark.asyncio
async def test_rerank_covers_requested_top_k_not_legacy_three() -> None:
    candidates = [Cand(f"s{index}", index, visual=0.25, caption=0.50) for index in range(10)]
    reranker = RecordingReranker(prob=1.0)
    engine = _engine(
        StubVectors(candidates),
        StubMetadata(),
        reranker,
        min_score=0.0,
        rerank_min_prob=0.0,
    )

    hits = await engine.search("query", top_k=10, rerank=True)

    assert len(hits) == 10
    assert reranker.items == 10
    assert all("rerank" in hit.matched_by for hit in hits)


@pytest.mark.asyncio
async def test_rerank_enabled_never_returns_unvalidated_candidates() -> None:
    candidates = [Cand(f"s{index}", index, visual=0.25, caption=0.60) for index in range(8)]
    reranker = RecordingReranker(prob=1.0)
    engine = _engine(
        StubVectors(candidates),
        StubMetadata(),
        reranker,
        min_score=0.0,
        rerank_min_prob=0.0,
        rerank_count=3,
    )

    hits = await engine.search("query", top_k=8, rerank=True)

    assert reranker.items == 3
    assert len(hits) == 3
    assert all("rerank" in hit.matched_by for hit in hits)


@pytest.mark.asyncio
async def test_rerank_count_is_explicit_and_configurable() -> None:
    candidates = [Cand(f"s{index}", index, visual=0.25, caption=0.50) for index in range(10)]
    reranker = RecordingReranker(prob=1.0)
    engine = _engine(
        StubVectors(candidates),
        StubMetadata(),
        reranker,
        min_score=0.0,
        rerank_min_prob=0.0,
        rerank_count=4,
    )

    await engine.search("query", top_k=10, rerank=True)

    assert reranker.items == 4


@pytest.mark.asyncio
async def test_low_rerank_probability_drops_eligible_candidate() -> None:
    candidates = [Cand("dog", 0, visual=0.26, caption=0.52)]
    reranker = RecordingReranker(prob=0.0)
    engine = _engine(
        StubVectors(candidates),
        StubMetadata(),
        reranker,
        rerank_min_prob=0.5,
        min_score=0.0,
    )

    hits = await engine.search("dog", top_k=5, rerank=True)

    assert hits == []
    assert reranker.calls == 1


@pytest.mark.asyncio
async def test_object_query_does_not_touch_speech_channel() -> None:
    vectors = StubVectors([Cand("dog", 0, visual=0.26, caption=0.52)])
    metadata = StubMetadata()
    engine = _engine(
        vectors,
        metadata,
        RecordingReranker(prob=1.0),
        speech_enabled=True,
        auto_speech_routing=True,
    )

    await engine.search("dog", top_k=5)

    assert vectors.speech_calls == 0
    assert metadata.speech_calls == 0


@pytest.mark.asyncio
async def test_speech_intent_enables_speech_channel() -> None:
    vectors = StubVectors([Cand("dog", 0, visual=0.26, caption=0.52)])
    metadata = StubMetadata()
    engine = _engine(
        vectors,
        metadata,
        RecordingReranker(prob=1.0),
        speech_enabled=True,
        auto_speech_routing=True,
    )

    await engine.search("what does he say about the dog", top_k=5)

    assert vectors.speech_calls == 1
    assert metadata.speech_calls == 1


@pytest.mark.asyncio
async def test_explicit_speech_channel_overrides_auto_routing() -> None:
    vectors = StubVectors([Cand("dog", 0, visual=0.26, caption=0.52)])
    metadata = StubMetadata()
    engine = _engine(
        vectors,
        metadata,
        RecordingReranker(prob=1.0),
        speech_enabled=True,
        auto_speech_routing=True,
    )

    await engine.search("dog", top_k=5, channels=["speech"])

    assert vectors.speech_calls == 1
    assert metadata.speech_calls == 1


def _speech_hit(
    score: float,
    *,
    text: str = "password",
    chunk_id: str = "chunk-1",
    index: int = 0,
    start_s: float = 1.0,
    end_s: float = 3.0,
) -> SpeechHit:
    return SpeechHit(
        chunk_id=chunk_id,
        video_id="video",
        index=index,
        start_s=start_s,
        end_s=end_s,
        text=text,
        lang="en",
        score=score,
    )


@pytest.mark.asyncio
async def test_unrelated_speech_below_floor_returns_empty() -> None:
    vectors = StubVectors([])
    vectors.speech_hits = [_speech_hit(0.59, text="unrelated transcript")]
    engine = _engine(
        vectors,
        StubMetadata(),
        RecordingReranker(),
        speech_enabled=True,
        auto_speech_routing=True,
    )

    hits = await engine.search("someone saying dog", top_k=5)

    assert hits == []


@pytest.mark.asyncio
async def test_speech_floor_boundary_drops_062_and_keeps_064() -> None:
    vectors = StubVectors([])
    vectors.speech_hits = [_speech_hit(0.62, chunk_id="low")]
    engine = _engine(vectors, StubMetadata(), RecordingReranker(), speech_enabled=True)

    assert await engine.search("says password", top_k=5) == []

    vectors.speech_hits = [_speech_hit(0.64, chunk_id="high")]
    hits = await engine.search("says password", top_k=5)

    assert [hit.segment_id for hit in hits] == ["high"]


@pytest.mark.asyncio
async def test_genuine_speech_match_keeps_calibrated_score() -> None:
    vectors = StubVectors([])
    vectors.speech_hits = [_speech_hit(0.70, text="password")]
    engine = _engine(vectors, StubMetadata(), RecordingReranker(), speech_enabled=True)

    hits = await engine.search("says password", top_k=5)

    assert len(hits) == 1
    assert hits[0].matched_by == ["speech"]
    assert hits[0].score == pytest.approx(0.70)
    assert hits[0].explain["speech_semantic"] == pytest.approx(0.70)
    steps = {step.step: step for step in hits[0].breakdown}
    assert steps["2. Speech semantic"].value == pytest.approx(0.70)
    assert steps["7. Speech floor gate"].status == "pass"
    assert steps["6. Final score"].value == pytest.approx(hits[0].score)


@pytest.mark.asyncio
async def test_says_password_fusion_does_not_force_top_score_to_one() -> None:
    vectors = StubVectors([Cand("dog", 0, visual=0.26, caption=0.60)])
    vectors.speech_hits = [_speech_hit(0.70, text="पासवर्ड")]
    engine = _engine(
        vectors,
        StubMetadata(),
        RecordingReranker(prob=1.0),
        speech_enabled=True,
        auto_speech_routing=True,
    )

    hits = await engine.search("says password", top_k=5)

    assert hits
    assert all(hit.score < 1.0 for hit in hits)
    assert any("speech" in hit.matched_by for hit in hits)
    assert any("rerank" in hit.matched_by for hit in hits)
    assert all("channel_rrf" in hit.explain for hit in hits)


@pytest.mark.asyncio
async def test_fusion_keeps_calibrated_scores_not_forced_one() -> None:
    engine = _engine(StubVectors([]), StubMetadata(), RecordingReranker())
    visual = SearchHit(
        video_id="video",
        segment_id="seg-a",
        index=0,
        start_s=0.0,
        end_s=2.0,
        score=0.82,
        matched_by=["fusion", "visual"],
        explain={"retrieval_norm": 0.82},
    )
    speech = SearchHit(
        video_id="video",
        segment_id="chunk-a",
        index=0,
        start_s=0.0,
        end_s=2.0,
        score=0.70,
        matched_by=["speech"],
        explain={"speech_semantic": 0.70},
        transcript="password",
    )

    fused = engine._fuse_channels([visual], [speech], intent=True)

    scores = {hit.segment_id: hit.score for hit in fused}
    assert scores["seg-a"] == pytest.approx(0.82)
    assert scores["chunk-a"] == pytest.approx(0.70)
    assert all(hit.score < 1.0 for hit in fused)
    assert all("channel_rrf" in hit.explain for hit in fused)
    assert all("fused_rank" in hit.explain for hit in fused)


@pytest.mark.asyncio
async def test_lexical_confidence_uses_fuzzy_evidence_not_the_floor() -> None:
    metadata = StubMetadata()
    metadata.lexical = [
        SpeechSearchHit(
            chunk_id="chunk-1",
            video_id="video",
            idx=0,
            start_s=1.0,
            end_s=3.0,
            text="password reset",
            lang="en",
            score=-1.0,
        )
    ]
    engine = _engine(StubVectors([]), metadata, RecordingReranker(), speech_enabled=True)

    hits = await engine.search("password", top_k=5, channels=["speech"])

    assert len(hits) == 1
    confidence = hits[0].explain["speech_lexical"]
    assert 0.7 <= confidence < 1.0
    assert confidence != pytest.approx(0.63)
    assert hits[0].score == pytest.approx(confidence)


@pytest.mark.asyncio
async def test_below_floor_lexical_only_hit_is_dropped() -> None:
    metadata = StubMetadata()
    metadata.lexical = [
        SpeechSearchHit(
            chunk_id="chunk-1",
            video_id="video",
            idx=0,
            start_s=255.2,
            end_s=257.9,
            text="I love it. That's what I like to hear.",
            lang="en",
            score=-1.0,
        )
    ]
    engine = _engine(StubVectors([]), metadata, RecordingReranker(), speech_enabled=True)

    hits = await engine.search("love", top_k=5, channels=["speech"])

    assert hits == []


@pytest.mark.asyncio
async def test_speech_aliases_are_searched() -> None:
    vectors = StubVectors([])
    metadata = StubMetadata()
    engine = _engine(
        vectors,
        metadata,
        RecordingReranker(),
        speech_enabled=True,
        speech_query_aliases=True,
    )

    await engine.search("i love you is said", top_k=5, channels=["speech"])

    assert len(vectors.speech_vectors) >= 2
    assert any("प्यार" in query for query in metadata.lexical_queries)


@pytest.mark.asyncio
async def test_alias_lexical_match_outranks_incidental_english_match() -> None:
    vectors = StubVectors([])
    vectors.speech_hits = [
        _speech_hit(
            0.728,
            text="I love it. That's what I like to hear.",
            chunk_id="english",
            index=1,
            start_s=255.2,
            end_s=257.9,
        ),
        _speech_hit(
            0.722,
            text="अगर मैं जानता हूं तो बस इतना मैंने प्यार किया है तुमसे",
            chunk_id="hindi",
            index=0,
            start_s=13.6,
            end_s=21.9,
        ),
    ]
    metadata = StubMetadata()
    metadata.lexical = [
        SpeechSearchHit(
            chunk_id="hindi",
            video_id="video",
            idx=0,
            start_s=13.6,
            end_s=21.9,
            text="अगर मैं जानता हूं तो बस इतना मैंने प्यार किया है तुमसे",
            lang="hi",
            score=-1.0,
        )
    ]
    engine = _engine(
        vectors,
        metadata,
        RecordingReranker(),
        speech_enabled=True,
        speech_query_aliases=True,
    )

    hits = await engine.search("i love you is said", top_k=5, channels=["speech"])

    assert [hit.segment_id for hit in hits[:2]] == ["hindi", "english"]
    assert hits[0].score > hits[1].score
    assert hits[0].explain["speech_alias_bonus"] > 0
    assert hits[1].explain["speech_alias_bonus"] == 0


@pytest.mark.asyncio
async def test_optional_translation_fallback_is_searched() -> None:
    vectors = StubVectors([])
    metadata = StubMetadata()
    translator = RecordingTranslator("मैं तुमसे प्यार करता हूँ")
    engine = _engine(
        vectors,
        metadata,
        RecordingReranker(),
        speech_translator=translator,
        speech_enabled=True,
        speech_query_aliases=False,
        speech_translate=True,
    )

    await engine.search("i love you is said", top_k=5, channels=["speech"])

    assert translator.calls == 1
    assert len(vectors.speech_vectors) == 2
    assert "मैं तुमसे प्यार करता हूँ" in metadata.lexical_queries
