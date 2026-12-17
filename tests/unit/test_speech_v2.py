from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from sceneseek.domain.models import Word
from sceneseek.models.base import SpeechQueryUnderstanding
from sceneseek.models.speech_v2 import OllamaSpeechQueryUnderstanding
from sceneseek.pipeline.calibration import logit, sigmoid
from sceneseek.pipeline.speech_v2 import (
    CanonicalWord,
    boundary_from_window,
    calibrate_judges,
    calibrate_signal,
    canonical_key,
    canonical_words,
    classify_speech_query,
    fallback_query_understanding,
    final_rerank_score,
    fuse_with_weights,
    idf_from_texts,
    lexical_window_score,
    merge_query_understanding,
    rrf_ranking,
)


def _word(
    index: int,
    text: str,
    start: float,
    *,
    confidence: float = 0.9,
) -> Word:
    return Word(
        idx=index,
        text=text,
        start_s=start,
        end_s=start + 0.5,
        confidence=confidence,
    )


def _canonical(text: str, *, confidence: float = 0.9) -> list[CanonicalWord]:
    return canonical_words([_word(0, text, 0.0, confidence=confidence)])


def test_canonical_key_collapses_devanagari_and_latin_vowel_spellings() -> None:
    assert canonical_key("प्यार") == "pyar"
    assert canonical_key("pyaar") == "pyar"
    assert canonical_key("pyar") == "pyar"


def test_window_alignment_prefers_contiguous_multiword_match() -> None:
    idf = idf_from_texts(["i love you", "you love me", "love"])
    words = canonical_words(
        [
            _word(0, "i", 0.0),
            _word(1, "love", 0.5),
            _word(2, "you", 1.0),
            _word(3, "today", 1.5),
        ]
    )
    result = lexical_window_score(
        ["i", "love", "you"],
        words,
        idf,
        fuzzy_threshold=0.85,
        order_factor=0.75,
    )
    assert result.score > 0.75
    assert [word.word_index for word in result.matched] == [0, 1, 2]


def test_window_alignment_penalizes_out_of_order_tokens() -> None:
    idf = idf_from_texts(["i love you"])
    words = canonical_words(
        [_word(0, "i", 0.0), _word(1, "love", 0.5), _word(2, "you", 1.0)]
    )
    in_order = lexical_window_score(["i", "love"], words, idf, order_factor=0.75)
    reversed_order = lexical_window_score(["love", "i"], words, idf, order_factor=0.75)
    assert reversed_order.score == pytest.approx(in_order.score * 0.75)


def test_window_alignment_uses_asr_confidence() -> None:
    idf = idf_from_texts(["love"])
    confident = canonical_words([_word(0, "love", 0.0, confidence=1.0)])
    shaky = canonical_words([_word(0, "love", 0.0, confidence=0.25)])
    high = lexical_window_score(["love"], confident, idf)
    low = lexical_window_score(["love"], shaky, idf)
    assert high.score == pytest.approx(1.0)
    assert low.score == pytest.approx(0.5)


def test_calibrate_signal_uses_absolute_and_relative_terms() -> None:
    pool = [0.62, 0.61, 0.60, 0.59, 0.63]
    low = calibrate_signal(
        0.20,
        pool,
        baseline=0.62,
        alpha=15.0,
        beta=0.4,
    )
    high = calibrate_signal(
        0.90,
        pool,
        baseline=0.62,
        alpha=15.0,
        beta=0.4,
    )
    assert low.probability < 0.05
    assert high.probability > 0.95


def test_fusion_uses_query_type_weights_and_cap() -> None:
    weights = {
        "quote": (0.6, 1.0),
        "phrase_intent": (1.0, 0.7),
        "topic": (1.0, 0.4),
        "unknown": (1.0, 0.8),
    }
    quote = fuse_with_weights(
        query_type="quote",
        p_s=0.5,
        p_l=0.5,
        weights=weights,
        agreement_bonus=0.25,
        score_cap=0.98,
    )
    topic = fuse_with_weights(
        query_type="topic",
        p_s=0.5,
        p_l=0.5,
        weights=weights,
        agreement_bonus=0.25,
        score_cap=0.98,
    )
    assert quote.lambda_s == pytest.approx(0.6)
    assert topic.lambda_l == pytest.approx(0.4)
    assert quote.score == pytest.approx(0.575)
    assert topic.score < quote.score


def test_query_understanding_heuristics_and_static_fallback() -> None:
    assert classify_speech_query('exact "hello there"') == "quote"
    assert classify_speech_query("kill me") == "phrase_intent"
    assert classify_speech_query("discussing cricket") == "topic"
    fallback = fallback_query_understanding(
        "i love you", ["मैं तुमसे प्यार करता हूँ"], max_variants=4
    )
    assert fallback.variants[0] == "i love you"
    assert fallback.query_type == "phrase_intent"
    merged = merge_query_understanding(
        "i love you",
        SpeechQueryUnderstanding(
            query_type="phrase_intent",
            variants=("i love you", "I adore you"),
            keywords=("love",),
        ),
        ["मैं तुमसे प्यार करता हूँ"],
    )
    assert merged.variants == ("i love you", "I adore you")
    assert merged.keywords == ("love",)


def test_judge_calibration_and_final_score_share_one_gate() -> None:
    both = calibrate_judges(0.9, 0.9, temperature_a=3.0, temperature_b=3.0)
    assert both.l_rr is not None
    assert both.p_a is not None and both.p_a < 0.9
    final = final_rerank_score(0.8, l_rr=both.l_rr, rerank_weight=0.6)
    assert final.l_rr == pytest.approx(both.l_rr)
    assert final.score == pytest.approx(sigmoid(0.4 * logit(0.8) + 0.6 * both.l_rr))
    retrieval_only = final_rerank_score(0.8, l_rr=None)
    assert retrieval_only.score == pytest.approx(0.8)


def test_rrf_is_tie_break_only_score_without_score_magnitude() -> None:
    scores = rrf_ranking([["a", "b"], ["b", "a"]], k=60)
    assert scores["a"] == pytest.approx(scores["b"])


def test_boundaries_use_matched_window_and_sentence_extension() -> None:
    words = canonical_words(
        [
            _word(0, "Hello", 0.0),
            _word(1, "there.", 0.5),
            _word(2, "I", 2.0),
            _word(3, "love", 2.5),
            _word(4, "you", 3.0),
        ]
    )
    matched = (words[2], words[3])
    start, end = boundary_from_window(
        matched,
        words,
        fallback_start_s=2.0,
        fallback_end_s=3.5,
        pad_s=0.1,
        sentence_extend_s=0.6,
    )
    assert start == pytest.approx(1.9)
    assert end == pytest.approx(3.6)

    start_far, end_far = boundary_from_window(
        matched,
        words,
        fallback_start_s=2.0,
        fallback_end_s=3.5,
        pad_s=0.1,
        sentence_extend_s=0.1,
    )
    assert start_far == pytest.approx(1.9)
    assert end_far == pytest.approx(3.1)


async def test_ollama_query_understanding_parses_and_caches(tmp_path: Path) -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.calls = 0

        async def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
            del path, payload
            self.calls += 1
            return {
                "message": {
                    "content": (
                        '{"type":"phrase_intent","en":["I love you"],'
                        '"hi_devanagari":["मैं तुमसे प्यार करता हूँ"],'
                        '"hinglish_roman":["main tumse pyar karta hoon"],'
                        '"keywords":["love"]}'
                    )
                }
            }

    client = FakeClient()
    expander = OllamaSpeechQueryUnderstanding(
        client,
        model="qwen",
        prompt="Query: {query}\nHints: {hints}",
        prompt_version="test-v1",
        cache_dir=tmp_path,
    )
    first = await expander.expand("i love you")
    second = await expander.expand("i love you")
    assert first is not None
    assert second == first
    assert client.calls == 1
    assert first.variants[0] == "I love you"
    assert "मैं तुमसे प्यार करता हूँ" in first.variants
