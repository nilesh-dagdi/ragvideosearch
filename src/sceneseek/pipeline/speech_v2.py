from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rapidfuzz.distance import JaroWinkler

from sceneseek.domain.models import Word
from sceneseek.models.base import SpeechQueryType, SpeechQueryUnderstanding
from sceneseek.pipeline.calibration import (
    CalibrationStats,
    clamp,
    logit,
    robust_stats,
    robust_z,
    sigmoid,
    temperature_scaled_probability,
)
from sceneseek.pipeline.speech import latinize, tokenize

_DECIMAL_OR_PUNCT = re.compile(r"[^0-9a-z]+")
_SENTENCE_END = tuple("。.!!?\u0964\u0965")


@dataclass(frozen=True, slots=True)
class CanonicalWord:
    word_index: int
    text: str
    key: str
    confidence: float
    start_s: float
    end_s: float


@dataclass(frozen=True, slots=True)
class LexicalWindowResult:
    score: float
    matched: tuple[CanonicalWord, ...] = ()
    positions: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class SignalCalibration:
    stats: CalibrationStats
    z: float
    probability: float


@dataclass(frozen=True, slots=True)
class FusionResult:
    lambda_s: float
    lambda_l: float
    a: float
    b: float
    score: float


@dataclass(frozen=True, slots=True)
class RerankCalibration:
    p_a: float | None
    p_b: float | None
    logit_a: float | None
    logit_b: float | None
    l_rr: float | None


@dataclass(frozen=True, slots=True)
class FinalScore:
    retrieval_logit: float
    l_rr: float
    score: float


def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= char <= "\u097f" for char in text)


def _canonical_token(token: str) -> str:
    raw = token.strip().lower()
    if not raw:
        return ""
    has_devanagari = _has_devanagari(raw)
    working = latinize(raw) if has_devanagari else raw
    working = _DECIMAL_OR_PUNCT.sub("", working.lower())
    if has_devanagari:
        working = working.replace(".", "")
    for old, new in (
        ("aa", "a"),
        ("ee", "i"),
        ("ii", "i"),
        ("oo", "u"),
        ("uu", "u"),
    ):
        working = working.replace(old, new)
    collapsed: list[str] = []
    for character in working:
        if not collapsed or collapsed[-1] != character:
            collapsed.append(character)
    working = "".join(collapsed)
    if has_devanagari and len(working) > 2 and working.endswith("a"):
        working = working[:-1]
    return working


def canonical_tokens(text: str) -> list[str]:
    keys: list[str] = []
    for token in tokenize(text):
        key = _canonical_token(token)
        if key:
            keys.append(key)
    return keys


def canonical_key(text: str) -> str:
    return " ".join(canonical_tokens(text))


def canonical_words(words: Sequence[Word]) -> list[CanonicalWord]:
    result: list[CanonicalWord] = []
    for word in words:
        key = canonical_key(word.text)
        if not key:
            continue
        result.append(
            CanonicalWord(
                word_index=word.idx,
                text=word.text,
                key=key,
                confidence=word.confidence,
                start_s=word.start_s,
                end_s=word.end_s,
            )
        )
    return result


def idf_from_texts(texts: Sequence[str]) -> dict[str, float]:
    document_count = len(texts)
    frequencies: Counter[str] = Counter()
    for text in texts:
        frequencies.update(set(canonical_tokens(text)))
    return {
        key: math.log((document_count + 1) / (frequency + 1)) + 1.0
        for key, frequency in frequencies.items()
    }


def token_similarity(
    left: str, right: str, *, fuzzy_threshold: float = 0.85
) -> float:
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    similarity = float(JaroWinkler.similarity(left, right))
    return similarity if similarity >= fuzzy_threshold else 0.0


def lexical_window_score(
    query_keys: Sequence[str],
    words: Sequence[CanonicalWord],
    idf: Mapping[str, float],
    *,
    fuzzy_threshold: float = 0.85,
    order_factor: float = 0.75,
    window_extra: int = 2,
) -> LexicalWindowResult:
    if not query_keys or not words:
        return LexicalWindowResult(score=0.0)
    weights = [max(0.0, float(idf.get(key, 1.0))) for key in query_keys]
    denominator = sum(weights)
    if denominator <= 0.0:
        return LexicalWindowResult(score=0.0)
    query_count = len(query_keys)
    best_score = 0.0
    best_matched: tuple[CanonicalWord, ...] = ()
    best_positions: tuple[int, ...] = ()
    window_size = query_count + max(0, window_extra)
    for start in range(len(words)):
        window = words[start : start + window_size]
        if not window:
            continue
        total = 0.0
        last_position = -1
        in_order = True
        matched: list[CanonicalWord] = []
        positions: list[int] = []
        for query_key, weight in zip(query_keys, weights, strict=True):
            best_similarity = 0.0
            best_offset = -1
            for offset, candidate in enumerate(window):
                similarity = token_similarity(
                    query_key, candidate.key, fuzzy_threshold=fuzzy_threshold
                )
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_offset = offset
            total += weight * best_similarity
            if best_similarity > 0.0 and best_offset >= 0:
                if best_offset < last_position:
                    in_order = False
                last_position = max(last_position, best_offset)
                matched.append(window[best_offset])
                positions.append(window[best_offset].word_index)
        lexical = total / denominator
        if query_count > 1 and not in_order:
            lexical *= order_factor
        if matched:
            confidence = sum(clamp(word.confidence, 0.0, 1.0) for word in matched) / len(
                matched
            )
            lexical *= math.sqrt(max(0.0, confidence))
        else:
            lexical = 0.0
        if lexical > best_score:
            best_score = lexical
            best_matched = tuple(matched)
            best_positions = tuple(positions)
    return LexicalWindowResult(
        score=clamp(best_score, 0.0, 1.0),
        matched=best_matched,
        positions=best_positions,
    )


def calibrate_signal(
    raw: float,
    pool: Sequence[float],
    *,
    baseline: float,
    alpha: float,
    beta: float,
    epsilon: float = 0.01,
    z_min: float = -3.0,
    z_max: float = 6.0,
) -> SignalCalibration:
    stats = robust_stats(pool)
    z = robust_z(
        raw,
        stats,
        epsilon=epsilon,
        z_min=z_min,
        z_max=z_max,
    )
    probability = sigmoid(alpha * (raw - baseline) + beta * z)
    return SignalCalibration(stats=stats, z=z, probability=clamp(probability, 0.0, 1.0))


def classify_speech_query(query: str) -> SpeechQueryType:
    stripped = query.strip()
    lowered = stripped.lower()
    if (
        '"' in stripped
        or "\u201c" in stripped
        or " word " in f" {lowered} "
        or " exact " in f" {lowered} "
    ):
        return "quote"
    words = tokenize(lowered)
    if not words:
        return "unknown"
    topic_markers = ("discuss", "discussing", "about", "topic", "talking", "talks")
    if any(marker in lowered for marker in topic_markers) or len(words) > 4:
        return "topic"
    return "phrase_intent"


def fallback_query_understanding(
    query: str,
    expansions: Sequence[str] = (),
    *,
    max_variants: int = 4,
) -> SpeechQueryUnderstanding:
    variants = [query.strip()]
    for expansion in expansions:
        cleaned = expansion.strip()
        if cleaned and cleaned not in variants:
            variants.append(cleaned)
        if len(variants) >= max_variants:
            break
    return SpeechQueryUnderstanding(
        query_type=classify_speech_query(query),
        variants=tuple(variants),
    )


def merge_query_understanding(
    query: str,
    llm_result: SpeechQueryUnderstanding | None,
    static_expansions: Sequence[str] = (),
    *,
    max_variants: int = 4,
) -> SpeechQueryUnderstanding:
    if llm_result is None:
        return fallback_query_understanding(query, static_expansions, max_variants=max_variants)
    variants = [query.strip()]
    for variant in llm_result.variants:
        cleaned = variant.strip()
        if cleaned and cleaned not in variants:
            variants.append(cleaned)
        if len(variants) >= max_variants:
            break
    return SpeechQueryUnderstanding(
        query_type=llm_result.query_type,
        variants=tuple(variants),
        keywords=llm_result.keywords,
    )


def fuse_query_scores(
    *,
    query_type: str,
    p_s: float,
    p_l: float,
    sem_weight: float,
    lex_weight: float,
    agreement_bonus: float,
    score_cap: float,
) -> FusionResult:
    del query_type
    left = clamp(sem_weight * p_s, 0.0, 1.0)
    right = clamp(lex_weight * p_l, 0.0, 1.0)
    combined = max(left, right) + agreement_bonus * min(left, right)
    return FusionResult(
        lambda_s=sem_weight,
        lambda_l=lex_weight,
        a=left,
        b=right,
        score=clamp(min(combined, score_cap), 0.0, score_cap),
    )


def fuse_with_weights(
    *,
    query_type: str,
    p_s: float,
    p_l: float,
    weights: Mapping[str, tuple[float, float]],
    agreement_bonus: float = 0.25,
    score_cap: float = 0.98,
) -> FusionResult:
    sem_weight, lex_weight = weights.get(query_type, weights.get("unknown", (1.0, 0.8)))
    return fuse_query_scores(
        query_type=query_type,
        p_s=p_s,
        p_l=p_l,
        sem_weight=sem_weight,
        lex_weight=lex_weight,
        agreement_bonus=agreement_bonus,
        score_cap=score_cap,
    )


def rrf_ranking(
    rankings: Sequence[Sequence[str]], *, k: int = 60
) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, identifier in enumerate(ranking, start=1):
            scores[identifier] = scores.get(identifier, 0.0) + 1.0 / (k + position)
    return scores


def calibrate_judges(
    raw_a: float | None,
    raw_b: float | None,
    *,
    temperature_a: float = 3.0,
    temperature_b: float = 3.0,
) -> RerankCalibration:
    p_a = temperature_scaled_probability(raw_a, temperature=temperature_a)
    p_b = temperature_scaled_probability(raw_b, temperature=temperature_b)
    logit_a = logit(p_a) if p_a is not None else None
    logit_b = logit(p_b) if p_b is not None else None
    available = [value for value in (logit_a, logit_b) if value is not None]
    l_rr = sum(available) / len(available) if available else None
    return RerankCalibration(
        p_a=p_a,
        p_b=p_b,
        logit_a=logit_a,
        logit_b=logit_b,
        l_rr=l_rr,
    )


def final_rerank_score(
    retrieval: float,
    *,
    l_rr: float | None,
    rerank_weight: float = 0.6,
    score_floor: float = 0.02,
    score_cap: float = 0.98,
) -> FinalScore:
    clipped = clamp(retrieval, score_floor, score_cap)
    retrieval_logit = logit(clipped)
    effective_l_rr = retrieval_logit if l_rr is None else l_rr
    weight = clamp(rerank_weight, 0.0, 1.0)
    combined = (1.0 - weight) * retrieval_logit + weight * effective_l_rr
    return FinalScore(
        retrieval_logit=retrieval_logit,
        l_rr=effective_l_rr,
        score=clamp(sigmoid(combined), 0.0, 1.0),
    )


def _ends_sentence(text: str) -> bool:
    return text.strip().endswith(_SENTENCE_END)


def boundary_from_window(
    matched: Sequence[CanonicalWord],
    all_words: Sequence[CanonicalWord],
    *,
    fallback_start_s: float,
    fallback_end_s: float,
    pad_s: float = 0.7,
    sentence_extend_s: float = 1.5,
) -> tuple[float, float]:
    if not matched:
        start_s = max(0.0, fallback_start_s)
        end_s = max(start_s + 0.001, fallback_end_s)
        return start_s, end_s
    matched_positions = sorted({word.word_index for word in matched})
    first_position = matched_positions[0]
    last_position = matched_positions[-1]
    base_start = min(all_words[position].start_s for position in matched_positions)
    base_end = max(all_words[position].end_s for position in matched_positions)
    position_by_index = {word.word_index: index for index, word in enumerate(all_words)}
    first_all_position = position_by_index.get(first_position)
    last_all_position = position_by_index.get(last_position)
    if first_all_position is not None:
        sentence_start = base_start
        scan = first_all_position - 1
        while scan >= 0:
            if _ends_sentence(all_words[scan].text):
                sentence_start = all_words[scan + 1].start_s if scan + 1 < len(all_words) else base_start
                break
            sentence_start = all_words[scan].start_s
            scan -= 1
        if 0.0 <= base_start - sentence_start <= sentence_extend_s:
            base_start = sentence_start
    if last_all_position is not None:
        sentence_end = base_end
        scan = last_all_position
        while scan < len(all_words):
            sentence_end = all_words[scan].end_s
            if _ends_sentence(all_words[scan].text):
                break
            scan += 1
        if 0.0 <= sentence_end - base_end <= sentence_extend_s:
            base_end = sentence_end
    start_s = max(0.0, base_start - max(0.0, pad_s))
    end_s = max(start_s + 0.001, base_end + max(0.0, pad_s))
    return start_s, end_s


def should_merge_topic(
    left_score: float,
    right_score: float,
    *,
    peak_score: float,
    peak_ratio: float,
) -> bool:
    if peak_score <= 0.0:
        return False
    threshold = peak_score * peak_ratio
    return left_score >= threshold and right_score >= threshold
