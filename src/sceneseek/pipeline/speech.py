"""Group ASR words into searchable transcript chunks + Latin transliteration.

Kept pure and side-effect free so chunking and transliteration can be unit
tested without a model or the network.
"""

from __future__ import annotations

import re

from sceneseek.config import AsrConfig
from sceneseek.domain.models import SpeechChunk, Word

_SENTENCE_END = tuple("。.!!?\u0964\u0965")  # includes Devanagari danda
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_MULTI_SPACE = re.compile(r"\s+")
_PUNCT_SPACE = re.compile(r"\s+([.,!?;:\u0964\u0965])")
_TOKEN_STRIP = ".,!?;:\"'()[]{}\u2026\u2013\u2014-/\\|@#$%^&*\u0964\u0965"
_STOP = {
    "when",
    "where",
    "what",
    "who",
    "how",
    "why",
    "said",
    "say",
    "says",
    "told",
    "tell",
    "mention",
    "mentions",
    "line",
    "quote",
    "is",
    "are",
    "was",
    "the",
    "and",
    "that",
    "this",
    "does",
    "did",
    "you",
    "your",
    "i",
    "it",
    "in",
    "on",
    "to",
    "of",
    "a",
    "he",
    "she",
    "they",
    "we",
}


def tokenize(text: str) -> list[str]:
    """Whitespace tokens with surrounding punctuation stripped, lowercased.

    Whitespace splitting (not a char-class regex) keeps Indic words intact —
    Devanagari vowel marks are combining characters a ``\\w`` regex would split.
    """
    tokens = []
    for raw in text.split():
        token = raw.strip(_TOKEN_STRIP).lower()
        if token:
            tokens.append(token)
    return tokens


def _meaningful(tokens: list[str]) -> list[str]:
    return [tok for tok in tokens if len(tok) >= 2 and tok not in _STOP]


def _clean_token(word: str) -> str:
    tokens = tokenize(word)
    return tokens[0] if tokens else word.strip().lower()


def _join_words(words: list[Word]) -> str:
    tokens = [word.text.strip() for word in words if word.text.strip()]
    text = _MULTI_SPACE.sub(" ", " ".join(tokens)).strip()
    return _PUNCT_SPACE.sub(r"\1", text)


def latinize(text: str) -> str:
    """Return a lowercase Latin (ITRANS) form for Devanagari text, else empty."""
    if not _DEVANAGARI.search(text):
        return ""
    try:
        from indic_transliteration import sanscript
    except ImportError:  # pragma: no cover - optional dependency
        return ""
    roman = sanscript.transliterate(text, sanscript.DEVANAGARI, sanscript.ITRANS)
    return _MULTI_SPACE.sub(" ", roman).strip().lower()


def build_chunks(words: list[Word], cfg: AsrConfig) -> list[SpeechChunk]:
    """Group words into ~``chunk_target_s`` windows, broken at sentence ends."""
    if not words:
        return []
    order = sorted(words, key=lambda word: (word.start_s, word.idx))
    chunks: list[SpeechChunk] = []
    buffer: list[Word] = []

    def flush() -> None:
        if not buffer:
            return
        text = _join_words(buffer)
        if text:
            last = buffer[-1]
            chunks.append(
                SpeechChunk(
                    idx=len(chunks),
                    start_s=buffer[0].start_s,
                    end_s=last.end_s,
                    text=text,
                    lang=last.lang or order[0].lang,
                    translit=latinize(text) if cfg.transliterate else "",
                )
            )
        buffer.clear()

    for position, word in enumerate(order):
        if buffer and (word.end_s - buffer[0].start_s) > cfg.chunk_max_s:
            flush()
        buffer.append(word)
        span = word.end_s - buffer[0].start_s
        ends_sentence = word.text.strip().endswith(_SENTENCE_END)
        next_word = order[position + 1] if position + 1 < len(order) else None
        pause_next = (
            next_word is not None and (next_word.start_s - word.end_s) >= cfg.chunk_min_pause_s
        )
        if (ends_sentence and span >= cfg.chunk_target_s * 0.4) or (
            pause_next and span >= cfg.chunk_target_s
        ):
            flush()
    flush()
    return chunks


def refine_span(
    query: str,
    words: list[Word],
    *,
    threshold: int = 80,
    pad: float = 0.0,
    transliterate: bool = True,
) -> tuple[float, float, list[str]] | None:
    """Align query tokens to word timestamps, returning a padded (start, end, words).

    Matches each query token to its closest transcript word using ``rapidfuzz``,
    also comparing a Latin transliteration of Devanagari words so a roman query
    ("pyaar") can hit spoken Hindi ("प्यार"). Returns None if nothing clears the
    fuzzy ``threshold`` (0-100).
    """
    query_tokens = _meaningful(tokenize(query))
    if not query_tokens or not words:
        return None
    try:
        from rapidfuzz import fuzz
    except ImportError:  # pragma: no cover - optional dependency
        return None
    cleaned = [
        (_clean_token(word.text), latinize(word.text) if transliterate else "", word)
        for word in words
    ]
    starts: list[float] = []
    ends: list[float] = []
    matched: list[str] = []
    for token in query_tokens:
        best_score = -1.0
        best_word: Word | None = None
        for text, latin, word in cleaned:
            score = fuzz.ratio(token, text)
            if latin:
                score = max(score, fuzz.ratio(token, latin))
            if score > best_score:
                best_score, best_word = score, word
        if best_word is not None and best_score >= threshold:
            starts.append(best_word.start_s)
            ends.append(best_word.end_s)
            matched.append(best_word.text.strip())
    if not matched:
        return None
    start = max(0.0, min(starts) - pad)
    end = max(ends) + pad
    return start, end, matched
