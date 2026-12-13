from __future__ import annotations

from sceneseek.config import AsrConfig
from sceneseek.domain.models import SpeechChunk, Word
from sceneseek.pipeline.speech import build_chunks, latinize


def _words(items: list[tuple[str, float, float, str]]) -> list[Word]:
    return [
        Word(idx=index, text=text, start_s=start, end_s=end, confidence=0.9, lang=lang)
        for index, (text, start, end, lang) in enumerate(items)
    ]


def test_build_groups_words_into_chunks_until_sentence_end() -> None:
    cfg = AsrConfig(chunk_target_s=2.0, chunk_max_s=4.0, chunk_min_pause_s=0.6)
    words = _words(
        [
            ("the", 0.0, 0.3, "en"),
            ("quick", 0.3, 0.6, "en"),
            ("fox.", 0.6, 1.0, "en"),
            ("jumps", 1.2, 1.6, "en"),
            ("high.", 1.6, 2.2, "en"),
        ]
    )
    chunks = build_chunks(words, cfg)
    assert len(chunks) >= 2
    assert chunks[0].text.startswith("the quick")
    assert chunks[0].end_s == 1.0


def test_build_forces_break_at_max_duration() -> None:
    cfg = AsrConfig(chunk_target_s=2.0, chunk_max_s=2.0, chunk_min_pause_s=0.6)
    words = _words([(f"w{i}", i * 0.9, i * 0.9 + 0.5, "en") for i in range(5)])
    chunks = build_chunks(words, cfg)
    assert all(chunk.end_s - chunk.start_s <= cfg.chunk_max_s + 1e-6 for chunk in chunks)
    assert chunks[-1].idx == len(chunks) - 1


def test_build_empty_returns_none() -> None:
    assert build_chunks([], AsrConfig()) == []


def test_transliterate_disabled_leaves_blank() -> None:
    cfg = AsrConfig(transliterate=False)
    words = _words([("प्यार", 0.0, 0.5, "hi")])
    chunks = build_chunks(words, cfg)
    assert chunks[0].translit == ""


def test_latinize_transliterates_devanagari() -> None:
    assert latinize("प्यार").startswith("pyar")


def test_latinize_leaves_latin_blank() -> None:
    assert latinize("hello world") == ""


def test_chunks_are_ordered_and_indexed() -> None:
    cfg = AsrConfig(chunk_target_s=1.0, chunk_max_s=1.2, chunk_min_pause_s=0.5)
    words = _words([(f"w{i}", i * 1.1, i * 1.1 + 0.5, "en") for i in range(4)])
    chunks = build_chunks(words, cfg)
    assert [chunk.idx for chunk in chunks] == list(range(len(chunks)))
    assert all(isinstance(chunk, SpeechChunk) for chunk in chunks)
