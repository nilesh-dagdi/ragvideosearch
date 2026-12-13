from __future__ import annotations

from pathlib import Path

from sceneseek.config import Settings
from sceneseek.domain.models import SpeechChunk, Word
from sceneseek.store.metadata import MetadataStore, VideoRow


def _store(settings: Settings) -> MetadataStore:
    return MetadataStore(settings.db_path)


async def test_replace_speech_and_fts_search(tmp_path: Path, settings: Settings) -> None:
    store = _store(settings)
    try:
        words = [
            Word(idx=0, text="hello", start_s=0.0, end_s=0.4, confidence=0.9, lang="en"),
            Word(idx=1, text="world", start_s=0.4, end_s=0.9, confidence=0.9, lang="en"),
        ]
        chunks = [
            SpeechChunk(idx=0, start_s=0.0, end_s=0.9, text="hello world", lang="en", translit="")
        ]
        count_words, count_chunks = await store.replace_speech(
            "vid-1", words, chunks, audio_hash="h1", index_version="sp-v1"
        )
        assert (count_words, count_chunks) == (2, 1)

        hits = await store.search_speech("hello", video_id="vid-1", index_version="sp-v1")
        assert len(hits) == 1
        assert hits[0].text == "hello world"
        assert hits[0].score > 0

        stored = await store.list_words("vid-1")
        assert [w.text for w in stored] == ["hello", "world"]
    finally:
        store.close()


async def test_fts_matches_transliterated_form(tmp_path: Path, settings: Settings) -> None:
    store = _store(settings)
    try:
        chunks = [
            SpeechChunk(idx=0, start_s=0.0, end_s=1.0, text="प्यार", lang="hi", translit="pyAra")
        ]
        await store.replace_speech("vid-2", [], chunks, audio_hash="h2", index_version="sp-v1")
        dev = await store.search_speech("प्यार", video_id="vid-2")
        assert len(dev) == 1
        latin = await store.search_speech("pyAra", video_id="vid-2")
        assert len(latin) == 1
    finally:
        store.close()


async def test_replace_is_idempotent(tmp_path: Path, settings: Settings) -> None:
    store = _store(settings)
    try:
        chunks = [SpeechChunk(idx=0, start_s=0.0, end_s=1.0, text="alpha", lang="en")]
        await store.replace_speech("vid-3", [], chunks, audio_hash="h", index_version="v")
        await store.replace_speech("vid-3", [], chunks, audio_hash="h", index_version="v")
        stored = await store.list_speech_chunks("vid-3")
        assert len(stored) == 1
    finally:
        store.close()


async def test_delete_video_removes_speech(tmp_path: Path, settings: Settings) -> None:
    store = _store(settings)
    try:
        await store.add_video(
            VideoRow(
                id="vid-4",
                filename="f",
                path="p",
                duration_s=1.0,
                fps=25.0,
                width=8,
                height=8,
            )
        )
        chunks = [SpeechChunk(idx=0, start_s=0.0, end_s=1.0, text="gamma", lang="en")]
        await store.replace_speech("vid-4", [], chunks, audio_hash="h", index_version="v")
        assert await store.search_speech("gamma", video_id="vid-4")

        await store.delete_video("vid-4")
        assert await store.search_speech("gamma", video_id="vid-4") == []
        assert await store.list_speech_chunks("vid-4") == []
    finally:
        store.close()
