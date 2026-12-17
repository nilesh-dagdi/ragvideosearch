from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sceneseek.config import load_settings
from sceneseek.domain.errors import AsrError
from sceneseek.domain.models import Transcript, Word
from sceneseek.models.fakes import (
    FakeCaptioner,
    FakeImageEmbedder,
    FakeTextEmbedder,
    FakeTranscriber,
)
from sceneseek.pipeline import indexing as indexing_mod
from sceneseek.pipeline.indexing import Indexer
from sceneseek.store.files import FileStore
from sceneseek.store.metadata import MetadataStore, VideoRow, _fts_expression


class FakeSpeechVectors:
    def __init__(self) -> None:
        self.ensured: list[int] = []
        self.upserted: list[Any] = []

    async def ensure_speech(self, *, text_dim: int) -> None:
        self.ensured.append(text_dim)

    async def upsert_speech(self, points: Any, *, wait: bool = True) -> None:
        self.upserted.extend(points)


class FakeAsrClient:
    def __init__(self, loaded: bool = True) -> None:
        self._loaded = loaded

    async def get_json(self, path: str) -> dict[str, Any]:
        return {"status": "ok", "loaded": self._loaded, "model": "large-v3"}


class RaisingTranscriber:
    model_version = "fake-asr-v1"

    async def transcribe(self, wav: bytes, *, prefer_lang: str | None = None) -> Transcript:
        raise AsrError("asr boom")


def _make(
    tmp_path: Path, transcriber: Any, *, asr_client: Any | None = "default"
) -> tuple[MetadataStore, FakeSpeechVectors, Indexer]:
    settings = load_settings(paths={"data_dir": str(tmp_path)}, asr={"enabled": True})
    settings.ensure_dirs()
    metadata = MetadataStore(settings.db_path)
    files = FileStore(settings.data_dir)
    vectors = FakeSpeechVectors()
    client = FakeAsrClient() if asr_client == "default" else asr_client
    indexer = Indexer(
        settings,
        metadata=metadata,
        vectors=vectors,
        files=files,
        image_embedder=FakeImageEmbedder(dim=4),
        text_embedder=FakeTextEmbedder(dim=4),
        captioner=FakeCaptioner(),
        caption_prompt_version="t",
        transcriber=transcriber,
        asr_client=client,
    )
    return metadata, vectors, indexer


def _fake_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        indexing_mod,
        "extract_audio_wav",
        lambda path, out, **kw: (
            out.parent.mkdir(parents=True, exist_ok=True),
            out.write_bytes(b"RIFFwav"),
            out,
        )[2],
    )
    monkeypatch.setattr(indexing_mod, "read_wav_bytes", lambda path: b"RIFFwav-bytes")


def test_fts_expression_quotes_apostrophe_tokens() -> None:
    assert _fts_expression("today's", phrase=False) == '"today\'s"'
    assert _fts_expression("today's news", phrase=False) == '"today\'s" "news"'
    assert _fts_expression("today's news", phrase=True) == '"today\'s news"'


@pytest.mark.asyncio
async def test_index_speech_stores_words_chunks_and_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_audio(monkeypatch)
    metadata, vectors, indexer = _make(tmp_path, FakeTranscriber(words=["hello", "there"]))
    await metadata.add_video(
        VideoRow(id="v1", filename="f", path="p", duration_s=2.0, fps=25.0, width=8, height=8)
    )
    meta = SimpleNamespace(has_audio=True, duration_s=2.0)

    await indexer._index_speech("v1", Path("ignored"), meta)  # type: ignore[arg-type]

    assert vectors.ensured == [4]
    assert len(vectors.upserted) == 1
    row = await metadata.get_video("v1")
    assert row is not None
    assert row.speech_status == "ready"
    assert row.speech_chunks == 1
    assert row.speech_words == 2
    hits = await metadata.search_speech("hello", video_id="v1")
    assert len(hits) == 1
    metadata.close()


@pytest.mark.asyncio
async def test_index_speech_failure_does_not_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_audio(monkeypatch)
    metadata, vectors, indexer = _make(tmp_path, RaisingTranscriber())
    await metadata.add_video(
        VideoRow(id="v2", filename="f", path="p", duration_s=2.0, fps=25.0, width=8, height=8)
    )
    meta = SimpleNamespace(has_audio=True, duration_s=2.0)

    await indexer._index_speech("v2", Path("ignored"), meta)  # type: ignore[arg-type]

    assert vectors.upserted == []
    row = await metadata.get_video("v2")
    assert row is not None
    assert row.speech_status == "failed"
    assert "asr boom" in (row.speech_error or "")
    metadata.close()


@pytest.mark.asyncio
async def test_index_speech_skips_when_no_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def _boom(*a: object, **k: object) -> Path:
        calls.append(1)
        raise AssertionError("must not extract audio when none present")

    monkeypatch.setattr(indexing_mod, "extract_audio_wav", _boom)
    metadata, vectors, indexer = _make(tmp_path, FakeTranscriber())
    await metadata.add_video(
        VideoRow(id="v3", filename="f", path="p", duration_s=2.0, fps=25.0, width=8, height=8)
    )
    meta = SimpleNamespace(has_audio=False, duration_s=2.0)

    await indexer._index_speech("v3", Path("ignored"), meta)  # type: ignore[arg-type]

    assert calls == []
    assert vectors.upserted == []
    row = await metadata.get_video("v3")
    assert row is not None and row.speech_status == "none"
    metadata.close()


@pytest.mark.asyncio
async def test_index_speech_noop_when_disabled(tmp_path: Path) -> None:
    settings = load_settings(paths={"data_dir": str(tmp_path)}, asr={"enabled": False})
    settings.ensure_dirs()
    metadata = MetadataStore(settings.db_path)
    vectors = FakeSpeechVectors()
    indexer = Indexer(
        settings,
        metadata=metadata,
        vectors=vectors,
        files=FileStore(settings.data_dir),
        image_embedder=FakeImageEmbedder(dim=4),
        text_embedder=FakeTextEmbedder(dim=4),
        captioner=FakeCaptioner(),
        caption_prompt_version="t",
        transcriber=FakeTranscriber(),
    )
    await indexer._index_speech("v4", Path("x"), SimpleNamespace(has_audio=True, duration_s=2.0))  # type: ignore[arg-type]
    assert vectors.upserted == []
    metadata.close()


@pytest.mark.asyncio
async def test_index_speech_unavailable_when_asr_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*a: object, **k: object) -> Path:
        raise AssertionError("must not extract audio when ASR unavailable")

    monkeypatch.setattr(indexing_mod, "extract_audio_wav", _boom)
    metadata, vectors, indexer = _make(
        tmp_path, FakeTranscriber(), asr_client=FakeAsrClient(loaded=False)
    )
    await metadata.add_video(
        VideoRow(id="v5", filename="f", path="p", duration_s=2.0, fps=25.0, width=8, height=8)
    )
    meta = SimpleNamespace(has_audio=True, duration_s=2.0)

    await indexer._index_speech("v5", Path("ignored"), meta)  # type: ignore[arg-type]

    assert vectors.upserted == []
    row = await metadata.get_video("v5")
    assert row is not None and row.speech_status == "unavailable"
    metadata.close()


def test_word_model_defaults() -> None:
    w = Word(idx=0, text="x", start_s=0.0, end_s=0.1)
    assert w.confidence == 0.0 and w.lang == ""
