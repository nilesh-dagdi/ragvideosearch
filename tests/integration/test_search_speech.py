from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import AsyncQdrantClient

from sceneseek.config import Settings, get_settings, load_settings
from sceneseek.domain.models import Word
from sceneseek.ids import speech_chunk_id
from sceneseek.models.fakes import FakeImageEmbedder, FakeReranker, FakeTextEmbedder
from sceneseek.pipeline.indexing import compute_speech_version
from sceneseek.pipeline.search import SearchEngine
from sceneseek.pipeline.speech import build_chunks
from sceneseek.store.metadata import MetadataStore, VideoRow
from sceneseek.store.vector import QdrantVectorStore, SpeechPoint

_VERSION = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


async def _make_engine(
    tmp_path: Path,
    *,
    search_overrides: dict[str, object] | None = None,
):
    search_config: dict[str, object] = {"rerank": False, "speech_min_score": 0.0}
    if search_overrides:
        search_config.update(search_overrides)
    settings: Settings = load_settings(
        paths={"data_dir": str(tmp_path)},
        asr={"enabled": True},
        search=search_config,
    )
    settings.ensure_dirs()
    base = get_settings()
    client = AsyncQdrantClient(url=base.qdrant.url, timeout=30)
    try:
        await client.get_collections()
    except Exception as exc:  # pragma: no cover - environment dependent
        await client.close()
        pytest.skip(f"qdrant not reachable: {exc}")
    suffix = uuid.uuid4().hex[:8]
    vectors = QdrantVectorStore(
        base.qdrant.url,
        segments_collection=f"segments_p2_{suffix}",
        frames_collection=f"frames_p2_{suffix}",
        speech_collection=f"speech_p2_{suffix}",
        client=client,
    )
    metadata = MetadataStore(settings.db_path)
    await metadata.add_video(
        VideoRow(
            id="movie",
            filename="m",
            path="m",
            duration_s=10.0,
            fps=25.0,
            width=8,
            height=8,
            status="ready",
        )
    )
    words = [
        Word(idx=0, text="रंजीत", start_s=3.0, end_s=3.6, confidence=0.9, lang="hi"),
        Word(idx=1, text="साथ", start_s=3.6, end_s=3.9, confidence=0.9, lang="hi"),
        Word(idx=2, text="मैं", start_s=7.0, end_s=7.2, confidence=0.9, lang="hi"),
    ]
    chunks = build_chunks(words, settings.asr)
    version = compute_speech_version(settings)
    await vectors.ensure_speech(text_dim=4)
    points = [
        SpeechPoint(
            video_id="movie",
            chunk_id=speech_chunk_id("movie", chunk.idx, version),
            index=chunk.idx,
            start_s=chunk.start_s,
            end_s=chunk.end_s,
            index_version=version,
            text=chunk.text,
            lang=chunk.lang,
            vector=_VERSION,
        )
        for chunk in chunks
    ]
    await vectors.upsert_speech(points)
    await metadata.replace_speech("movie", words, chunks, audio_hash="h", index_version=version)
    await metadata.update_video("movie", speech_status="ready", speech_version=version)

    text_embedder = FakeTextEmbedder(dim=4)
    text_embedder.register("रंजीत", _VERSION.tolist())
    for chunk in chunks:
        text_embedder.register(chunk.text, _VERSION.tolist())
    engine = SearchEngine(
        settings,
        metadata=metadata,
        vectors=vectors,
        image_embedder=FakeImageEmbedder(dim=4),
        text_embedder=text_embedder,
        reranker=FakeReranker(),
        index_version="v-test",
    )
    return settings, metadata, vectors, engine


@pytest.mark.asyncio
async def test_speech_channel_returns_timed_hit(tmp_path: Path) -> None:
    _, metadata, vectors, engine = await _make_engine(tmp_path)
    try:
        hits = await engine.search("रंजीत", channels=["speech"])
        assert hits, "expected at least one speech hit"
        top = hits[0]
        assert top.matched_by == ["speech"]
        assert top.transcript and "रंजीत" in top.transcript
        assert "रंजीत" in top.matched_words
        # boundary refinement should place the hit around the 3.0-3.9s window
        assert top.start_s <= 3.5 <= top.end_s
        assert top.video_id == "movie"
    finally:
        await vectors.delete_collections()
        await vectors.aclose()
        metadata.close()


@pytest.mark.asyncio
async def test_speech_only_when_no_visual(tmp_path: Path) -> None:
    _, metadata, vectors, engine = await _make_engine(tmp_path)
    try:
        hits = await engine.search("some phrase about रंजीत", channels=["speech"])
        assert all("speech" in hit.matched_by for hit in hits)
    finally:
        await vectors.delete_collections()
        await vectors.aclose()
        metadata.close()


@pytest.mark.asyncio
async def test_speech_v2_returns_calibrated_explain_and_breakdown(tmp_path: Path) -> None:
    _settings, metadata, vectors, engine = await _make_engine(
        tmp_path,
        search_overrides={
            "speech_fusion_mode": "v2",
            "speech_tau": 0.0,
            "speech_rerank_k": 10,
        },
    )
    try:
        hits = await engine.search("रंजीत", channels=["speech"])
        assert hits
        top = hits[0]
        assert top.matched_by == ["speech"]
        for key in (
            "query_type",
            "variants",
            "sem",
            "lex",
            "z_s",
            "z_l",
            "p_s",
            "p_l",
            "R",
            "F",
            "matched_window",
            "boundaries_source",
            "asr_flags",
        ):
            assert key in top.explain
        assert top.explain["speech_alias_bonus"] == 0.0
        assert top.explain["matched_window"]
        assert any(step.step.startswith("7. Final score") for step in top.breakdown)
        assert top.start_s <= 3.5 <= top.end_s
    finally:
        await vectors.delete_collections()
        await vectors.aclose()
        metadata.close()


@pytest.mark.asyncio
async def test_no_speech_index_returns_empty(tmp_path: Path) -> None:
    _settings, metadata, vectors, engine = await _make_engine(tmp_path)
    try:
        # video row without speech_version -> skip silently for that video
        await metadata.update_video("movie", speech_version=None, speech_status="none")
        hits = await engine.search("रंजीत", video_id="movie", channels=["speech"])
        assert hits == []
    finally:
        await vectors.delete_collections()
        await vectors.aclose()
        metadata.close()
