from __future__ import annotations

from pathlib import Path

import pytest

from sceneseek.domain.errors import InvalidInputError, NotFoundError
from sceneseek.pipeline.search import SearchEngine
from tests.integration.index_env import Env, cleanup_env, make_index_env


def _engine(env: Env, index_version: str) -> SearchEngine:
    return SearchEngine(
        env.settings,
        metadata=env.metadata,
        vectors=env.vectors,
        image_embedder=env.image_embedder,
        text_embedder=env.text_embedder,
        reranker=env.reranker,
        index_version=index_version,
    )


@pytest.mark.asyncio
async def test_search_end_to_end(tmp_path: Path, sample_video: Path) -> None:
    env = await make_index_env(tmp_path, sample_video, vector_mode="per_frame")
    try:
        indexed = await env.indexer.index(env.video_id)
        engine = _engine(env, indexed.index_version)

        hits = await engine.search("a person walking", top_k=5)
        assert hits
        best = hits[0]
        assert 0.0 <= best.score <= 1.0
        assert best.start_s < best.end_s
        assert best.caption is not None
        assert "rerank" in best.matched_by
        assert "retrieval_norm" in best.explain
        assert "visual" in best.explain
        assert "caption" in best.explain

        filtered = await engine.search("a person", video_id=env.video_id, top_k=5)
        assert filtered
        assert all(hit.video_id == env.video_id for hit in filtered)

        no_rerank = await engine.search("a person", rerank=False, top_k=5)
        assert no_rerank
        assert all("rerank" not in hit.matched_by for hit in no_rerank)

        strict = env.settings.model_copy(deep=True)
        strict.search.min_score = 1.1
        strict_engine = SearchEngine(
            strict,
            metadata=env.metadata,
            vectors=env.vectors,
            image_embedder=env.image_embedder,
            text_embedder=env.text_embedder,
            reranker=env.reranker,
            index_version=indexed.index_version,
        )
        assert await strict_engine.search("a person") == []

        with pytest.raises(InvalidInputError):
            await engine.search("   ")
        with pytest.raises(NotFoundError):
            await engine.search("a person", video_id="missing")
    finally:
        await cleanup_env(env)
