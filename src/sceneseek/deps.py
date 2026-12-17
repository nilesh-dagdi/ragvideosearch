"""Application context wiring: settings, stores, and model adapters."""

from __future__ import annotations

from dataclasses import dataclass

from sceneseek.config import Settings, get_settings
from sceneseek.models.factory import ModelBundle, build_models
from sceneseek.pipeline.indexing import Indexer
from sceneseek.pipeline.search import SearchEngine
from sceneseek.store.files import FileStore
from sceneseek.store.metadata import MetadataStore
from sceneseek.store.vector import QdrantVectorStore


@dataclass
class AppContext:
    settings: Settings
    files: FileStore
    metadata: MetadataStore
    vectors: QdrantVectorStore
    models: ModelBundle

    async def aclose(self) -> None:
        await self.models.aclose()
        await self.vectors.aclose()
        self.metadata.close()


async def build_context(settings: Settings | None = None) -> AppContext:
    resolved = settings or get_settings()
    resolved.ensure_dirs()
    metadata = MetadataStore(resolved.db_path)
    files = FileStore(
        resolved.data_dir,
        allowed_ext=resolved.limits.allowed_ext,
        max_bytes=resolved.limits.max_upload_mb * 1024 * 1024,
    )
    vectors = QdrantVectorStore(
        resolved.qdrant.url,
        segments_collection=resolved.qdrant.collection,
        frames_collection=resolved.qdrant.frames_collection,
        speech_collection=resolved.qdrant.speech_collection,
        api_key=resolved.qdrant.api_key,
        timeout_s=resolved.qdrant.timeout_s,
    )
    models = build_models(resolved)
    return AppContext(
        settings=resolved,
        files=files,
        metadata=metadata,
        vectors=vectors,
        models=models,
    )


def build_indexer(context: AppContext) -> Indexer:
    return Indexer(
        context.settings,
        metadata=context.metadata,
        vectors=context.vectors,
        files=context.files,
        image_embedder=context.models.image_embedder,
        text_embedder=context.models.text_embedder,
        captioner=context.models.captioner,
        caption_prompt_version=context.models.caption_prompt_version,
        transcriber=context.models.transcriber,
        asr_client=context.models.asr_client,
    )


def build_search_engine(context: AppContext, index_version: str) -> SearchEngine:
    return SearchEngine(
        context.settings,
        metadata=context.metadata,
        vectors=context.vectors,
        image_embedder=context.models.image_embedder,
        text_embedder=context.models.text_embedder,
        reranker=context.models.reranker,
        index_version=index_version,
        speech_translator=getattr(context.models, "speech_translator", None),
        speech_query_understanding=context.models.speech_query_understanding,
        speech_judge_a=context.models.speech_judge_a,
        speech_judge_b=context.models.speech_judge_b,
    )
