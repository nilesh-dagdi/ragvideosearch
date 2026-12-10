"""Application context wiring: settings, stores, and model adapters."""

from __future__ import annotations

from dataclasses import dataclass

from sceneseek.config import Settings, get_settings
from sceneseek.models.factory import ModelBundle, build_models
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
        api_key=resolved.qdrant.api_key,
    )
    models = build_models(resolved)
    return AppContext(
        settings=resolved,
        files=files,
        metadata=metadata,
        vectors=vectors,
        models=models,
    )
