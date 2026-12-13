"""Build remote model adapters from settings."""

from __future__ import annotations

from dataclasses import dataclass

from sceneseek.config import Settings
from sceneseek.models.bge import RemoteBgeEmbedder
from sceneseek.models.http import RemoteHttpClient
from sceneseek.models.ollama_vlm import OllamaVLM
from sceneseek.models.prompts import (
    CAPTION_PROMPT,
    RERANK_PROMPT,
    load_prompt,
    prompt_version,
)
from sceneseek.models.siglip import RemoteSiglipEmbedder


@dataclass
class ModelBundle:
    image_embedder: RemoteSiglipEmbedder
    text_embedder: RemoteBgeEmbedder
    captioner: OllamaVLM
    reranker: OllamaVLM
    embed_client: RemoteHttpClient
    vlm_client: RemoteHttpClient
    caption_prompt_version: str
    rerank_prompt_version: str

    async def aclose(self) -> None:
        await self.embed_client.aclose()
        await self.vlm_client.aclose()


def build_models(settings: Settings) -> ModelBundle:
    embed_client = RemoteHttpClient(
        settings.embed_server.base_url,
        timeout_s=settings.embed_server.timeout_s,
    )
    vlm_client = RemoteHttpClient(
        settings.vlm.base_url,
        timeout_s=settings.vlm.timeout_s,
        attempts=settings.vlm.retries + 1,
    )
    image_embedder = RemoteSiglipEmbedder(embed_client, batch_size=settings.embed_server.batch_size)
    text_embedder = RemoteBgeEmbedder(embed_client, batch_size=settings.embed_server.batch_size)
    vlm = OllamaVLM(
        vlm_client,
        model=settings.vlm.model,
        caption_prompt=load_prompt(CAPTION_PROMPT),
        rerank_prompt=load_prompt(RERANK_PROMPT),
        num_ctx=settings.vlm.num_ctx,
        max_frames=settings.vlm.max_frames,
        concurrency=settings.vlm.concurrency,
        keep_alive=settings.vlm.keep_alive,
    )
    return ModelBundle(
        image_embedder=image_embedder,
        text_embedder=text_embedder,
        captioner=vlm,
        reranker=vlm,
        embed_client=embed_client,
        vlm_client=vlm_client,
        caption_prompt_version=prompt_version(CAPTION_PROMPT),
        rerank_prompt_version=prompt_version(RERANK_PROMPT),
    )
