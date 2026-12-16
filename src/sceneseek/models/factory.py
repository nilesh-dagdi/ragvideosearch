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
    RERANK_STRUCTURED_PROMPT,
    TRANSLATE_PROMPT,
    load_prompt,
    prompt_version,
)
from sceneseek.models.siglip import RemoteSiglipEmbedder
from sceneseek.models.transcribe import RemoteTranscriber
from sceneseek.models.translate import OllamaSpeechTranslator


@dataclass
class ModelBundle:
    image_embedder: RemoteSiglipEmbedder
    text_embedder: RemoteBgeEmbedder
    captioner: OllamaVLM
    reranker: OllamaVLM
    speech_translator: OllamaSpeechTranslator
    embed_client: RemoteHttpClient
    vlm_client: RemoteHttpClient
    caption_prompt_version: str
    rerank_prompt_version: str
    rerank_structured_prompt_version: str
    asr_client: RemoteHttpClient | None = None
    transcriber: RemoteTranscriber | None = None

    async def aclose(self) -> None:
        await self.embed_client.aclose()
        await self.vlm_client.aclose()
        if self.asr_client is not None:
            await self.asr_client.aclose()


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
        rerank_structured_prompt=load_prompt(RERANK_STRUCTURED_PROMPT),
        num_ctx=settings.vlm.num_ctx,
        max_frames=settings.vlm.max_frames,
        structured_max_frames=settings.search.rerank_frames,
        concurrency=settings.vlm.concurrency,
        keep_alive=settings.vlm.keep_alive,
    )
    speech_translator = OllamaSpeechTranslator(
        vlm_client,
        model=settings.vlm.model,
        prompt=load_prompt(TRANSLATE_PROMPT),
        keep_alive=settings.vlm.keep_alive,
    )
    asr_client: RemoteHttpClient | None = None
    transcriber: RemoteTranscriber | None = None
    if settings.asr.enabled:
        asr_client = RemoteHttpClient(
            settings.asr.base_url,
            timeout_s=settings.asr.timeout_s,
            attempts=settings.asr.retries + 1,
        )
        transcriber = RemoteTranscriber(
            asr_client,
            model=settings.asr.model,
            prefer_lang=settings.asr.language,
        )
    return ModelBundle(
        image_embedder=image_embedder,
        text_embedder=text_embedder,
        captioner=vlm,
        reranker=vlm,
        speech_translator=speech_translator,
        embed_client=embed_client,
        vlm_client=vlm_client,
        caption_prompt_version=prompt_version(CAPTION_PROMPT),
        rerank_prompt_version=prompt_version(RERANK_PROMPT),
        rerank_structured_prompt_version=prompt_version(RERANK_STRUCTURED_PROMPT),
        asr_client=asr_client,
        transcriber=transcriber,
    )
