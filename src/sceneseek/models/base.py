"""Model ports (Protocols).

Pipelines depend only on these interfaces. Implementations live in sibling
modules (HTTP adapters for the remote model server / Ollama) and in `fakes`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from sceneseek.domain.models import Caption, RerankJudgment, SegmentFrames, Transcript

FloatMatrix = NDArray[np.float32]
SpeechQueryType = Literal["quote", "phrase_intent", "topic", "unknown"]


@dataclass(frozen=True, slots=True)
class SpeechQueryUnderstanding:
    query_type: SpeechQueryType
    variants: tuple[str, ...]
    keywords: tuple[str, ...] = ()


@runtime_checkable
class ImageEmbedder(Protocol):
    """Image-text embedding model (SigLIP 2) living in a shared vector space."""

    @property
    def dim(self) -> int: ...

    async def embed_images(self, images: Sequence[bytes]) -> FloatMatrix:
        """Return L2-normalized image embeddings, shape (n, dim)."""
        ...

    async def embed_text(self, texts: Sequence[str]) -> FloatMatrix:
        """Return L2-normalized text embeddings, shape (n, dim)."""
        ...


@runtime_checkable
class TextEmbedder(Protocol):
    """Dense text embedding model (BGE-M3)."""

    @property
    def dim(self) -> int: ...

    async def embed(self, texts: Sequence[str]) -> FloatMatrix:
        """Return L2-normalized embeddings, shape (n, dim)."""
        ...


@runtime_checkable
class Captioner(Protocol):
    """Structured captioning of segments using a VLM."""

    async def caption(self, segments: Sequence[SegmentFrames]) -> list[Caption | None]:
        """Return one caption (or None on failure) per input segment."""
        ...


@runtime_checkable
class Reranker(Protocol):
    """Scores how well each segment matches a query."""

    async def score(self, query: str, items: Sequence[SegmentFrames]) -> list[float]:
        """Return a relevance score in [0, 1] per item."""
        ...


@runtime_checkable
class StructuredReranker(Protocol):
    """Optional structured VLM reranker port used by the calibrated pipeline."""

    async def score_evidence(
        self,
        query: str,
        items: Sequence[SegmentFrames],
        *,
        rewrites: Sequence[str] = (),
    ) -> list[RerankJudgment]:
        """Return one structured judgment per input segment."""
        ...


@runtime_checkable
class SpeechTranslator(Protocol):
    """Optional English-to-Hindi query translator for speech search."""

    async def translate(self, text: str) -> str | None:
        """Return a Hindi translation, or None when unavailable."""
        ...


@runtime_checkable
class Transcriber(Protocol):
    """Speech-to-text with word-level timestamps (faster-whisper on vaultstack)."""

    @property
    def model_version(self) -> str:
        """Stable identifier for the ASR backend (model + variant)."""
        ...

    async def transcribe(self, wav: bytes, *, prefer_lang: str | None = None) -> Transcript:
        """Transcribe a 16 kHz mono PCM WAV; word timestamps + language."""
        ...


@runtime_checkable
class SpeechQueryExpander(Protocol):
    async def expand(self, query: str) -> SpeechQueryUnderstanding | None: ...


@runtime_checkable
class SpeechJudge(Protocol):
    async def score(self, query: str, text: str) -> float | None: ...
