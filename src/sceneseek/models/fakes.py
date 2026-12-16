"""Deterministic fake model implementations for tests.

Vectors are derived from SHA-256 of the input, so identical inputs always yield
identical, L2-normalized vectors. Tests can also register explicit vectors to
control retrieval behaviour.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from sceneseek.domain.models import (
    Caption,
    Person,
    RerankJudgment,
    SegmentFrames,
    Transcript,
    Word,
)
from sceneseek.models.base import FloatMatrix


def _normalize(vector: NDArray[np.float32]) -> NDArray[np.float32]:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector
    return (vector / norm).astype(np.float32)


def _hash_vector(key: bytes, dim: int) -> NDArray[np.float32]:
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "big", signed=False)
    rng = np.random.default_rng(seed)
    return _normalize(rng.standard_normal(dim).astype(np.float32))


class _VectorRegistry:
    def __init__(self, dim: int) -> None:
        self._dim = dim
        self._overrides: dict[bytes, NDArray[np.float32]] = {}

    @property
    def dim(self) -> int:
        return self._dim

    def register(self, key: str | bytes, vector: Sequence[float]) -> None:
        raw = key.encode("utf-8") if isinstance(key, str) else key
        arr = np.asarray(vector, dtype=np.float32)
        if arr.shape != (self._dim,):
            raise ValueError(f"expected vector of shape ({self._dim},), got {arr.shape}")
        self._overrides[raw] = _normalize(arr)

    def vector(self, key: str | bytes) -> NDArray[np.float32]:
        raw = key.encode("utf-8") if isinstance(key, str) else key
        override = self._overrides.get(raw)
        if override is not None:
            return override
        return _hash_vector(raw, self._dim)


class FakeImageEmbedder:
    def __init__(self, dim: int = 16) -> None:
        self._registry = _VectorRegistry(dim)

    @property
    def dim(self) -> int:
        return self._registry.dim

    def register_image(self, image: bytes, vector: Sequence[float]) -> None:
        self._registry.register(image, vector)

    def register_text(self, text: str, vector: Sequence[float]) -> None:
        self._registry.register(text, vector)

    async def embed_images(self, images: Sequence[bytes]) -> FloatMatrix:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._registry.vector(image) for image in images]).astype(np.float32)

    async def embed_text(self, texts: Sequence[str]) -> FloatMatrix:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._registry.vector(text) for text in texts]).astype(np.float32)


class FakeTextEmbedder:
    def __init__(self, dim: int = 16) -> None:
        self._registry = _VectorRegistry(dim)

    @property
    def dim(self) -> int:
        return self._registry.dim

    def register(self, text: str, vector: Sequence[float]) -> None:
        self._registry.register(text, vector)

    async def embed(self, texts: Sequence[str]) -> FloatMatrix:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._registry.vector(text) for text in texts]).astype(np.float32)


class FakeCaptioner:
    def __init__(self, fail_indices: set[int] | None = None) -> None:
        self._fail_indices = fail_indices or set()

    async def caption(self, segments: Sequence[SegmentFrames]) -> list[Caption | None]:
        results: list[Caption | None] = []
        for seg in segments:
            if seg.index in self._fail_indices:
                results.append(None)
                continue
            results.append(
                Caption(
                    summary=f"Segment {seg.index} from {seg.start_s:.1f}s to {seg.end_s:.1f}s",
                    actions=["person walks slowly"],
                    objects=["ground", "sky"],
                    scene="outdoors, daytime",
                    people=[
                        Person(
                            description="a person",
                            emotion="neutral",
                            body_language="standing",
                        )
                    ],
                    mood="calm",
                    tags=["test", "fixture"],
                )
            )
        return results


class FakeReranker:
    def __init__(self, force_scores: Sequence[float] | None = None) -> None:
        self._force_scores = list(force_scores) if force_scores is not None else None

    async def score(self, query: str, items: Sequence[SegmentFrames]) -> list[float]:
        if self._force_scores is not None:
            if len(self._force_scores) != len(items):
                raise ValueError("force_scores length must match items")
            return [min(1.0, max(0.0, s)) for s in self._force_scores]
        scores = []
        for item in items:
            digest = hashlib.sha256(f"{query}|{item.video_id}|{item.index}".encode()).digest()
            scores.append(digest[0] / 255.0)
        return scores

    async def score_evidence(
        self,
        query: str,
        items: Sequence[SegmentFrames],
        *,
        rewrites: Sequence[str] = (),
    ) -> list[RerankJudgment]:
        scores = await self.score(query, items)
        return [
            RerankJudgment(
                status="ok" if score >= 0.5 else "rejected",
                match=score >= 0.5,
                reported_confidence=score,
                probability=score,
                probability_source="reported",
                calibrated=False,
                reason="fake structured rerank",
                evidence=[],
            )
            for score in scores
        ]


class FakeTranscriber:
    """Deterministic ASR fake; words derived from the audio bytes hash."""

    def __init__(self, *, language: str = "en", words: Sequence[str] | None = None) -> None:
        self._language = language
        self._words = list(words) if words is not None else ["hello", "there", "friend"]
        self.calls = 0

    @property
    def model_version(self) -> str:
        return "fake-asr-v1"

    async def transcribe(self, wav: bytes, *, prefer_lang: str | None = None) -> Transcript:
        self.calls += 1
        words = [
            Word(
                idx=index,
                text=text,
                start_s=index * 0.5,
                end_s=index * 0.5 + 0.4,
                confidence=0.9,
                lang=prefer_lang or self._language,
            )
            for index, text in enumerate(self._words)
        ]
        return Transcript(
            language=prefer_lang or self._language,
            language_probability=0.95,
            duration_s=0.4 + 0.5 * max(0, len(words) - 1),
            words=words,
        )
