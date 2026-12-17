"""Qdrant vector store: named-vector segments + per-frame vectors with RRF fusion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from qdrant_client import AsyncQdrantClient, models

from sceneseek.domain.errors import StorageError
from sceneseek.domain.models import Caption
from sceneseek.ids import frame_id, segment_id


def segment_point_id(video_id: str, index: int, index_version: str) -> str:
    return segment_id(video_id, index, index_version)


def frame_point_id(segment_id: str, frame_ts: float, index_version: str) -> str:
    return frame_id(segment_id, frame_ts, index_version)


@dataclass(frozen=True, slots=True)
class SegmentPoint:
    video_id: str
    segment_id: str
    index: int
    start_s: float
    end_s: float
    index_version: str
    vector_mode: Literal["mean", "per_frame"]
    caption: Caption | None
    caption_text: str
    visual: NDArray[np.float32]
    caption_vector: NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class FramePoint:
    video_id: str
    segment_id: str
    index: int
    frame_ts: float
    index_version: str
    visual: NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class SegmentHit:
    segment_id: str
    video_id: str
    index: int
    start_s: float
    end_s: float
    score: float
    caption: Caption | None


@dataclass(frozen=True, slots=True)
class FrameHit:
    video_id: str
    segment_id: str
    index: int
    frame_ts: float
    score: float


@dataclass(frozen=True, slots=True)
class SpeechPoint:
    video_id: str
    chunk_id: str
    index: int
    start_s: float
    end_s: float
    index_version: str
    text: str
    lang: str
    vector: NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class SpeechHit:
    chunk_id: str
    video_id: str
    index: int
    start_s: float
    end_s: float
    text: str
    lang: str
    score: float


def _caption_from_payload(payload: dict[str, Any]) -> Caption | None:
    raw = payload.get("caption_json")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return Caption.model_validate_json(raw)
    except ValueError:
        return None


def _filter(
    video_id: str | None,
    index_version: str | None,
) -> models.Filter | None:
    conditions: list[models.Condition] = []
    if video_id is not None:
        conditions.append(
            models.FieldCondition(key="video_id", match=models.MatchValue(value=video_id))
        )
    if index_version is not None:
        conditions.append(
            models.FieldCondition(key="index_version", match=models.MatchValue(value=index_version))
        )
    return models.Filter(must=conditions) if conditions else None


class QdrantVectorStore:
    def __init__(
        self,
        url: str,
        *,
        segments_collection: str = "segments",
        frames_collection: str = "frames",
        speech_collection: str = "speech",
        api_key: str | None = None,
        timeout_s: float = 30.0,
        client: AsyncQdrantClient | None = None,
    ) -> None:
        self._client = client or AsyncQdrantClient(url=url, api_key=api_key, timeout=int(timeout_s))
        self._segments = segments_collection
        self._frames = frames_collection
        self._speech = speech_collection

    async def aclose(self) -> None:
        await self._client.close()

    async def ping(self) -> bool:
        try:
            await self._client.get_collections()
        except Exception:
            return False
        return True

    async def ensure_collections(
        self,
        *,
        visual_dim: int,
        text_dim: int,
        include_speech: bool = False,
    ) -> None:
        await self._ensure_segments(visual_dim, text_dim)
        await self._ensure_frames(visual_dim)
        if include_speech:
            await self._ensure_speech(text_dim)

    async def ensure_speech(self, *, text_dim: int) -> None:
        await self._ensure_speech(text_dim)

    async def _ensure_speech(self, text_dim: int) -> None:
        if not await self._client.collection_exists(self._speech):
            await self._client.create_collection(
                collection_name=self._speech,
                vectors_config={
                    "text": models.VectorParams(size=text_dim, distance=models.Distance.COSINE)
                },
            )
        await self._create_indexes(self._speech)

    async def _ensure_segments(self, visual_dim: int, text_dim: int) -> None:
        if not await self._client.collection_exists(self._segments):
            await self._client.create_collection(
                collection_name=self._segments,
                vectors_config={
                    "visual": models.VectorParams(size=visual_dim, distance=models.Distance.COSINE),
                    "caption": models.VectorParams(size=text_dim, distance=models.Distance.COSINE),
                },
            )
        await self._create_indexes(self._segments)

    async def _ensure_frames(self, visual_dim: int) -> None:
        if not await self._client.collection_exists(self._frames):
            await self._client.create_collection(
                collection_name=self._frames,
                vectors_config={
                    "visual": models.VectorParams(size=visual_dim, distance=models.Distance.COSINE)
                },
            )
        await self._create_indexes(self._frames)

    async def _create_indexes(self, collection: str) -> None:
        for field in ("video_id", "index_version"):
            await self._client.create_payload_index(
                collection_name=collection,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=False,
            )

    async def upsert_segments(self, points: Sequence[SegmentPoint], *, wait: bool = True) -> None:
        if not points:
            return
        structs = [
            models.PointStruct(
                id=segment_point_id(point.video_id, point.index, point.index_version),
                vector={
                    "visual": point.visual.astype(np.float32).tolist(),
                    "caption": point.caption_vector.astype(np.float32).tolist(),
                },
                payload={
                    "video_id": point.video_id,
                    "segment_id": point.segment_id,
                    "index": point.index,
                    "start_s": point.start_s,
                    "end_s": point.end_s,
                    "index_version": point.index_version,
                    "vector_mode": point.vector_mode,
                    "caption_json": (point.caption.model_dump_json() if point.caption else None),
                    "caption_text": point.caption_text,
                },
            )
            for point in points
        ]
        await self._client.upsert(collection_name=self._segments, points=structs, wait=wait)

    async def upsert_frames(self, points: Sequence[FramePoint], *, wait: bool = True) -> None:
        if not points:
            return
        structs = [
            models.PointStruct(
                id=frame_point_id(point.segment_id, point.frame_ts, point.index_version),
                vector={"visual": point.visual.astype(np.float32).tolist()},
                payload={
                    "video_id": point.video_id,
                    "segment_id": point.segment_id,
                    "index": point.index,
                    "frame_ts": point.frame_ts,
                    "index_version": point.index_version,
                },
            )
            for point in points
        ]
        await self._client.upsert(collection_name=self._frames, points=structs, wait=wait)

    async def upsert_speech(self, points: Sequence[SpeechPoint], *, wait: bool = True) -> None:
        if not points:
            return
        structs = [
            models.PointStruct(
                id=point.chunk_id,
                vector={"text": point.vector.astype(np.float32).tolist()},
                payload={
                    "video_id": point.video_id,
                    "chunk_id": point.chunk_id,
                    "index": point.index,
                    "start_s": point.start_s,
                    "end_s": point.end_s,
                    "index_version": point.index_version,
                    "text": point.text,
                    "lang": point.lang,
                },
            )
            for point in points
        ]
        await self._client.upsert(collection_name=self._speech, points=structs, wait=wait)

    async def search_speech(
        self,
        *,
        vector: NDArray[np.float32],
        limit: int,
        video_id: str | None = None,
        index_version: str | None = None,
    ) -> list[SpeechHit]:
        if not await self._client.collection_exists(self._speech):
            return []
        response = await self._client.query_points(
            collection_name=self._speech,
            query=vector.astype(np.float32).tolist(),
            using="text",
            limit=limit,
            query_filter=_filter(video_id, index_version),
            with_payload=True,
        )
        hits: list[SpeechHit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                SpeechHit(
                    chunk_id=str(payload.get("chunk_id", "")),
                    video_id=str(payload.get("video_id", "")),
                    index=int(payload.get("index", 0)),
                    start_s=float(payload.get("start_s", 0.0)),
                    end_s=float(payload.get("end_s", 0.0)),
                    text=str(payload.get("text", "")),
                    lang=str(payload.get("lang", "")),
                    score=float(point.score),
                )
            )
        return hits

    async def get_speech_vectors(
        self, chunk_ids: Sequence[str]
    ) -> dict[str, NDArray[np.float32]]:
        if not chunk_ids or not await self._client.collection_exists(self._speech):
            return {}
        points = await self._client.retrieve(
            collection_name=self._speech,
            ids=list(chunk_ids),
            with_vectors=True,
            with_payload=False,
        )
        vectors: dict[str, NDArray[np.float32]] = {}
        for point in points:
            raw_vector: Any = point.vector
            if isinstance(raw_vector, dict):
                raw_vector = raw_vector.get("text")
            if isinstance(raw_vector, list):
                vectors[str(point.id)] = np.asarray(raw_vector, dtype=np.float32)
        return vectors

    async def count_speech(
        self,
        *,
        video_id: str | None = None,
        index_version: str | None = None,
    ) -> int:
        if not await self._client.collection_exists(self._speech):
            return 0
        result = await self._client.count(
            collection_name=self._speech,
            count_filter=_filter(video_id, index_version),
            exact=True,
        )
        return int(result.count)

    async def search_segments(
        self,
        *,
        visual: NDArray[np.float32],
        caption: NDArray[np.float32],
        limit: int,
        video_id: str | None = None,
        index_version: str | None = None,
        exact: bool = False,
        visual_threshold: float | None = None,
        caption_threshold: float | None = None,
    ) -> list[SegmentHit]:
        query_filter = _filter(video_id, index_version)
        params = models.SearchParams(exact=True) if exact else None
        response = await self._client.query_points(
            collection_name=self._segments,
            prefetch=[
                models.Prefetch(
                    query=visual.astype(np.float32).tolist(),
                    using="visual",
                    limit=limit,
                    filter=query_filter,
                    params=params,
                    score_threshold=visual_threshold,
                ),
                models.Prefetch(
                    query=caption.astype(np.float32).tolist(),
                    using="caption",
                    limit=limit,
                    filter=query_filter,
                    params=params,
                    score_threshold=caption_threshold,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )
        return [self._to_segment_hit(point) for point in response.points]

    async def search_frames(
        self,
        *,
        visual: NDArray[np.float32],
        limit: int,
        video_id: str | None = None,
        index_version: str | None = None,
        exact: bool = False,
        score_threshold: float | None = None,
    ) -> list[FrameHit]:
        response = await self._client.query_points(
            collection_name=self._frames,
            query=visual.astype(np.float32).tolist(),
            using="visual",
            limit=limit,
            query_filter=_filter(video_id, index_version),
            search_params=models.SearchParams(exact=True) if exact else None,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return [self._to_frame_hit(point) for point in response.points]

    async def search_segments_by(
        self,
        *,
        using: Literal["visual", "caption"],
        vector: NDArray[np.float32],
        limit: int,
        video_id: str | None = None,
        index_version: str | None = None,
        exact: bool = False,
        score_threshold: float | None = None,
    ) -> list[SegmentHit]:
        """Single-modality search, used for per-modality explain/matched_by."""
        response = await self._client.query_points(
            collection_name=self._segments,
            query=vector.astype(np.float32).tolist(),
            using=using,
            limit=limit,
            query_filter=_filter(video_id, index_version),
            search_params=models.SearchParams(exact=True) if exact else None,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return [self._to_segment_hit(point) for point in response.points]

    @staticmethod
    def _to_segment_hit(point: models.ScoredPoint) -> SegmentHit:
        payload = point.payload or {}
        return SegmentHit(
            segment_id=str(payload.get("segment_id", "")),
            video_id=str(payload.get("video_id", "")),
            index=int(payload.get("index", 0)),
            start_s=float(payload.get("start_s", 0.0)),
            end_s=float(payload.get("end_s", 0.0)),
            score=float(point.score),
            caption=_caption_from_payload(payload),
        )

    @staticmethod
    def _to_frame_hit(point: models.ScoredPoint) -> FrameHit:
        payload = point.payload or {}
        return FrameHit(
            video_id=str(payload.get("video_id", "")),
            segment_id=str(payload.get("segment_id", "")),
            index=int(payload.get("index", 0)),
            frame_ts=float(payload.get("frame_ts", 0.0)),
            score=float(point.score),
        )

    async def delete_video(self, video_id: str, *, wait: bool = True) -> None:
        selector = models.FilterSelector(filter=_filter(video_id, None) or models.Filter())
        for collection in (self._segments, self._frames, self._speech):
            if await self._client.collection_exists(collection):
                await self._client.delete(
                    collection_name=collection,
                    points_selector=selector,
                    wait=wait,
                )

    async def count_segments(
        self,
        *,
        video_id: str | None = None,
        index_version: str | None = None,
    ) -> int:
        result = await self._client.count(
            collection_name=self._segments,
            count_filter=_filter(video_id, index_version),
            exact=True,
        )
        return int(result.count)

    async def count_frames(
        self,
        *,
        video_id: str | None = None,
        index_version: str | None = None,
    ) -> int:
        result = await self._client.count(
            collection_name=self._frames,
            count_filter=_filter(video_id, index_version),
            exact=True,
        )
        return int(result.count)

    async def delete_collections(self) -> None:
        for collection in (self._segments, self._frames, self._speech):
            if await self._client.collection_exists(collection):
                await self._client.delete_collection(collection)

    async def ensure_dims(self, *, visual_dim: int, text_dim: int) -> None:
        """Validate existing collection dimensions (raises StorageError on drift)."""
        info = await self._client.get_collection(self._segments)
        params = info.config.params.vectors
        if not isinstance(params, dict):
            raise StorageError("segments collection has unexpected vector config")
        for name, expected in (("visual", visual_dim), ("caption", text_dim)):
            vector_params = params.get(name)
            if vector_params is None or vector_params.size != expected:
                raise StorageError(f"collection {self._segments!r} vector {name!r} dim mismatch")
