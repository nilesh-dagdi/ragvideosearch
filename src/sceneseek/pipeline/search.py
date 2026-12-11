"""Search pipeline: query -> dual embeddings -> RRF -> rerank -> merge -> hits."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import structlog
from numpy.typing import NDArray

from sceneseek.config import Settings
from sceneseek.domain.errors import InvalidInputError, NotFoundError
from sceneseek.domain.models import Caption, MatchedBy, SearchHit, SegmentFrames
from sceneseek.ingest.frames import sample_segment_frames
from sceneseek.metrics import observe_search
from sceneseek.models.base import ImageEmbedder, Reranker, TextEmbedder
from sceneseek.store.metadata import MetadataStore, SegmentRow
from sceneseek.store.vector import FrameHit, QdrantVectorStore, SegmentHit

SearchStrategy = Literal["fusion", "visual", "caption", "per_frame"]

logger = structlog.get_logger(__name__)

_EPS = 1e-12


def normalize_query(query: str) -> str:
    normalized = " ".join(query.split())
    if not normalized:
        raise InvalidInputError("query must not be empty")
    return normalized


def normalize_scores(scores: Sequence[float]) -> list[float]:
    """Min-max normalize to [0, 1]; constant scores map to 1.0."""
    if not scores:
        return []
    low = min(scores)
    high = max(scores)
    if high - low <= _EPS:
        return [1.0 for _ in scores]
    return [(score - low) / (high - low) for score in scores]


def blend_scores(retrieval: Sequence[float], rerank: Sequence[float], weight: float) -> list[float]:
    if len(retrieval) != len(rerank):
        raise ValueError("retrieval and rerank must have the same length")
    return [
        (1.0 - weight) * base + weight * extra
        for base, extra in zip(retrieval, rerank, strict=True)
    ]


def _merge_pair(current: SearchHit, hit: SearchHit) -> SearchHit:
    best = current if current.score >= hit.score else hit
    explain = dict(best.explain)
    explain["merged_segments"] = float(
        int(explain.get("merged_segments", 1)) + int(hit.explain.get("merged_segments", 1))
    )
    matched_by: list[MatchedBy] = list(current.matched_by)
    for mode in hit.matched_by:
        if mode not in matched_by:
            matched_by.append(mode)
    return best.model_copy(
        update={
            "start_s": min(current.start_s, hit.start_s),
            "end_s": max(current.end_s, hit.end_s),
            "matched_by": matched_by,
            "explain": explain,
        }
    )


def merge_hits(
    hits: Sequence[SearchHit], *, merge_gap_s: float, max_clip_s: float
) -> list[SearchHit]:
    """Merge adjacent hits per video, respecting the gap and max clip length."""
    by_video: dict[str, list[SearchHit]] = {}
    for hit in hits:
        by_video.setdefault(hit.video_id, []).append(hit)

    merged: list[SearchHit] = []
    for video_hits in by_video.values():
        video_hits.sort(key=lambda item: (item.start_s, item.end_s))
        current: SearchHit | None = None
        for hit in video_hits:
            if current is None:
                current = hit
                continue
            candidate_end = max(current.end_s, hit.end_s)
            if (
                hit.start_s - current.end_s <= merge_gap_s
                and candidate_end - min(current.start_s, hit.start_s) <= max_clip_s
            ):
                current = _merge_pair(current, hit)
            else:
                merged.append(current)
                current = hit
        if current is not None:
            merged.append(current)

    merged.sort(key=lambda item: (-item.score, item.start_s))
    return merged


def _caption_from_row(row: SegmentRow) -> Caption | None:
    if not row.caption_json:
        return None
    try:
        return Caption.model_validate_json(row.caption_json)
    except ValueError:
        return None


class SearchEngine:
    def __init__(
        self,
        settings: Settings,
        *,
        metadata: MetadataStore,
        vectors: QdrantVectorStore,
        image_embedder: ImageEmbedder,
        text_embedder: TextEmbedder,
        reranker: Reranker,
        index_version: str,
    ) -> None:
        self._settings = settings
        self._metadata = metadata
        self._vectors = vectors
        self._image_embedder = image_embedder
        self._text_embedder = text_embedder
        self._reranker = reranker
        self._index_version = index_version

    def _resolve_path(self, stored: str) -> Path:
        path = Path(stored)
        if not path.is_absolute():
            path = self._settings.data_dir / path
        return path

    async def search(
        self,
        query: str,
        *,
        video_id: str | None = None,
        top_k: int | None = None,
        rerank: bool | None = None,
        strategy: SearchStrategy = "fusion",
    ) -> list[SearchHit]:
        normalized = normalize_query(query)
        started = time.perf_counter()
        use_rerank = self._settings.search.rerank if rerank is None else rerank
        limit = top_k if top_k is not None else self._settings.search.rerank_k
        if limit <= 0:
            raise InvalidInputError("top_k must be positive")

        version = self._index_version
        if video_id is not None:
            row = await self._metadata.get_video(video_id)
            if row is None:
                raise NotFoundError(f"video {video_id} not found")
            version = row.index_version or self._index_version

        visual_matrix, caption_matrix = await asyncio.gather(
            self._image_embedder.embed_text([normalized]),
            self._text_embedder.embed([normalized]),
        )
        visual_query = visual_matrix[0]
        caption_query = caption_matrix[0]

        candidate_k = self._settings.search.candidate_k
        fused, visual_hits, caption_hits = await asyncio.gather(
            self._vectors.search_segments(
                visual=visual_query,
                caption=caption_query,
                limit=candidate_k,
                video_id=video_id,
                index_version=version,
            ),
            self._vectors.search_segments_by(
                using="visual",
                vector=visual_query,
                limit=candidate_k,
                video_id=video_id,
                index_version=version,
            ),
            self._vectors.search_segments_by(
                using="caption",
                vector=caption_query,
                limit=candidate_k,
                video_id=video_id,
                index_version=version,
            ),
        )
        if strategy == "per_frame":
            base = await self._per_frame_candidates(
                visual_query, limit=candidate_k, video_id=video_id, index_version=version
            )
            visual_hits = base
            caption_hits = []
        elif strategy == "visual":
            base = visual_hits
        elif strategy == "caption":
            base = caption_hits
        else:
            base = fused

        if not base:
            logger.info(
                "search_completed",
                video_id=video_id,
                candidates=0,
                results=0,
                reranked=False,
                strategy=strategy,
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
            )
            observe_search(use_rerank, time.perf_counter() - started, 0)
            return []

        retrieval_norm = normalize_scores([hit.score for hit in base])
        visual_scores = {hit.segment_id: hit.score for hit in visual_hits}
        caption_scores = {hit.segment_id: hit.score for hit in caption_hits}

        rerank_map: dict[str, float] = {}
        if use_rerank:
            candidates = base[: self._settings.search.rerank_k]
            frames = await self._load_frames(candidates)
            indexed_frames = [
                (position, frame) for position, frame in enumerate(frames) if frame is not None
            ]
            if indexed_frames:
                scores = await self._reranker.score(
                    normalized, [frame for _, frame in indexed_frames]
                )
                for (position, _), score in zip(indexed_frames, scores, strict=True):
                    rerank_map[candidates[position].segment_id] = min(1.0, max(0.0, score))

        weight = self._settings.search.rerank_weight
        hits: list[SearchHit] = []
        for position, hit in enumerate(base):
            final = retrieval_norm[position]
            explain = {
                "fusion": hit.score,
                "retrieval_norm": final,
                "visual": visual_scores.get(hit.segment_id, 0.0),
                "caption": caption_scores.get(hit.segment_id, 0.0),
            }
            matched_by: list[MatchedBy]
            if strategy == "fusion":
                matched_by = ["fusion"]
            elif strategy == "per_frame":
                matched_by = ["visual"]
            else:
                matched_by = [strategy]
            if strategy == "fusion" and hit.segment_id in visual_scores:
                matched_by.append("visual")
            if strategy == "fusion" and hit.segment_id in caption_scores:
                matched_by.append("caption")
            if hit.segment_id in rerank_map:
                final = (1.0 - weight) * final + weight * rerank_map[hit.segment_id]
                explain["rerank"] = rerank_map[hit.segment_id]
                matched_by.append("rerank")
            if final < self._settings.search.min_score:
                continue
            hits.append(
                SearchHit(
                    video_id=hit.video_id,
                    segment_id=hit.segment_id,
                    index=hit.index,
                    start_s=hit.start_s,
                    end_s=hit.end_s,
                    score=final,
                    caption=hit.caption,
                    matched_by=matched_by,
                    explain=explain,
                )
            )

        hits.sort(key=lambda item: (-item.score, item.start_s))
        merged = merge_hits(
            hits,
            merge_gap_s=self._settings.search.merge_gap_s,
            max_clip_s=self._settings.search.max_clip_s,
        )
        results = merged[:limit]
        logger.info(
            "search_completed",
            video_id=video_id,
            candidates=len(base),
            results=len(results),
            reranked=bool(rerank_map),
            strategy=strategy,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        observe_search(use_rerank, time.perf_counter() - started, len(results))
        return results

    async def _per_frame_candidates(
        self,
        visual_query: NDArray[np.float32],
        *,
        limit: int,
        video_id: str | None,
        index_version: str,
    ) -> list[SegmentHit]:
        frames_limit = limit * max(1, self._settings.segmentation.frames_per_segment)
        frame_hits = await self._vectors.search_frames(
            visual=visual_query,
            limit=frames_limit,
            video_id=video_id,
            index_version=index_version,
        )
        if not frame_hits:
            return []

        best: dict[tuple[str, str], FrameHit] = {}
        for frame_hit in frame_hits:
            key = (frame_hit.video_id, frame_hit.segment_id)
            current = best.get(key)
            if current is None or frame_hit.score > current.score:
                best[key] = frame_hit

        video_ids = sorted({hit.video_id for hit in frame_hits})
        rows_by_video = await asyncio.gather(
            *(self._metadata.list_segments(video_id) for video_id in video_ids)
        )
        lookup: dict[tuple[str, int], SegmentRow] = {}
        for vid, rows in zip(video_ids, rows_by_video, strict=True):
            for row in rows:
                lookup[(vid, row.idx)] = row

        hits: list[SegmentHit] = []
        for (vid, segment_id), frame_hit in best.items():
            segment_row = lookup.get((vid, frame_hit.index))
            if segment_row is None:
                continue
            hits.append(
                SegmentHit(
                    segment_id=segment_id,
                    video_id=vid,
                    index=segment_row.idx,
                    start_s=segment_row.start_s,
                    end_s=segment_row.end_s,
                    score=frame_hit.score,
                    caption=_caption_from_row(segment_row),
                )
            )
        hits.sort(key=lambda item: -item.score)
        return hits[:limit]

    async def _load_frames(self, hits: Sequence[SegmentHit]) -> list[SegmentFrames | None]:
        by_video: dict[str, list[SegmentHit]] = {}
        for hit in hits:
            by_video.setdefault(hit.video_id, []).append(hit)

        async def load(video_id: str, group: Sequence[SegmentHit]) -> dict[int, SegmentFrames]:
            row = await self._metadata.get_video(video_id)
            if row is None:
                return {}
            path = self._resolve_path(row.path)
            specs = [(hit.index, hit.start_s, hit.end_s) for hit in group]
            sampled = await asyncio.to_thread(
                sample_segment_frames,
                path,
                specs,
                video_id=video_id,
                frames_per_segment=self._settings.segmentation.frames_per_segment,
                max_image_side=self._settings.vlm.max_image_side,
            )
            return {segment.index: segment for segment in sampled}

        groups = await asyncio.gather(
            *(load(video_id, group) for video_id, group in by_video.items())
        )
        loaded: dict[tuple[str, int], SegmentFrames] = {}
        for (video_id, _), frames in zip(by_video.items(), groups, strict=True):
            for index, segment in frames.items():
                loaded[(video_id, index)] = segment

        return [loaded.get((hit.video_id, hit.index)) for hit in hits]
