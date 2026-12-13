"""Search pipeline: query -> dual embeddings -> RRF -> rerank -> merge -> hits."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import structlog
from numpy.typing import NDArray

from sceneseek.config import Settings
from sceneseek.domain.errors import InvalidInputError, NotFoundError
from sceneseek.domain.models import Caption, MatchedBy, SearchHit, SegmentFrames, Word
from sceneseek.ingest.frames import sample_segment_frames
from sceneseek.metrics import observe_search
from sceneseek.models.base import ImageEmbedder, Reranker, TextEmbedder
from sceneseek.pipeline.indexing import compute_speech_version
from sceneseek.pipeline.speech import refine_span, tokenize
from sceneseek.store.metadata import MetadataStore, SegmentRow
from sceneseek.store.vector import FrameHit, QdrantVectorStore, SegmentHit

SearchStrategy = Literal["fusion", "visual", "caption", "per_frame"]
Channel = Literal["visual", "speech"]

logger = structlog.get_logger(__name__)

_EPS = 1e-12
_RRF_K = 60
_SPEECH_HINTS = (
    "says",
    "said",
    "say",
    "mentions",
    "mention",
    "talks",
    "talk",
    "speaks",
    "speak",
    "tells",
    "tell",
    "quotes",
    "quote",
    "dialogue",
    "line",
    "बोल",
    "कह",
)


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


def looks_speech_query(query: str) -> bool:
    """True when a query clearly targets spoken content (quotes/verbs/Devanagari)."""
    if '"' in query or "\u201c" in query:
        return True
    lowered = query.lower()
    if any(hint in lowered for hint in _SPEECH_HINTS):
        return True
    return any("\u0900" <= char <= "\u097f" for char in query)


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], *, weights: Sequence[float], k: int = _RRF_K
) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    for ranks, weight in zip(rankings, weights, strict=True):
        for position, key in enumerate(ranks):
            scores[key] += weight / (k + position + 1)
    return dict(scores)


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
        path = Path(stored.replace("\\", "/"))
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
        channels: Sequence[Channel] | None = None,
    ) -> list[SearchHit]:
        normalized = normalize_query(query)
        started = time.perf_counter()
        use_rerank = self._settings.search.rerank if rerank is None else rerank
        limit = top_k if top_k is not None else self._settings.search.rerank_k
        if limit <= 0:
            raise InvalidInputError("top_k must be positive")

        version = self._index_version
        speech_version: str | None = None
        if video_id is not None:
            row = await self._metadata.get_video(video_id)
            if row is None:
                raise NotFoundError(f"video {video_id} not found")
            version = row.index_version or self._index_version
            speech_version = row.speech_version
        else:
            speech_version = (
                compute_speech_version(self._settings)
                if self._settings.search.speech_enabled
                else None
            )

        channels_used = self._resolve_channels(channels)
        use_visual = "visual" in channels_used
        use_speech = "speech" in channels_used and speech_version is not None
        phrase = '"' in query or "\u201c" in query
        intent = looks_speech_query(normalized)

        visual_matrix, caption_matrix = await asyncio.gather(
            self._image_embedder.embed_text([normalized]),
            self._text_embedder.embed([normalized]),
        )
        visual_query = visual_matrix[0]
        caption_query = caption_matrix[0]

        candidate_k = self._settings.search.candidate_k
        visual_results: list[SearchHit] = []
        speech_results: list[SearchHit] = []

        if use_speech:
            speech_results = await self._search_speech(
                normalized,
                caption_query,
                video_id=video_id,
                speech_version=str(speech_version),
                phrase=phrase,
                limit=candidate_k,
            )

        if use_visual:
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

            if base:
                visual_results = await self._build_visual_hits(
                    normalized,
                    base,
                    visual_hits,
                    caption_hits,
                    use_rerank=use_rerank,
                    strategy=strategy,
                )

        if not visual_results and not speech_results:
            logger.info(
                "search_completed",
                video_id=video_id,
                candidates=0,
                results=0,
                channels=list(channels_used),
                elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
            )
            observe_search(use_rerank, time.perf_counter() - started, 0)
            return []

        combined = self._fuse_channels(
            visual_results,
            speech_results,
            intent=intent,
        )
        merged = merge_hits(
            combined,
            merge_gap_s=self._settings.search.merge_gap_s,
            max_clip_s=self._settings.search.max_clip_s,
        )
        results = merged[:limit]
        logger.info(
            "search_completed",
            video_id=video_id,
            candidates=len(visual_results) + len(speech_results),
            results=len(results),
            channels=list(channels_used),
            reranked=use_rerank and bool(visual_results),
            strategy=strategy,
            elapsed_ms=round((time.perf_counter() - started) * 1000, 1),
        )
        observe_search(use_rerank, time.perf_counter() - started, len(results))
        return results

    def _resolve_channels(self, channels: Sequence[Channel] | None) -> set[Channel]:
        if channels:
            resolved = {channel for channel in channels if channel in ("visual", "speech")}
            return resolved or {"visual"}
        resolved = {"visual"}
        if self._settings.search.speech_enabled:
            resolved.add("speech")
        return resolved

    async def _build_visual_hits(
        self,
        normalized: str,
        base: Sequence[SegmentHit],
        visual_hits: Sequence[SegmentHit],
        caption_hits: Sequence[SegmentHit],
        *,
        use_rerank: bool,
        strategy: SearchStrategy,
    ) -> list[SearchHit]:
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
        return hits

    def _fuse_channels(
        self,
        visual: Sequence[SearchHit],
        speech: Sequence[SearchHit],
        *,
        intent: bool,
    ) -> list[SearchHit]:
        if not speech:
            return sorted(visual, key=lambda hit: (-hit.score, hit.start_s))
        if not visual:
            return sorted(speech, key=lambda hit: (-hit.score, hit.start_s))
        speech_weight = self._settings.search.speech_weight * (1.6 if intent else 1.0)
        visual_ordered = sorted(visual, key=lambda hit: (-hit.score, hit.start_s))
        speech_ordered = sorted(speech, key=lambda hit: (-hit.score, hit.start_s))
        visual_rank = [f"{hit.video_id}#{hit.segment_id}" for hit in visual_ordered]
        speech_rank = [f"{hit.video_id}#{hit.segment_id}" for hit in speech_ordered]
        rrf = reciprocal_rank_fusion(
            [visual_rank, speech_rank], weights=[1.0, speech_weight], k=_RRF_K
        )
        by_key = {
            f"{hit.video_id}#{hit.segment_id}": hit for hit in visual_ordered + speech_ordered
        }
        top = max(rrf.values()) or 1.0
        fused: list[SearchHit] = []
        for key, score in sorted(rrf.items(), key=lambda item: -item[1]):
            hit = by_key[key]
            explain = {**hit.explain, "channel_rrf": score / top}
            fused.append(hit.model_copy(update={"score": score / top, "explain": explain}))
        return fused

    async def _search_speech(
        self,
        query: str,
        caption_query: NDArray[np.float32],
        *,
        video_id: str | None,
        speech_version: str,
        phrase: bool,
        limit: int,
    ) -> list[SearchHit]:
        semantic, lexical = await asyncio.gather(
            self._vectors.search_speech(
                vector=caption_query, limit=limit, video_id=video_id, index_version=speech_version
            ),
            self._metadata.search_speech(
                query,
                video_id=video_id,
                index_version=speech_version,
                limit=self._settings.search.lexical_candidates,
                phrase=phrase,
            ),
        )

        floor = self._settings.search.speech_min_score
        semantic = [hit for hit in semantic if hit.score >= floor]
        if not semantic and not lexical:
            return []

        semantic_by_id = {hit.chunk_id: hit for hit in semantic}
        chunk_meta = {hit.chunk_id: hit for hit in lexical}

        if lexical:
            try:
                from rapidfuzz import fuzz

                tokens = " ".join(tokenize(query))
                lexical = sorted(
                    lexical,
                    key=lambda hit: -fuzz.token_set_ratio(tokens, hit.text),
                )
            except ImportError:  # pragma: no cover - optional dependency
                pass

        semantic_rank = [hit.chunk_id for hit in semantic]
        lexical_rank = [hit.chunk_id for hit in lexical]
        rrf = reciprocal_rank_fusion([semantic_rank, lexical_rank], weights=[1.0, 1.0], k=_RRF_K)
        if not rrf:
            return []
        top = max(rrf.values()) or 1.0

        pad = self._settings.asr.boundary_pad_s
        transliterate = self._settings.asr.transliterate
        results: list[SearchHit] = []
        for chunk_id, score in sorted(rrf.items(), key=lambda item: -item[1]):
            sem = semantic_by_id.get(chunk_id)
            lex = chunk_meta.get(chunk_id)
            start_s = sem.start_s if sem else (lex.start_s if lex else 0.0)
            end_s = sem.end_s if sem else (lex.end_s if lex else 0.0)
            hit_video = sem.video_id if sem else (lex.video_id if lex else "")
            idx = sem.index if sem else (lex.idx if lex else 0)
            text = sem.text if sem else (lex.text if lex else "")
            words = await self._metadata.list_words(
                hit_video,
                index_version=speech_version,
                start_s=start_s,
                end_s=end_s,
            )
            refined = refine_span(
                query,
                [
                    Word(
                        idx=row.idx,
                        text=row.text,
                        start_s=row.start_s,
                        end_s=row.end_s,
                        confidence=row.confidence,
                        lang=row.lang,
                    )
                    for row in words
                ],
                pad=pad,
                transliterate=transliterate,
            )
            matched_words: list[str] = []
            if refined is not None:
                start_s, end_s, matched_words = refined
            if end_s <= start_s:
                end_s = start_s + 0.5
            results.append(
                SearchHit(
                    video_id=hit_video,
                    segment_id=chunk_id,
                    index=idx,
                    start_s=max(0.0, start_s),
                    end_s=end_s,
                    score=score / top,
                    caption=None,
                    matched_by=["speech"],
                    explain={
                        "speech_semantic": 1.0 if sem else 0.0,
                        "speech_lexical": 1.0 if lex else 0.0,
                    },
                    transcript=text,
                    matched_words=matched_words,
                )
            )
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
