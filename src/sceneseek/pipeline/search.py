"""Search pipeline: query -> dual embeddings -> RRF -> rerank -> merge -> hits."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import structlog
from numpy.typing import NDArray

from sceneseek.config import Settings
from sceneseek.domain.errors import InvalidInputError, NotFoundError
from sceneseek.domain.models import (
    Caption,
    MatchedBy,
    RerankJudgment,
    ScoreStep,
    SearchHit,
    SegmentFrames,
    Word,
)
from sceneseek.ingest.frames import sample_rerank_segment_frames, sample_segment_frames
from sceneseek.metrics import observe_search
from sceneseek.models.base import (
    ImageEmbedder,
    Reranker,
    SpeechTranslator,
    StructuredReranker,
    TextEmbedder,
)
from sceneseek.pipeline.calibration import (
    CalibrationParams,
    ModalityScore,
    blend_final_scores,
    calibrate_modality,
    clamp01,
    fuse_modalities,
    temperature_scaled_probability,
)
from sceneseek.pipeline.indexing import compute_speech_version
from sceneseek.pipeline.query_intent import classify_query
from sceneseek.pipeline.speech import refine_span, tokenize
from sceneseek.pipeline.speech_aliases import speech_query_expansions
from sceneseek.store.metadata import MetadataStore, SegmentRow, SpeechSearchHit
from sceneseek.store.vector import FrameHit, QdrantVectorStore, SegmentHit, SpeechHit

SearchStrategy = Literal["fusion", "visual", "caption", "per_frame"]
Channel = Literal["visual", "speech"]


@dataclass(slots=True)
class _CalibratedCandidate:
    hit: SegmentHit
    visual_raw: float | None
    caption_raw: float | None
    visual_score: ModalityScore | None = None
    caption_score: ModalityScore | None = None
    retrieval_score: float = 0.0
    visual_rank: int | None = None
    caption_rank: int | None = None
    contributing_modalities: tuple[str, ...] = ()
    rerank_judgment: RerankJudgment | None = None
    final_score: float | None = None
    rejection_reason: str | None = None


logger = structlog.get_logger(__name__)

_EPS = 1e-12
_RRF_K = 60
_SPEECH_ALIAS_LEXICAL_BONUS = 0.05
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


def _step(
    step: str,
    formula: str,
    value: float,
    *,
    inputs: dict[str, float] | None = None,
    status: Literal["pass", "fail", "info"] = "info",
) -> ScoreStep:
    """Build one ordered scoring-log entry for a :class:`SearchHit`."""
    return ScoreStep(
        step=step,
        formula=formula,
        value=float(value),
        inputs={key: float(val) for key, val in (inputs or {}).items()},
        status=status,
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


def _channel_of(hit: SearchHit) -> str:
    return "speech" if "speech" in hit.matched_by else "visual"


def _has_devanagari(text: str) -> bool:
    return any("\u0900" <= char <= "\u097f" for char in text)


def _best_semantic_hits(lists: Sequence[Sequence[SpeechHit]]) -> list[SpeechHit]:
    best: dict[str, SpeechHit] = {}
    for hits in lists:
        for hit in hits:
            current = best.get(hit.chunk_id)
            if current is None or hit.score > current.score:
                best[hit.chunk_id] = hit
    return sorted(best.values(), key=lambda hit: -hit.score)


def _best_lexical_hits(lists: Sequence[Sequence[SpeechSearchHit]]) -> list[SpeechSearchHit]:
    best: dict[str, SpeechSearchHit] = {}
    for hits in lists:
        for hit in hits:
            current = best.get(hit.chunk_id)
            if current is None or hit.score > current.score:
                best[hit.chunk_id] = hit
    return list(best.values())


def _merge_pair(
    current: SearchHit, hit: SearchHit, *, merge_gap_s: float, max_clip_s: float
) -> SearchHit:
    best = current if current.score >= hit.score else hit
    explain = dict(best.explain)
    merged_segments = int(explain.get("merged_segments", 1)) + int(
        hit.explain.get("merged_segments", 1)
    )
    explain["merged_segments"] = float(merged_segments)
    explain["merged_source_max_score"] = max(current.score, hit.score)
    ranks = [
        value
        for value in (current.explain.get("fused_rank"), hit.explain.get("fused_rank"))
        if value is not None
    ]
    if ranks:
        explain["fused_rank"] = min(ranks)
    matched_by: list[MatchedBy] = list(current.matched_by)
    for mode in hit.matched_by:
        if mode not in matched_by:
            matched_by.append(mode)
    diagnostics = dict(best.diagnostics or {})
    if current.diagnostics is not None or hit.diagnostics is not None:
        def _source(hit_obj: SearchHit) -> dict[str, object]:
            source = dict(hit_obj.diagnostics or {})
            source["segment_id"] = hit_obj.segment_id
            source["start_s"] = hit_obj.start_s
            source["end_s"] = hit_obj.end_s
            source["score"] = hit_obj.score
            return source

        sources: list[dict[str, object]] = []
        seen_sources: set[str] = set()

        def _add_source(hit_obj: SearchHit) -> None:
            existing = (hit_obj.diagnostics or {}).get("merged_source_segments")
            if isinstance(existing, list):
                for item in existing:
                    if isinstance(item, dict) and isinstance(item.get("segment_id"), str):
                        key = str(item["segment_id"])
                        if key not in seen_sources:
                            seen_sources.add(key)
                            sources.append(item)
                return
            key = hit_obj.segment_id
            if key not in seen_sources:
                seen_sources.add(key)
                sources.append(_source(hit_obj))

        _add_source(current)
        _add_source(hit)
        diagnostics.update(
            {
                "merged_segments": float(merged_segments),
                "merged_source_segments": sources,
                "merged_source_max_score": max(current.score, hit.score),
            }
        )
    breakdown = [
        *best.breakdown,
        _step(
            "Adjacent-hit merge",
            (
                "adjacent hits merged when gap <= merge_gap_s and span <= max_clip_s; "
                "highest score retained (does not change score)"
            ),
            float(merged_segments),
            inputs={
                "merged_segments": float(merged_segments),
                "merge_gap_s": merge_gap_s,
                "max_clip_s": max_clip_s,
                "source_max_score": max(current.score, hit.score),
            },
        ),
    ]
    return best.model_copy(
        update={
            "start_s": min(current.start_s, hit.start_s),
            "end_s": max(current.end_s, hit.end_s),
            "matched_by": matched_by,
            "explain": explain,
            "breakdown": breakdown,
            "diagnostics": diagnostics if diagnostics else None,
        }
    )


def merge_hits(
    hits: Sequence[SearchHit], *, merge_gap_s: float, max_clip_s: float
) -> list[SearchHit]:
    """Merge adjacent hits per video and channel, respecting the gap and max clip length.

    Visual and speech hits are merged in separate streams so a weak speech chunk
    can never inherit a strong visual score (or vice versa).
    """
    by_stream: dict[tuple[str, str], list[SearchHit]] = {}
    for hit in hits:
        by_stream.setdefault((hit.video_id, _channel_of(hit)), []).append(hit)

    merged: list[SearchHit] = []
    for stream_hits in by_stream.values():
        stream_hits.sort(key=lambda item: (item.start_s, item.end_s))
        current: SearchHit | None = None
        for hit in stream_hits:
            if current is None:
                current = hit
                continue
            candidate_end = max(current.end_s, hit.end_s)
            if (
                hit.start_s - current.end_s <= merge_gap_s
                and candidate_end - min(current.start_s, hit.start_s) <= max_clip_s
            ):
                current = _merge_pair(current, hit, merge_gap_s=merge_gap_s, max_clip_s=max_clip_s)
            else:
                merged.append(current)
                current = hit
        if current is not None:
            merged.append(current)

    merged.sort(
        key=lambda item: (
            item.explain.get("fused_rank", float("inf")),
            -item.score,
            item.start_s,
        )
    )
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
        speech_translator: SpeechTranslator | None = None,
    ) -> None:
        self._settings = settings
        self._metadata = metadata
        self._vectors = vectors
        self._image_embedder = image_embedder
        self._text_embedder = text_embedder
        self._reranker = reranker
        self._index_version = index_version
        self._speech_translator = speech_translator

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
        debug: bool = False,
        pipeline: Literal["legacy", "calibrated"] | None = None,
    ) -> list[SearchHit]:
        selected = pipeline or self._settings.search.pipeline
        if selected == "calibrated":
            return await self._search_calibrated(
                query,
                video_id=video_id,
                top_k=top_k,
                rerank=rerank,
                strategy=strategy,
                channels=channels,
                debug=debug,
            )
        return await self._search_legacy(
            query,
            video_id=video_id,
            top_k=top_k,
            rerank=rerank,
            strategy=strategy,
            channels=channels,
        )

    async def _search_legacy(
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
        explicit_channels = bool(channels)
        use_visual = "visual" in channels_used
        phrase = '"' in query or "\u201c" in query
        intent = looks_speech_query(normalized)
        use_speech = "speech" in channels_used and speech_version is not None
        if (
            use_speech
            and not explicit_channels
            and self._settings.search.auto_speech_routing
            and not intent
        ):
            # Object/scene queries ("dog", "red car") must stay in the visual
            # channel; only quotes / speech verbs / explicit channels search ASR.
            use_speech = False
        active_channels = [
            name for name, on in (("visual", use_visual), ("speech", use_speech)) if on
        ]

        visual_matrix, caption_matrix = await asyncio.gather(
            self._image_embedder.embed_text([normalized]),
            self._text_embedder.embed([normalized]),
        )
        visual_query = visual_matrix[0]
        caption_query = caption_matrix[0]

        cfg_search = self._settings.search
        candidate_k = cfg_search.candidate_k
        candidate_count = 0
        candidate_limit = candidate_k
        use_exact = False
        if use_visual:
            candidate_count = await self._vectors.count_segments(
                video_id=video_id, index_version=version
            )
            use_exact = (
                cfg_search.candidate_exact
                and candidate_count <= cfg_search.candidate_exact_max_segments
            )
            candidate_limit = max(candidate_count, 1) if use_exact else cfg_search.candidate_deep_k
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
                    limit=candidate_limit,
                    video_id=video_id,
                    index_version=version,
                    exact=use_exact,
                    visual_threshold=cfg_search.visual_min_score,
                    caption_threshold=cfg_search.caption_min_score,
                ),
                self._vectors.search_segments_by(
                    using="visual",
                    vector=visual_query,
                    limit=candidate_limit,
                    video_id=video_id,
                    index_version=version,
                    exact=use_exact,
                    score_threshold=cfg_search.visual_min_score,
                ),
                self._vectors.search_segments_by(
                    using="caption",
                    vector=caption_query,
                    limit=candidate_limit,
                    video_id=video_id,
                    index_version=version,
                    exact=use_exact,
                    score_threshold=cfg_search.caption_min_score,
                ),
            )
            if strategy == "per_frame":
                base = await self._per_frame_candidates(
                    visual_query,
                    limit=candidate_limit,
                    video_id=video_id,
                    index_version=version,
                    exact=use_exact,
                    score_threshold=cfg_search.visual_min_score,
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
                    limit=limit,
                    candidate_count=candidate_count,
                    exact=use_exact,
                    search_limit=candidate_limit,
                )

        if not visual_results and not speech_results:
            logger.info(
                "search_completed",
                video_id=video_id,
                candidates=0,
                results=0,
                channels=active_channels,
                candidate_mode="exact" if use_exact else "ann",
                segments_scanned=candidate_count,
                candidate_limit=candidate_limit,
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
            channels=active_channels,
            candidate_mode="exact" if use_exact else "ann",
            segments_scanned=candidate_count,
            candidate_limit=candidate_limit,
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

    async def _search_calibrated(
        self,
        query: str,
        *,
        video_id: str | None = None,
        top_k: int | None = None,
        rerank: bool | None = None,
        strategy: SearchStrategy = "fusion",
        channels: Sequence[Channel] | None = None,
        debug: bool = False,
    ) -> list[SearchHit]:
        cfg = self._settings.search
        normalized = normalize_query(query)
        started = time.perf_counter()
        use_rerank = cfg.rerank if rerank is None else rerank
        limit = top_k if top_k is not None else cfg.rerank_k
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
                compute_speech_version(self._settings) if cfg.speech_enabled else None
            )

        channels_used = self._resolve_channels(channels)
        explicit_channels = bool(channels)
        use_visual = "visual" in channels_used
        phrase = '"' in query or "\u201c" in query
        intent = looks_speech_query(normalized)
        use_speech = "speech" in channels_used and speech_version is not None
        if use_speech and not explicit_channels and cfg.auto_speech_routing and not intent:
            use_speech = False

        visual_matrix, caption_matrix = await asyncio.gather(
            self._image_embedder.embed_text([normalized]),
            self._text_embedder.embed([normalized]),
        )
        visual_query = visual_matrix[0]
        caption_query = caption_matrix[0]

        candidate_count = 0
        search_limit = cfg.candidate_k
        use_exact = False
        if use_visual:
            candidate_count = await self._vectors.count_segments(
                video_id=video_id, index_version=version
            )
            use_exact = (
                cfg.candidate_exact and candidate_count <= cfg.candidate_exact_max_segments
            )
            search_limit = max(candidate_count, 1) if use_exact else cfg.candidate_deep_k

        speech_started = time.perf_counter()
        speech_results: list[SearchHit] = []
        if use_speech:
            speech_results = await self._search_speech(
                normalized,
                caption_query,
                video_id=video_id,
                speech_version=str(speech_version),
                phrase=phrase,
                limit=cfg.candidate_k,
            )
        speech_ms = (time.perf_counter() - speech_started) * 1000

        retrieval_started = time.perf_counter()
        candidates: list[_CalibratedCandidate] = []
        if use_visual:
            candidates = await self._collect_calibrated_candidates(
                visual_query,
                caption_query,
                strategy=strategy,
                video_id=video_id,
                index_version=version,
                search_limit=search_limit,
                exact=use_exact,
                candidate_count=candidate_count,
            )
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000

        calibration_started = time.perf_counter()
        candidates, pool_stats = self._calibrate_and_fuse_candidates(
            normalized,
            candidates,
        )
        calibration_ms = (time.perf_counter() - calibration_started) * 1000

        rerank_started = time.perf_counter()
        rerank_n = 0
        full_pool = list(candidates)
        if use_rerank and candidates:
            rerank_n = min(
                len(candidates),
                cfg.rerank_count if cfg.rerank_count > 0 else max(cfg.rerank_k, limit),
            )
            selected = candidates[:rerank_n]
            await self._rerank_candidates(normalized, selected)
            for candidate in candidates[rerank_n:]:
                candidate.rerank_judgment = RerankJudgment(status="not_reranked")
        rerank_ms = (time.perf_counter() - rerank_started) * 1000

        visual_results = self._finalize_calibrated_candidates(
            candidates,
            debug=debug,
            use_rerank=use_rerank,
        )
        total_candidates = len(full_pool) + len(speech_results)
        pool_stats["rerank_selected"] = float(rerank_n)
        pool_stats["pool_before_rerank_truncation"] = float(len(full_pool))

        if not visual_results and not speech_results:
            elapsed = time.perf_counter() - started
            logger.info(
                "search_completed",
                video_id=video_id,
                pipeline="calibrated",
                candidates=total_candidates,
                results=0,
                channels=[name for name, on in (("visual", use_visual), ("speech", use_speech)) if on],
                candidate_mode="exact" if use_exact else "ann",
                segments_scanned=candidate_count,
                candidate_limit=search_limit,
                **pool_stats,
                reranked=use_rerank and bool(visual_results),
                strategy=strategy,
                retrieval_ms=round(retrieval_ms, 1),
                calibration_ms=round(calibration_ms, 1),
                rerank_ms=round(rerank_ms, 1),
                speech_ms=round(speech_ms, 1),
                elapsed_ms=round(elapsed * 1000, 1),
            )
            observe_search(use_rerank, elapsed, 0)
            return []

        combined = self._fuse_channels(visual_results, speech_results, intent=intent)
        merged = merge_hits(
            combined,
            merge_gap_s=cfg.merge_gap_s,
            max_clip_s=cfg.max_clip_s,
        )
        results = merged[:limit]
        elapsed = time.perf_counter() - started
        logger.info(
            "search_completed",
            video_id=video_id,
            pipeline="calibrated",
            candidates=total_candidates,
            results=len(results),
            channels=[name for name, on in (("visual", use_visual), ("speech", use_speech)) if on],
            candidate_mode="exact" if use_exact else "ann",
            segments_scanned=candidate_count,
            candidate_limit=search_limit,
            **pool_stats,
            reranked=use_rerank,
            strategy=strategy,
            retrieval_ms=round(retrieval_ms, 1),
            calibration_ms=round(calibration_ms, 1),
            rerank_ms=round(rerank_ms, 1),
            speech_ms=round(speech_ms, 1),
            elapsed_ms=round(elapsed * 1000, 1),
        )
        observe_search(use_rerank, elapsed, len(results))
        return results

    async def _collect_calibrated_candidates(
        self,
        visual_query: NDArray[np.float32],
        caption_query: NDArray[np.float32],
        *,
        strategy: SearchStrategy,
        video_id: str | None,
        index_version: str,
        search_limit: int,
        exact: bool,
        candidate_count: int,
    ) -> list[_CalibratedCandidate]:
        visual_hits: list[SegmentHit] = []
        caption_hits: list[SegmentHit] = []
        if candidate_count == 0:
            return []
        if strategy == "per_frame":
            visual_hits = await self._per_frame_candidates(
                visual_query,
                limit=search_limit,
                video_id=video_id,
                index_version=index_version,
                exact=exact,
                score_threshold=None,
            )
        elif strategy == "visual":
            visual_hits = await self._vectors.search_segments_by(
                using="visual",
                vector=visual_query,
                limit=search_limit,
                video_id=video_id,
                index_version=index_version,
                exact=exact,
                score_threshold=None,
            )
        elif strategy == "caption":
            caption_hits = await self._vectors.search_segments_by(
                using="caption",
                vector=caption_query,
                limit=search_limit,
                video_id=video_id,
                index_version=index_version,
                exact=exact,
                score_threshold=None,
            )
        else:
            visual_hits, caption_hits = await asyncio.gather(
                self._vectors.search_segments_by(
                    using="visual",
                    vector=visual_query,
                    limit=search_limit,
                    video_id=video_id,
                    index_version=index_version,
                    exact=exact,
                    score_threshold=None,
                ),
                self._vectors.search_segments_by(
                    using="caption",
                    vector=caption_query,
                    limit=search_limit,
                    video_id=video_id,
                    index_version=index_version,
                    exact=exact,
                    score_threshold=None,
                ),
            )

        union: dict[str, _CalibratedCandidate] = {}
        for rank, hit in enumerate(visual_hits, start=1):
            candidate = union.get(hit.segment_id)
            if candidate is None:
                candidate = _CalibratedCandidate(hit=hit, visual_raw=None, caption_raw=None)
                union[hit.segment_id] = candidate
            candidate.hit = hit
            candidate.visual_raw = hit.score
            candidate.visual_rank = rank
        for rank, hit in enumerate(caption_hits, start=1):
            candidate = union.get(hit.segment_id)
            if candidate is None:
                candidate = _CalibratedCandidate(hit=hit, visual_raw=None, caption_raw=None)
                union[hit.segment_id] = candidate
            if candidate.hit.caption is None and hit.caption is not None:
                candidate.hit = hit
            candidate.caption_raw = hit.score
            candidate.caption_rank = rank
        return [candidate for candidate in union.values() if candidate.visual_raw is not None or candidate.caption_raw is not None]

    def _calibrate_and_fuse_candidates(
        self,
        query: str,
        candidates: list[_CalibratedCandidate],
    ) -> tuple[list[_CalibratedCandidate], dict[str, float]]:
        cfg = self._settings.search
        visual_params = CalibrationParams(
            baseline=cfg.visual_baseline,
            alpha=cfg.visual_alpha,
            relative_beta=cfg.relative_score_beta,
            epsilon=cfg.calibration_epsilon,
            z_min=cfg.calibration_z_min,
            z_max=cfg.calibration_z_max,
        )
        caption_params = CalibrationParams(
            baseline=cfg.caption_baseline,
            alpha=cfg.caption_alpha,
            relative_beta=cfg.relative_score_beta,
            epsilon=cfg.calibration_epsilon,
            z_min=cfg.calibration_z_min,
            z_max=cfg.calibration_z_max,
        )
        visual_scores, visual_stats = calibrate_modality(
            [candidate.visual_raw for candidate in candidates],
            visual_params,
        )
        caption_scores, caption_stats = calibrate_modality(
            [candidate.caption_raw for candidate in candidates],
            caption_params,
        )

        if cfg.query_type_weighting:
            query_type = classify_query(query)
            if query_type == "object_action":
                vw = cfg.object_action_visual_weight
                cw = cfg.object_action_caption_weight
            elif query_type == "emotion_event":
                vw = cfg.emotion_event_visual_weight
                cw = cfg.emotion_event_caption_weight
            else:
                vw = cfg.unknown_visual_weight
                cw = cfg.unknown_caption_weight
        else:
            query_type = "unknown"
            vw = cfg.visual_fusion_weight
            cw = cfg.caption_fusion_weight

        for candidate, visual, caption in zip(
            candidates, visual_scores, caption_scores, strict=True
        ):
            candidate.visual_score = visual
            candidate.caption_score = caption
            fused = fuse_modalities(
                visual,
                caption,
                visual_weight=vw,
                caption_weight=cw,
                agreement_weight=cfg.fusion_agreement_weight,
                score_cap=cfg.fusion_score_cap,
            )
            candidate.retrieval_score = fused.score
            candidate.contributing_modalities = fused.contributing_modalities
            candidate.visual_rank = candidate.visual_rank or 0
            candidate.caption_rank = candidate.caption_rank or 0

        candidates.sort(
            key=lambda candidate: (
                -candidate.retrieval_score,
                candidate.visual_rank or 9999,
                candidate.caption_rank or 9999,
                candidate.hit.start_s,
            )
        )
        if cfg.max_candidate_pool > 0 and len(candidates) > cfg.max_candidate_pool:
            candidates = candidates[: cfg.max_candidate_pool]

        return candidates, {
            "candidate_pool": float(len(candidates)),
            "visual_median": float(visual_stats.median or 0.0),
            "visual_mad": float(visual_stats.mad or 0.0),
            "caption_median": float(caption_stats.median or 0.0),
            "caption_mad": float(caption_stats.mad or 0.0),
            "query_type_weighting": 1.0 if cfg.query_type_weighting else 0.0,
        }

    async def _rerank_candidates(
        self,
        query: str,
        candidates: list[_CalibratedCandidate],
    ) -> list[_CalibratedCandidate]:
        cfg = self._settings.search
        judgments: dict[str, RerankJudgment] = {}
        try:
            frames = await self._load_rerank_frames([candidate.hit for candidate in candidates])
        except Exception as exc:
            logger.warning("rerank_frame_load_failed", error=str(exc))
            for candidate in candidates:
                candidate.rerank_judgment = RerankJudgment(status="error", error=str(exc))
            return candidates

        segment_frames = [
            (candidate, frame)
            for candidate, frame in zip(candidates, frames, strict=True)
            if frame is not None
        ]
        for candidate, frame in zip(candidates, frames, strict=True):
            if frame is None:
                candidate.rerank_judgment = RerankJudgment(
                    status="missing_frames", error="segment frames unavailable"
                )

        if not segment_frames:
            return candidates

        selected_candidates = [candidate for candidate, _ in segment_frames]
        selected_frames = [frame for _, frame in segment_frames]
        try:
            if cfg.rerank_structured and isinstance(self._reranker, StructuredReranker):
                structured = await self._reranker.score_evidence(
                    query,
                    selected_frames,
                    rewrites=(),
                )
                judgments = {
                    candidate.hit.segment_id: judgment
                    for candidate, judgment in zip(
                        selected_candidates, structured, strict=True
                    )
                }
            else:
                scores = await self._reranker.score(query, selected_frames)
                for candidate, score in zip(selected_candidates, scores, strict=True):
                    probability = clamp01(score)
                    judgments[candidate.hit.segment_id] = RerankJudgment(
                        status="ok" if probability >= cfg.rerank_min_prob else "rejected",
                        match=probability >= cfg.rerank_min_prob,
                        reported_confidence=probability,
                        probability=probability,
                        probability_source="logprob" if 0.0 < probability < 1.0 else "reported",
                        calibrated=False,
                        reason="legacy rerank fallback",
                    )
        except Exception as exc:
            logger.warning("structured_rerank_failed", error=str(exc))
            for candidate in selected_candidates:
                judgments[candidate.hit.segment_id] = RerankJudgment(status="error", error=str(exc))

        for candidate in candidates:
            candidate.rerank_judgment = judgments.get(candidate.hit.segment_id) or RerankJudgment(
                status="not_reranked"
            )
        return candidates

    def _finalize_calibrated_candidates(
        self,
        candidates: list[_CalibratedCandidate],
        *,
        debug: bool,
        use_rerank: bool,
    ) -> list[SearchHit]:
        cfg = self._settings.search
        results: list[SearchHit] = []
        for final_rank, candidate in enumerate(candidates, start=1):
            judgment = candidate.rerank_judgment
            final_score: float | None = candidate.retrieval_score
            rejection: str | None = None
            p_rerank: float | None = None

            if use_rerank:
                if judgment is None or judgment.status == "not_reranked":
                    if not cfg.include_unreranked_in_results:
                        rejection = "not_reranked"
                        continue
                    final_score = candidate.retrieval_score
                elif judgment.status == "rejected" or judgment.match is False:
                    rejection = "rerank_rejected"
                    final_score = None
                elif judgment.status in {"error", "timeout", "malformed", "missing_frames"}:
                    if cfg.rerank_error_policy == "drop":
                        rejection = f"rerank_{judgment.status}"
                        final_score = None
                    else:
                        p_rerank = judgment.probability
                        final_score = candidate.retrieval_score
                elif judgment.status == "ok":
                    p_rerank = judgment.probability
                    if cfg.rerank_confidence_mode == "logit":
                        p_rerank = temperature_scaled_probability(
                            p_rerank,
                            temperature=cfg.rerank_temperature,
                        )
                    final_score = blend_final_scores(
                        candidate.retrieval_score,
                        p_rerank,
                        retrieval_weight=cfg.retrieval_final_weight,
                        rerank_weight=cfg.rerank_final_weight,
                        use_logit=cfg.rerank_confidence_mode == "logit",
                    )
            else:
                final_score = candidate.retrieval_score

            if final_score is None:
                logger.debug(
                    "calibrated_candidate_rejected",
                    segment_id=candidate.hit.segment_id,
                    retrieval=candidate.retrieval_score,
                    rerank_status=judgment.status if judgment else "not_reranked",
                    reason=rejection,
                )
                continue
            if final_score < cfg.final_min_score:
                logger.debug(
                    "calibrated_candidate_rejected",
                    segment_id=candidate.hit.segment_id,
                    retrieval=candidate.retrieval_score,
                    rerank_status=judgment.status if judgment else "not_reranked",
                    reason="final_min_score",
                )
                continue

            hit = self._make_calibrated_hit(candidate, final_score, judgment, debug=debug)
            results.append(hit)
            if final_rank <= 30:
                logger.debug(
                    "calibrated_candidate",
                    segment_id=candidate.hit.segment_id,
                    visual_raw=candidate.visual_raw,
                    caption_raw=candidate.caption_raw,
                    retrieval=candidate.retrieval_score,
                    rerank_status=judgment.status if judgment else "not_reranked",
                    final=final_score,
                )
        results.sort(key=lambda hit: (-hit.score, hit.start_s))
        return results

    def _make_calibrated_hit(
        self,
        candidate: _CalibratedCandidate,
        final_score: float,
        judgment: RerankJudgment | None,
        *,
        debug: bool,
    ) -> SearchHit:
        cfg = self._settings.search
        visual = candidate.visual_score or ModalityScore()
        caption = candidate.caption_score or ModalityScore()
        hit = candidate.hit
        matched_by: list[MatchedBy] = []
        if candidate.contributing_modalities == ("visual", "caption"):
            matched_by.append("fusion")
            matched_by.extend(("visual", "caption"))
        elif "visual" in candidate.contributing_modalities:
            matched_by.append("visual")
        elif "caption" in candidate.contributing_modalities:
            matched_by.append("caption")
        if judgment and judgment.status == "ok":
            matched_by.append("rerank")
        if not matched_by:
            matched_by.append("visual" if candidate.visual_raw is not None else "caption")

        explain = {
            "fusion": hit.score,
            "retrieval_norm": candidate.retrieval_score,
            "visual": candidate.visual_raw or 0.0,
            "caption": candidate.caption_raw or 0.0,
            "visual_norm": visual.calibrated or 0.0,
            "caption_norm": caption.calibrated or 0.0,
        }
        if judgment and judgment.probability is not None:
            explain["rerank"] = judgment.probability

        diagnostics: dict[str, object] | None = None
        if debug:
            diagnostics = {
                "pipeline": "calibrated",
                "segment_id": hit.segment_id,
                "video_id": hit.video_id,
                "visual_cosine": candidate.visual_raw,
                "caption_cosine": candidate.caption_raw,
                "visual_available": candidate.visual_raw is not None,
                "caption_available": candidate.caption_raw is not None,
                "visual_median": visual.median,
                "visual_mad": visual.mad,
                "caption_median": caption.median,
                "caption_mad": caption.mad,
                "visual_z": visual.z,
                "caption_z": caption.z,
                "visual_calibrated_score": visual.calibrated,
                "caption_calibrated_score": caption.calibrated,
                "visual_rank": candidate.visual_rank,
                "caption_rank": candidate.caption_rank,
                "contributing_modalities": list(candidate.contributing_modalities),
                "retrieval_fusion_score": candidate.retrieval_score,
                "rerank_model": self._settings.vlm.model,
                "rerank_status": judgment.status if judgment else "not_reranked",
                "rerank_match": judgment.match if judgment else None,
                "rerank_confidence": judgment.reported_confidence if judgment else None,
                "rerank_reason": judgment.reason if judgment else None,
                "rerank_evidence": [item.model_dump() for item in judgment.evidence]
                if judgment
                else [],
                "rerank_calibrated": bool(judgment and judgment.calibrated),
                "rerank_probability_source": judgment.probability_source if judgment else "none",
                "final_score": final_score,
                "rejection_reason": None if final_score >= cfg.final_min_score else "final_min_score",
            }

        breakdown = [
            _step(
                "1. Candidate retrieval",
                "visual and caption raw score pools unioned without top-K truncation before calibration",
                candidate.retrieval_score,
                inputs={
                    "visual_score": candidate.visual_raw or 0.0,
                    "caption_score": candidate.caption_raw or 0.0,
                },
            ),
            _step(
                "2. Visual calibration",
                (
                    f"sigmoid({cfg.visual_alpha:.1f}*(raw-{cfg.visual_baseline:.3f}) + "
                    f"{cfg.relative_score_beta:.2f}*z)"
                ),
                visual.calibrated or 0.0,
                inputs={
                    "raw": candidate.visual_raw or 0.0,
                    "median": visual.median or 0.0,
                    "mad": visual.mad or 0.0,
                    "z": visual.z or 0.0,
                },
                status="pass" if visual.available else "fail",
            ),
            _step(
                "3. Caption calibration",
                (
                    f"sigmoid({cfg.caption_alpha:.1f}*(raw-{cfg.caption_baseline:.3f}) + "
                    f"{cfg.relative_score_beta:.2f}*z)"
                ),
                caption.calibrated or 0.0,
                inputs={
                    "raw": candidate.caption_raw or 0.0,
                    "median": caption.median or 0.0,
                    "mad": caption.mad or 0.0,
                    "z": caption.z or 0.0,
                },
                status="pass" if caption.available else "fail",
            ),
            _step(
                "4. Agreement fusion",
                (
                    f"min(max(a,b)+{cfg.fusion_agreement_weight:.2f}*min(a,b), "
                    f"{cfg.fusion_score_cap:.2f})"
                ),
                candidate.retrieval_score,
                inputs={
                    "visual_contribution": visual.calibrated or 0.0,
                    "caption_contribution": caption.calibrated or 0.0,
                },
            ),
            _step(
                "5. Rerank",
                "structured VLM judgment" if judgment else "not reranked",
                judgment.probability if judgment and judgment.probability is not None else 0.0,
                inputs={
                    "match": 1.0 if judgment and judgment.match else 0.0,
                    "reported_confidence": judgment.reported_confidence or 0.0
                    if judgment
                    else 0.0,
                },
                status="pass" if judgment and judgment.status == "ok" else "fail",
            ),
            _step(
                "6. Final score",
                (
                    f"blend(retrieval={cfg.retrieval_final_weight:.2f}, "
                    f"rerank={cfg.rerank_final_weight:.2f})"
                ),
                final_score,
                inputs={
                    "retrieval": candidate.retrieval_score,
                    "rerank": judgment.probability if judgment and judgment.probability else 0.0,
                },
            ),
            _step(
                "7. Final gate",
                f"final >= {cfg.final_min_score:.3f}",
                final_score,
                inputs={"final": final_score, "final_min_score": cfg.final_min_score},
                status="pass" if final_score >= cfg.final_min_score else "fail",
            ),
        ]
        return SearchHit(
            video_id=hit.video_id,
            segment_id=hit.segment_id,
            index=hit.index,
            start_s=hit.start_s,
            end_s=hit.end_s,
            score=final_score,
            caption=hit.caption,
            matched_by=matched_by,
            explain=explain,
            breakdown=breakdown,
            diagnostics=diagnostics,
        )

    async def _load_rerank_frames(self, hits: Sequence[SegmentHit]) -> list[SegmentFrames | None]:
        cfg = self._settings.search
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
                sample_rerank_segment_frames,
                path,
                specs,
                video_id=video_id,
                target_frames=cfg.rerank_frames,
                candidate_multiplier=cfg.rerank_frame_multiplier,
                max_image_side=self._settings.vlm.max_image_side,
                min_visual_diff=cfg.rerank_frame_min_diff,
            )
            return {segment.index: segment for segment in sampled}

        groups = await asyncio.gather(*(load(video_id, group) for video_id, group in by_video.items()))
        loaded: dict[tuple[str, int], SegmentFrames] = {}
        for (video_id, _), frames in zip(by_video.items(), groups, strict=True):
            for index, segment in frames.items():
                loaded[(video_id, index)] = segment
        return [loaded.get((hit.video_id, hit.index)) for hit in hits]

    async def _build_visual_hits(
        self,
        normalized: str,
        base: Sequence[SegmentHit],
        visual_hits: Sequence[SegmentHit],
        caption_hits: Sequence[SegmentHit],
        *,
        use_rerank: bool,
        strategy: SearchStrategy,
        limit: int,
        candidate_count: int,
        exact: bool,
        search_limit: int,
    ) -> list[SearchHit]:
        visual_scores = {hit.segment_id: hit.score for hit in visual_hits}
        caption_scores = {hit.segment_id: hit.score for hit in caption_hits}
        cfg = self._settings.search

        def _norm(value: float, full_score: float) -> float:
            if full_score <= _EPS:
                return 0.0
            return min(1.0, max(0.0, value / full_score))

        # Each modality is gated and rescaled with its own bounds: SigLIP and
        # BGE-M3 cosines live on different distributions, so they are never
        # compared or thresholded against a shared scale.
        eligible: list[tuple[SegmentHit, float, float, float, float, float, bool, bool]] = []
        for hit in base:
            visual_cos = visual_scores.get(hit.segment_id, 0.0)
            caption_cos = caption_scores.get(hit.segment_id, 0.0)
            visual_norm = _norm(visual_cos, cfg.visual_full_score)
            caption_norm = _norm(caption_cos, cfg.caption_full_score)
            visual_ok = visual_cos >= cfg.visual_min_score
            caption_ok = caption_cos >= cfg.caption_min_score
            if strategy in ("visual", "per_frame"):
                if not visual_ok:
                    continue
                retrieval = visual_norm
            elif strategy == "caption":
                if not caption_ok:
                    continue
                retrieval = caption_norm
            else:
                if not (visual_ok or caption_ok):
                    continue
                retrieval = max(visual_norm, caption_norm)
            eligible.append(
                (
                    hit,
                    visual_cos,
                    caption_cos,
                    visual_norm,
                    caption_norm,
                    retrieval,
                    visual_ok,
                    caption_ok,
                )
            )

        eligible.sort(key=lambda item: -item[5])

        # Pre-gate above, then rerank only eligible candidates. When reranking is
        # enabled, only candidates the reranker actually scored are returned:
        # unvalidated hits outside the budget are never surfaced. With
        # `rerank_count == 0` the budget is max(rerank_k, limit) so a top_k=10
        # request is not silently reduced to the legacy rerank_k=3.
        rerank_n = 0
        rerank_map: dict[str, float] = {}
        if use_rerank and eligible:
            rerank_n = min(
                len(eligible),
                cfg.rerank_count if cfg.rerank_count > 0 else max(cfg.rerank_k, limit),
            )
            candidates = [item[0] for item in eligible[:rerank_n]]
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

        weight = cfg.rerank_weight
        hits: list[SearchHit] = []
        for (
            hit,
            visual_cos,
            caption_cos,
            visual_norm,
            caption_norm,
            retrieval,
            visual_ok,
            caption_ok,
        ) in eligible:
            final = retrieval
            explain = {
                "fusion": hit.score,
                "retrieval_norm": retrieval,
                "visual": visual_cos,
                "caption": caption_cos,
                "visual_norm": visual_norm,
                "caption_norm": caption_norm,
            }
            matched_by: list[MatchedBy]
            if strategy == "fusion":
                matched_by = ["fusion"]
            elif strategy == "per_frame":
                matched_by = ["visual"]
            else:
                matched_by = [strategy]
            if strategy == "fusion" and visual_ok:
                matched_by.append("visual")
            if strategy == "fusion" and caption_ok:
                matched_by.append("caption")
            rerank_prob = rerank_map.get(hit.segment_id)
            if use_rerank and rerank_prob is None:
                continue
            if rerank_prob is not None:
                if rerank_prob < cfg.rerank_min_prob:
                    continue
                final = (1.0 - weight) * retrieval + weight * rerank_prob
                explain["rerank"] = rerank_prob
                matched_by.append("rerank")
            if final < cfg.min_score:
                continue
            if strategy == "fusion":
                retrieval_formula = "max(visual_norm, caption_norm)"
            elif strategy == "caption":
                retrieval_formula = "caption_norm"
            else:
                retrieval_formula = "visual_norm"
            breakdown: list[ScoreStep] = [
                _step(
                    "1. Candidate retrieval",
                    (
                        f"exact scan of {candidate_count} segments above per-modality gates "
                        "(no top-K cutoff); ordering only, not used in final"
                        if exact
                        else (
                            f"Qdrant ANN deep top {search_limit}; ordering only, not used in final"
                        )
                    ),
                    hit.score,
                    inputs={
                        "segments_scanned": float(candidate_count),
                        "exact": 1.0 if exact else 0.0,
                        "search_limit": float(search_limit),
                        "visual_min_score": cfg.visual_min_score,
                        "caption_min_score": cfg.caption_min_score,
                    },
                ),
                _step(
                    "2. Visual cosine (SigLIP)",
                    "raw cosine between query and segment visual vector",
                    visual_cos,
                    inputs={"visual_min_score": cfg.visual_min_score},
                    status="pass" if visual_ok else "fail",
                ),
                _step(
                    "3. Caption cosine (BGE-M3)",
                    "raw cosine between query and segment caption vector",
                    caption_cos,
                    inputs={"caption_min_score": cfg.caption_min_score},
                    status="pass" if caption_ok else "fail",
                ),
                _step(
                    "4. Visual normalized",
                    f"clamp(visual_cos / {cfg.visual_full_score:.3f}, 0, 1)",
                    visual_norm,
                    inputs={
                        "visual_cos": visual_cos,
                        "visual_full_score": cfg.visual_full_score,
                    },
                ),
                _step(
                    "5. Caption normalized",
                    f"clamp(caption_cos / {cfg.caption_full_score:.3f}, 0, 1)",
                    caption_norm,
                    inputs={
                        "caption_cos": caption_cos,
                        "caption_full_score": cfg.caption_full_score,
                    },
                ),
                _step(
                    "6. Retrieval score",
                    retrieval_formula,
                    retrieval,
                    inputs={"visual_norm": visual_norm, "caption_norm": caption_norm},
                ),
            ]
            if rerank_prob is not None:
                breakdown.append(
                    _step(
                        "7. Rerank probability",
                        "clamp(VLM P(yes), 0, 1)",
                        rerank_prob,
                        inputs={"rerank_min_prob": cfg.rerank_min_prob},
                        status="pass" if rerank_prob >= cfg.rerank_min_prob else "fail",
                    )
                )
                breakdown.append(
                    _step(
                        "8. Final blend",
                        f"(1 - {weight:.2f}) * retrieval + {weight:.2f} * rerank_prob",
                        final,
                        inputs={
                            "retrieval": retrieval,
                            "rerank_prob": rerank_prob,
                            "rerank_weight": weight,
                        },
                    )
                )
            else:
                breakdown.append(
                    _step(
                        "7. Rerank",
                        "skipped (rerank disabled); final = retrieval",
                        final,
                        inputs={"retrieval": retrieval, "rerank_weight": weight},
                    )
                )
            breakdown.append(
                _step(
                    "9. Minimum-score gate" if rerank_prob is not None else "8. Minimum-score gate",
                    f"final >= min_score ({cfg.min_score:.3f})",
                    final,
                    inputs={"final": final, "min_score": cfg.min_score},
                    status="pass" if final >= cfg.min_score else "fail",
                )
            )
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
                    breakdown=breakdown,
                )
            )
        logger.debug(
            "visual_candidates",
            strategy=strategy,
            eligible=len(eligible),
            reranked=rerank_n,
            returned=len(hits),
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
        # Channel-prefixed keys keep visual and speech hits in separate streams:
        # a speech chunk can never overwrite or inherit a visual score.
        visual_rank = [f"v:{hit.video_id}#{hit.segment_id}" for hit in visual_ordered]
        speech_rank = [f"s:{hit.video_id}#{hit.segment_id}" for hit in speech_ordered]
        rrf = reciprocal_rank_fusion(
            [visual_rank, speech_rank], weights=[1.0, speech_weight], k=_RRF_K
        )
        by_key: dict[str, SearchHit] = {}
        for prefix, hits in (("v", visual_ordered), ("s", speech_ordered)):
            for hit in hits:
                by_key[f"{prefix}:{hit.video_id}#{hit.segment_id}"] = hit
        top = max(rrf.values()) or 1.0
        fused: list[SearchHit] = []
        for rank, (key, score) in enumerate(
            sorted(rrf.items(), key=lambda item: (-item[1], item[0])), start=1
        ):
            hit = by_key[key]
            # RRF only orders the fused list; `score` stays the calibrated
            # per-channel confidence. `channel_rrf` is debug-only.
            explain = {
                **hit.explain,
                "channel_rrf": score / top,
                "fused_rank": float(rank),
            }
            breakdown = [
                *hit.breakdown,
                _step(
                    "Channel fusion (RRF)",
                    f"sum(weight_c / ({_RRF_K} + rank_c)); ordering only, not confidence",
                    score / top,
                    inputs={
                        "fused_rank": float(rank),
                        "rrf_raw": score,
                        "speech_weight": speech_weight,
                        "intent_multiplier": 1.6 if intent else 1.0,
                    },
                ),
            ]
            fused.append(hit.model_copy(update={"explain": explain, "breakdown": breakdown}))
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
        expansions = speech_query_expansions(
            query, enabled=self._settings.search.speech_query_aliases
        )
        if (
            self._settings.search.speech_translate
            and self._speech_translator is not None
            and not _has_devanagari(query)
        ):
            try:
                translated = await self._speech_translator.translate(query)
            except Exception as exc:
                logger.warning("speech_translate_failed", error=str(exc))
                translated = None
            if translated:
                expansions.append(translated)

        variants = [query]
        for expansion in expansions:
            if expansion and expansion != query and expansion not in variants:
                variants.append(expansion)

        extra_vectors: list[NDArray[np.float32]] = []
        if len(variants) > 1:
            matrix = await self._text_embedder.embed(variants[1:])
            extra_vectors = list(matrix)
        query_vectors = [(query, caption_query)] + [
            (variant, vector) for variant, vector in zip(variants[1:], extra_vectors, strict=True)
        ]

        semantic_lists, lexical_lists = await asyncio.gather(
            asyncio.gather(
                *(
                    self._vectors.search_speech(
                        vector=vector,
                        limit=limit,
                        video_id=video_id,
                        index_version=speech_version,
                    )
                    for _, vector in query_vectors
                )
            ),
            asyncio.gather(
                *(
                    self._metadata.search_speech(
                        variant,
                        video_id=video_id,
                        index_version=speech_version,
                        limit=self._settings.search.lexical_candidates,
                        phrase=phrase and variant == query,
                    )
                    for variant in variants
                )
            ),
        )

        floor = self._settings.search.speech_min_score
        semantic = [hit for hit in _best_semantic_hits(semantic_lists) if hit.score >= floor]
        lexical = _best_lexical_hits(lexical_lists)
        if not semantic and not lexical:
            return []

        semantic_by_id = {hit.chunk_id: hit for hit in semantic}
        chunk_meta = {hit.chunk_id: hit for hit in lexical}

        tokens_by_variant = {variant: " ".join(tokenize(variant)) for variant in variants}
        lexical_conf: dict[str, float] = {}
        if lexical:
            try:
                from rapidfuzz import fuzz
            except ImportError:  # pragma: no cover - optional dependency
                lexical_conf = {hit.chunk_id: 0.0 for hit in lexical}
            else:
                scored = [
                    (
                        max(
                            min(1.0, max(0.0, fuzz.token_sort_ratio(tokens, hit.text) / 100.0))
                            for tokens in tokens_by_variant.values()
                        ),
                        hit,
                    )
                    for hit in lexical
                ]
                scored.sort(key=lambda item: -item[0])
                lexical = [hit for _, hit in scored]
                lexical_conf = {hit.chunk_id: conf for conf, hit in scored}

        semantic_rank = [hit.chunk_id for hit in semantic]
        lexical_rank = [hit.chunk_id for hit in lexical]
        rrf = reciprocal_rank_fusion([semantic_rank, lexical_rank], weights=[1.0, 1.0], k=_RRF_K)
        if not rrf:
            return []

        pad = self._settings.asr.boundary_pad_s
        transliterate = self._settings.asr.transliterate
        refine_query = " ".join(variants)
        results: list[SearchHit] = []
        for chunk_id, _ in sorted(rrf.items(), key=lambda item: -item[1]):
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
                refine_query,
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
            # Expose a calibrated confidence instead of rescaling the best hit
            # to 1.0; a lone weak transcript match must not look perfect when it
            # is fused with the visual channel.
            semantic_conf = min(1.0, max(0.0, sem.score)) if sem is not None else 0.0
            lexical_conf_value = lexical_conf.get(chunk_id, 0.0)
            alias_bonus = (
                _SPEECH_ALIAS_LEXICAL_BONUS * lexical_conf_value if len(variants) > 1 else 0.0
            )
            final_score = min(1.0, max(semantic_conf, lexical_conf_value) + alias_bonus)
            if final_score < floor:
                continue
            expanded = float(len(variants) - 1)
            breakdown = [
                _step(
                    "1. Query variants",
                    "query + curated aliases + optional translation; searches run per variant",
                    float(len(variants)),
                    inputs={"expanded": expanded},
                ),
                _step(
                    "2. Speech semantic",
                    "clamp(BGE-M3 speech cosine, 0, 1)",
                    semantic_conf,
                    inputs={
                        "raw_cosine": float(sem.score) if sem is not None else 0.0,
                    },
                ),
                _step(
                    "3. Speech lexical",
                    "max_variant(rapidfuzz.token_sort_ratio(tokens, text) / 100)",
                    lexical_conf_value,
                    inputs={"bm25": float(lex.score) if lex is not None else 0.0},
                ),
                _step(
                    "4. Alias bonus",
                    (
                        f"{_SPEECH_ALIAS_LEXICAL_BONUS:.2f} * lexical "
                        "when query was expanded, else 0"
                    ),
                    alias_bonus,
                    inputs={
                        "lexical": lexical_conf_value,
                        "expanded": expanded,
                    },
                ),
                _step(
                    "5. Base confidence",
                    "max(semantic, lexical)",
                    max(semantic_conf, lexical_conf_value),
                    inputs={
                        "semantic": semantic_conf,
                        "lexical": lexical_conf_value,
                    },
                ),
                _step(
                    "6. Final score",
                    "clamp(max(semantic, lexical) + alias_bonus, 0, 1)",
                    final_score,
                    inputs={
                        "semantic": semantic_conf,
                        "lexical": lexical_conf_value,
                        "alias_bonus": alias_bonus,
                    },
                ),
                _step(
                    "7. Speech floor gate",
                    f"final >= speech_min_score ({floor:.3f})",
                    final_score,
                    inputs={"final": final_score, "speech_min_score": floor},
                    status="pass" if final_score >= floor else "fail",
                ),
                _step(
                    "8. Semantic/lexical RRF",
                    f"sum(1.0 / ({_RRF_K} + rank)); ordering only, not confidence",
                    rrf.get(chunk_id, 0.0),
                    inputs={"rrf_raw": rrf.get(chunk_id, 0.0)},
                ),
            ]
            results.append(
                SearchHit(
                    video_id=hit_video,
                    segment_id=chunk_id,
                    index=idx,
                    start_s=max(0.0, start_s),
                    end_s=end_s,
                    score=final_score,
                    caption=None,
                    matched_by=["speech"],
                    explain={
                        "speech_semantic": semantic_conf,
                        "speech_lexical": lexical_conf_value,
                        "speech_alias_bonus": alias_bonus,
                        "speech_bm25": float(lex.score) if lex is not None else 0.0,
                        "speech_expanded": float(len(variants) - 1),
                    },
                    breakdown=breakdown,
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
        exact: bool = False,
        score_threshold: float | None = None,
    ) -> list[SegmentHit]:
        if exact:
            frames_limit = max(
                await self._vectors.count_frames(video_id=video_id, index_version=index_version),
                1,
            )
        else:
            frames_limit = limit * max(1, self._settings.segmentation.frames_per_segment)
        frame_hits = await self._vectors.search_frames(
            visual=visual_query,
            limit=frames_limit,
            video_id=video_id,
            index_version=index_version,
            exact=exact,
            score_threshold=score_threshold,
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
