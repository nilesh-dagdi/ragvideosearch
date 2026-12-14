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
from sceneseek.models.base import ImageEmbedder, Reranker, SpeechTranslator, TextEmbedder
from sceneseek.pipeline.indexing import compute_speech_version
from sceneseek.pipeline.speech import refine_span, tokenize
from sceneseek.pipeline.speech_aliases import speech_query_expansions
from sceneseek.store.metadata import MetadataStore, SegmentRow, SpeechSearchHit
from sceneseek.store.vector import FrameHit, QdrantVectorStore, SegmentHit, SpeechHit

SearchStrategy = Literal["fusion", "visual", "caption", "per_frame"]
Channel = Literal["visual", "speech"]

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


def _merge_pair(current: SearchHit, hit: SearchHit) -> SearchHit:
    best = current if current.score >= hit.score else hit
    explain = dict(best.explain)
    explain["merged_segments"] = float(
        int(explain.get("merged_segments", 1)) + int(hit.explain.get("merged_segments", 1))
    )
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
                current = _merge_pair(current, hit)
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
                    limit=limit,
                )

        if not visual_results and not speech_results:
            logger.info(
                "search_completed",
                video_id=video_id,
                candidates=0,
                results=0,
                channels=active_channels,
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
        limit: int,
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
            fused.append(hit.model_copy(update={"explain": explain}))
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
