"""Retrieval evaluation for SceneSeek.

Downloads the CC-licensed manifest clips (if missing), indexes them into
dedicated Qdrant collections (``eval_segments`` / ``eval_frames``) and SQLite
under ``eval/media/data``, then compares retrieval variants:

- visual-only, caption-only, legacy fusion, legacy fusion + rerank
- calibrated retrieval, agreement fusion, calibrated fusion + one structured VLM
- mean segment vectors vs per-frame visual vectors

Metrics: Recall@30/150, Precision@10, nDCG@10, MRR, no-match accuracy,
temporal IoU (hit if IoU >= 0.3), latency p50/p95.
Reports are written to ``eval/results/{timestamp}.md`` plus JSON.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
import urllib.request
import zipfile
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import structlog

from sceneseek.config import Settings, get_settings
from sceneseek.deps import AppContext, build_context, build_indexer, build_search_engine
from sceneseek.domain.models import SearchHit
from sceneseek.ingest.probe import probe_video
from sceneseek.pipeline.search import SearchStrategy
from sceneseek.store.metadata import VideoRow

logger = structlog.get_logger("sceneseek.eval")

ROOT = Path(__file__).resolve().parent
MEDIA_DIR = ROOT / "media"
DATA_DIR = MEDIA_DIR / "data"
RESULTS_DIR = ROOT / "results"
STATE_FILE = MEDIA_DIR / "index_state.json"
IOU_THRESHOLD = 0.3

Mode = Literal["mean", "per_frame"]


@dataclass(frozen=True, slots=True)
class EvalVideo:
    name: str
    filename: str
    url: str
    license: str
    credit: str
    duration_s: float


@dataclass(frozen=True, slots=True)
class EvalQuery:
    id: str
    video: str | None
    query: str
    relevant: tuple[tuple[float, float], ...]
    graded: tuple[tuple[float, float, int], ...]
    categories: tuple[str, ...] = ()

    @property
    def expected_no_match(self) -> bool:
        return not self.relevant or "no_match" in self.categories


@dataclass(frozen=True, slots=True)
class Variant:
    key: str
    label: str
    strategy: SearchStrategy
    rerank: bool
    final_min_score: float | None = None
    include_unreranked: bool | None = None


@dataclass(slots=True)
class QueryOutcome:
    query_id: str
    video: str | None
    query: str
    best_iou: float
    first_relevant_rank: int | None
    top_intervals: list[tuple[float, float]]
    latency_ms: float
    categories: tuple[str, ...] = ()
    expected_no_match: bool = False
    best_grade: int = 0
    precision_at_k: float = 0.0
    ndcg_at_k: float = 0.0
    returned_count: int = 0
    result_count: int = 0
    top_scores: list[float] = field(default_factory=list)
    top_segment_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class VariantResult:
    variant: Variant
    mode: Mode
    outcomes: list[QueryOutcome]
    top_k: int = 10
    recall_k: int = 150

    @property
    def recall_at_1(self) -> float:
        return self._recall(1)

    @property
    def recall_at_5(self) -> float:
        return self._recall(5)

    @property
    def recall_at_10(self) -> float:
        return self._recall(10)

    @property
    def recall_at_30(self) -> float:
        return self._recall(30)

    @property
    def recall_at_150(self) -> float:
        return self._recall(self.recall_k)

    @property
    def precision_at_10(self) -> float:
        return statistics.fmean(o.precision_at_k for o in self.outcomes) if self.outcomes else 0.0

    @property
    def ndcg_at_10(self) -> float:
        return statistics.fmean(o.ndcg_at_k for o in self.outcomes) if self.outcomes else 0.0

    @property
    def no_match_accuracy(self) -> float:
        subset = [outcome for outcome in self.outcomes if outcome.expected_no_match]
        if not subset:
            return 1.0
        correct = sum(1 for outcome in subset if outcome.result_count == 0)
        return correct / len(subset)

    @property
    def mrr(self) -> float:
        subset = self._evaluable
        if not subset:
            return 0.0
        return statistics.fmean(
            1.0 / outcome.first_relevant_rank if outcome.first_relevant_rank is not None else 0.0
            for outcome in subset
        )

    @property
    def mean_iou(self) -> float:
        return statistics.fmean(o.best_iou for o in self._evaluable) if self._evaluable else 0.0

    @property
    def p50_ms(self) -> float:
        return _percentile([o.latency_ms for o in self.outcomes], 50)

    @property
    def p95_ms(self) -> float:
        return _percentile([o.latency_ms for o in self.outcomes], 95)

    @property
    def _evaluable(self) -> list[QueryOutcome]:
        return [outcome for outcome in self.outcomes if not outcome.expected_no_match]

    def _recall(self, k: int) -> float:
        subset = self._evaluable
        if not subset:
            return 1.0
        hits = sum(
            1
            for outcome in subset
            if outcome.first_relevant_rank is not None and outcome.first_relevant_rank <= k
        )
        return hits / len(subset)


def _percentile(values: Sequence[float], percent: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * (percent / 100.0)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    overlap = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    if union <= 0:
        return 0.0
    return overlap / union


def _variants_for(
    pipeline: Literal["legacy", "calibrated"], mode: Mode, *, no_rerank: bool = False
) -> list[Variant]:
    variants: list[Variant]
    if mode == "per_frame":
        if pipeline == "legacy":
            variants = [
                Variant("per_frame", "per-frame visual", "per_frame", False),
                Variant("per_frame+rerank", "per-frame+rerank", "per_frame", True),
            ]
        else:
            variants = [
                Variant("per_frame", "per-frame visual", "per_frame", False),
                Variant("per_frame+rerank", "per-frame+rerank", "per_frame", True),
            ]
    elif pipeline == "legacy":
        variants = [
            Variant("visual", "visual-only", "visual", False),
            Variant("caption", "caption-only", "caption", False),
            Variant("fusion", "legacy fusion", "fusion", False),
            Variant("fusion+rerank", "legacy fusion+rerank", "fusion", True),
        ]
    else:
        variants = [
            Variant(
                "calibrated-retrieval",
                "calibrated retrieval (no gate)",
                "fusion",
                False,
                final_min_score=0.0,
                include_unreranked=True,
            ),
            Variant(
                "calibrated-fusion",
                "calibrated agreement fusion (no rerank)",
                "fusion",
                False,
                include_unreranked=True,
            ),
            Variant(
                "calibrated-full",
                "calibrated fusion + one VLM + no-match gate",
                "fusion",
                True,
                include_unreranked=False,
            ),
        ]
    if no_rerank:
        variants = [
            variant
            for variant in variants
            if not variant.rerank
        ]
    return variants


def load_manifest(path: Path) -> list[EvalVideo]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalVideo(
            name=item["name"],
            filename=item["filename"],
            url=item["url"],
            license=item["license"],
            credit=item["credit"],
            duration_s=float(item["duration_s"]),
        )
        for item in raw
    ]


def load_dataset(path: Path) -> list[EvalQuery]:
    queries: list[EvalQuery] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            item = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"invalid JSON at {path}:{line_number}: {exc}") from exc
        relevant_raw = item.get("relevant", [])
        relevant = tuple(
            (float(interval[0]), float(interval[1])) for interval in relevant_raw
        )
        graded_raw = item.get("graded")
        if graded_raw is not None:
            graded = tuple(
                (float(entry[0]), float(entry[1]), int(entry[2])) for entry in graded_raw
            )
        else:
            graded = tuple((start, end, 2) for start, end in relevant)
        categories_raw = item.get("categories", [])
        video = item.get("video")
        queries.append(
            EvalQuery(
                id=item["id"],
                video=str(video) if video is not None else None,
                query=item["query"],
                relevant=relevant,
                graded=graded,
                categories=tuple(str(category) for category in categories_raw),
            )
        )
    return queries


def ensure_media(video: EvalVideo, media_dir: Path) -> Path:
    target = media_dir / video.filename
    if target.is_file():
        return target
    media_dir.mkdir(parents=True, exist_ok=True)
    logger.info("eval_download", name=video.name, url=video.url)
    with urllib.request.urlopen(video.url, timeout=300) as response:
        if video.url.endswith(".zip"):
            archive = media_dir / f"{video.name}.zip"
            archive.write_bytes(response.read())
            with zipfile.ZipFile(archive) as bundle:
                bundle.extract(video.filename, media_dir)
            archive.unlink(missing_ok=True)
        else:
            target.write_bytes(response.read())
    if not target.is_file():
        raise SystemExit(f"download did not produce {target}")
    return target


def eval_settings(
    mode: Mode,
    *,
    rerank_weight: float | None = None,
    rerank_k: int | None = None,
    pipeline: Literal["legacy", "calibrated"] = "legacy",
    query_type_weighting: bool = False,
    rerank_count: int | None = None,
) -> Settings:
    base = get_settings()
    update: dict[str, float | int | bool | str] = {
        "merge_gap_s": 0.0,
        "max_clip_s": 2.0,
        "pipeline": pipeline,
        "query_type_weighting": query_type_weighting,
    }
    if rerank_weight is not None:
        update["rerank_weight"] = rerank_weight
    if rerank_k is not None:
        update["rerank_k"] = rerank_k
    if rerank_count is not None:
        update["rerank_count"] = rerank_count
    return base.model_copy(
        deep=True,
        update={
            "paths": base.paths.model_copy(update={"data_dir": DATA_DIR}),
            "qdrant": base.qdrant.model_copy(
                update={
                    "collection": "eval_segments",
                    "frames_collection": "eval_frames",
                }
            ),
            "segmentation": base.segmentation.model_copy(update={"vector_mode": mode}),
            "search": base.search.model_copy(update=update),
        },
    )


def _load_state() -> dict[str, str]:
    if STATE_FILE.is_file():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {}


def _save_state(state: dict[str, str]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


async def _file_chunks(path: Path) -> AsyncIterator[bytes]:
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            yield chunk


async def register_videos(
    context: AppContext,
    videos: Sequence[EvalVideo],
    state: dict[str, str],
) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for video in videos:
        existing = state.get(video.name)
        if existing is not None:
            row = await context.metadata.get_video(existing)
            if row is not None:
                resolved[video.name] = existing
                continue
        source = ensure_media(video, MEDIA_DIR)
        stored = await context.files.save_video(_file_chunks(source), video.filename)
        meta = await asyncio.to_thread(probe_video, stored.path, context.settings.clips.ffmpeg_dir)
        row = VideoRow(
            id=stored.id,
            filename=video.filename,
            path=context.files.relative(stored.path),
            duration_s=meta.duration_s,
            fps=meta.fps,
            width=meta.width,
            height=meta.height,
            status="queued",
        )
        await context.metadata.add_video(row)
        state[video.name] = stored.id
        _save_state(state)
        resolved[video.name] = stored.id
        logger.info("eval_registered", name=video.name, video_id=stored.id)
    return resolved


async def index_videos(
    context: AppContext,
    videos: Sequence[EvalVideo],
    ids: dict[str, str],
    mode: Mode,
) -> str:
    indexer = build_indexer(context)
    version = indexer.index_version
    for video in videos:
        video_id = ids[video.name]
        row = await context.metadata.get_video(video_id)
        if row is not None and row.status == "ready" and row.index_version == version:
            logger.info("eval_index_cached", name=video.name, index_version=version)
            continue
        logger.info("eval_index_start", name=video.name, mode=mode, index_version=version)
        started = time.perf_counter()
        result = await indexer.index(video_id)
        logger.info(
            "eval_index_done",
            name=video.name,
            mode=mode,
            status=result.status,
            segments=result.segments_done,
            failed=result.segments_failed,
            elapsed_s=round(time.perf_counter() - started, 1),
        )
        if result.status != "ready":
            raise SystemExit(f"indexing {video.name} failed: {result.status}")
    return version


def _hit_grade(hit: SearchHit, graded: Sequence[tuple[float, float, int]]) -> int:
    grade = 0
    for start, end, level in graded:
        if temporal_iou((hit.start_s, hit.end_s), (start, end)) >= IOU_THRESHOLD:
            grade = max(grade, level)
    return grade


def _dcg(grades: Sequence[int], k: int) -> float:
    total = 0.0
    for rank, grade in enumerate(grades[:k], start=1):
        if grade <= 0:
            continue
        total += (math.pow(2.0, grade) - 1.0) / math.log2(rank + 1.0)
    return total


def score_query(
    hits: Sequence[SearchHit], entry: EvalQuery, *, top_k: int = 10, recall_k: int = 150
) -> tuple[float, int | None, int, float, float]:
    best_iou = 0.0
    first_rank: int | None = None
    best_grade = 0
    actual_top = hits[: max(top_k, recall_k)]
    grades = [0 for _ in actual_top]
    for rank, hit in enumerate(actual_top, start=1):
        hit_iou = max(
            (temporal_iou((hit.start_s, hit.end_s), interval) for interval in entry.relevant),
            default=0.0,
        )
        best_iou = max(best_iou, hit_iou)
        grade = _hit_grade(hit, entry.graded)
        best_grade = max(best_grade, grade)
        if rank <= len(grades):
            grades[rank - 1] = grade
        if grade > 0 and first_rank is None:
            first_rank = rank
    ideal = sorted((level for _, _, level in entry.graded), reverse=True)
    idcg = _dcg(ideal, top_k)
    dcg = _dcg(grades, top_k)
    ndcg = min(1.0, dcg / idcg) if idcg > 0 else 1.0
    returned = hits[:top_k]
    if entry.expected_no_match:
        precision = 1.0 if not returned else 0.0
    else:
        relevant_count = sum(1 for hit in returned if _hit_grade(hit, entry.graded) > 0)
        precision = relevant_count / top_k if returned else 0.0
    return best_iou, first_rank, best_grade, precision, ndcg


async def evaluate_variant(
    context: AppContext,
    dataset: Sequence[EvalQuery],
    ids: dict[str, str],
    version: str,
    mode: Mode,
    variant: Variant,
    *,
    top_k: int = 10,
    recall_k: int = 150,
) -> VariantResult:
    search_update: dict[str, float | bool] = {}
    if variant.final_min_score is not None:
        search_update["final_min_score"] = variant.final_min_score
    if variant.include_unreranked is not None:
        search_update["include_unreranked_in_results"] = variant.include_unreranked
    if search_update:
        settings = context.settings.model_copy(
            deep=True,
            update={"search": context.settings.search.model_copy(update=search_update)},
        )
        context = AppContext(
            settings=settings,
            files=context.files,
            metadata=context.metadata,
            vectors=context.vectors,
            models=context.models,
        )
    engine = build_search_engine(context, version)
    outcomes: list[QueryOutcome] = []
    for entry in dataset:
        video_id = ids.get(entry.video) if entry.video is not None else None
        started = time.perf_counter()
        hits = await engine.search(
            entry.query,
            video_id=video_id,
            top_k=max(top_k, recall_k),
            rerank=variant.rerank,
            strategy=variant.strategy,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        best_iou, first_rank, best_grade, precision, ndcg = score_query(
            hits, entry, top_k=top_k, recall_k=recall_k
        )
        outcomes.append(
            QueryOutcome(
                query_id=entry.id,
                video=entry.video,
                query=entry.query,
                best_iou=best_iou,
                first_relevant_rank=first_rank,
                top_intervals=[(round(hit.start_s, 2), round(hit.end_s, 2)) for hit in hits[:3]],
                latency_ms=latency_ms,
                categories=entry.categories,
                expected_no_match=entry.expected_no_match,
                best_grade=best_grade,
                precision_at_k=precision,
                ndcg_at_k=ndcg,
                returned_count=len([hit for hit in hits if _hit_grade(hit, entry.graded) > 0]),
                result_count=len(hits),
                top_scores=[round(hit.score, 4) for hit in hits[:10]],
                top_segment_ids=[hit.segment_id for hit in hits[:10]],
            )
        )
        logger.info(
            "eval_query",
            variant=f"{mode}:{variant.key}",
            query_id=entry.id,
            expected_no_match=entry.expected_no_match,
            best_iou=round(best_iou, 3),
            rank=first_rank,
            precision=round(precision, 3),
            ndcg=round(ndcg, 3),
            elapsed_ms=round(latency_ms, 1),
        )
    return VariantResult(
        variant=variant,
        mode=mode,
        outcomes=outcomes,
        top_k=top_k,
        recall_k=recall_k,
    )


def _table(results: Sequence[VariantResult]) -> str:
    lines = [
        "| Variant | Mode | R@30 | R@150 | P@10 | nDCG@10 | MRR | no-match | mean IoU | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        lines.append(
            f"| {result.variant.label} | {result.mode} | {result.recall_at_30:.3f} | "
            f"{result.recall_at_150:.3f} | {result.precision_at_10:.3f} | "
            f"{result.ndcg_at_10:.3f} | {result.mrr:.3f} | {result.no_match_accuracy:.3f} | "
            f"{result.mean_iou:.3f} | {result.p50_ms:.0f} | {result.p95_ms:.0f} |"
        )
    return "\n".join(lines)


def _per_video_table(result: VariantResult) -> str:
    videos = sorted({outcome.video or "global" for outcome in result.outcomes})
    lines = [
        "| Video | Queries | R@30 | P@10 | nDCG@10 | MRR | no-match | mean IoU |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for video in videos:
        subset = [
            outcome
            for outcome in result.outcomes
            if (outcome.video or "global") == video
        ]
        evaluable = [outcome for outcome in subset if not outcome.expected_no_match]
        recalls = sum(
            1
            for outcome in evaluable
            if outcome.first_relevant_rank is not None and outcome.first_relevant_rank <= 30
        )
        mrr = statistics.fmean(
            (1.0 / outcome.first_relevant_rank) if outcome.first_relevant_rank is not None else 0.0
            for outcome in evaluable
        ) if evaluable else 0.0
        no_match = [outcome for outcome in subset if outcome.expected_no_match]
        no_match_acc = (
            sum(1 for outcome in no_match if outcome.result_count == 0) / len(no_match)
            if no_match
            else 1.0
        )
        mean_iou = statistics.fmean(outcome.best_iou for outcome in evaluable) if evaluable else 0.0
        lines.append(
            f"| {video} | {len(subset)} | {recalls / len(evaluable) if evaluable else 1.0:.3f} | "
            f"{statistics.fmean(o.precision_at_k for o in subset) if subset else 0.0:.3f} | "
            f"{statistics.fmean(o.ndcg_at_k for o in subset) if subset else 0.0:.3f} | {mrr:.3f} | "
            f"{no_match_acc:.3f} | {mean_iou:.3f} |"
        )
    return "\n".join(lines)


def _misses(result: VariantResult, limit: int = 12) -> str:
    misses = [
        outcome
        for outcome in result.outcomes
        if (
            outcome.expected_no_match and outcome.result_count > 0
        )
        or (
            not outcome.expected_no_match
            and (outcome.first_relevant_rank is None or outcome.first_relevant_rank > 10)
        )
    ]
    if not misses:
        return "No misses in the top 10 and no no-match false positives."
    lines = [
        "| Query | Video | Type | Best IoU | Rank | P@10 | Top hit intervals |",
        "|---|---|---|---|---|---|---|",
    ]
    for outcome in misses[:limit]:
        rank = outcome.first_relevant_rank if outcome.first_relevant_rank is not None else "-"
        intervals = ", ".join(f"{start:.1f}-{end:.1f}" for start, end in outcome.top_intervals)
        category = ",".join(outcome.categories) or "-"
        lines.append(
            f"| {outcome.query_id} | {outcome.video or 'global'} | {category} | "
            f"{outcome.best_iou:.3f} | {rank} | {outcome.precision_at_k:.3f} | {intervals} |"
        )
    return "\n".join(lines)


def _primary(results: Sequence[VariantResult]) -> VariantResult | None:
    preferred = ("calibrated-full", "fusion+rerank")
    for key in preferred:
        for result in results:
            if result.variant.key == key:
                return result
    return max(
        results,
        key=lambda item: (item.no_match_accuracy, item.precision_at_10, item.mrr),
        default=None,
    )


def _safe_label(label: str | None) -> str:
    if not label:
        return ""
    cleaned = "".join(char if char.isalnum() or char in "-_" else "-" for char in label)
    return f"-{cleaned}"


def _variant_payload(result: VariantResult) -> dict[str, object]:
    return {
        "variant": {
            "key": result.variant.key,
            "label": result.variant.label,
            "strategy": result.variant.strategy,
            "rerank": result.variant.rerank,
            "final_min_score": result.variant.final_min_score,
            "include_unreranked": result.variant.include_unreranked,
        },
        "mode": result.mode,
        "top_k": result.top_k,
        "recall_k": result.recall_k,
        "metrics": {
            "recall_at_30": result.recall_at_30,
            "recall_at_150": result.recall_at_150,
            "precision_at_10": result.precision_at_10,
            "ndcg_at_10": result.ndcg_at_10,
            "mrr": result.mrr,
            "no_match_accuracy": result.no_match_accuracy,
            "mean_iou": result.mean_iou,
            "p50_ms": result.p50_ms,
            "p95_ms": result.p95_ms,
        },
        "queries": [
            {
                "id": outcome.query_id,
                "video": outcome.video,
                "query": outcome.query,
                "categories": list(outcome.categories),
                "expected_no_match": outcome.expected_no_match,
                "best_iou": outcome.best_iou,
                "first_relevant_rank": outcome.first_relevant_rank,
                "best_grade": outcome.best_grade,
                "precision_at_k": outcome.precision_at_k,
                "ndcg_at_k": outcome.ndcg_at_k,
                "returned_count": outcome.returned_count,
                "result_count": outcome.result_count,
                "top_scores": outcome.top_scores,
                "top_segment_ids": outcome.top_segment_ids,
                "latency_ms": outcome.latency_ms,
                "top_intervals": outcome.top_intervals,
            }
            for outcome in result.outcomes
        ],
    }


def write_report(
    results: Sequence[VariantResult],
    versions: dict[Mode, str],
    query_count: int,
    video_count: int,
    search_settings: Settings,
    *,
    label: str | None,
    pipelines: Sequence[str],
    top_k: int,
    recall_k: int,
    dataset_path: Path,
) -> tuple[Path, Path | None]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    name = f"{timestamp}{_safe_label(label)}.md"
    path = RESULTS_DIR / name
    json_path = RESULTS_DIR / f"{timestamp}{_safe_label(label)}.json"
    best = _primary(results)
    parts = [
        f"# SceneSeek evaluation - {timestamp}",
        "",
        f"- Label: **{label or 'none'}**",
        f"- Pipelines: **{', '.join(pipelines)}**",
        f"- Queries: **{query_count}** across **{video_count}** CC-licensed clips",
        f"- Dataset: `{dataset_path.name}`",
        f"- Index versions: {', '.join(f'{mode}={version}' for mode, version in versions.items())}",
        f"- Hit criterion: temporal IoU >= {IOU_THRESHOLD}",
        "- Merging disabled in eval (`merge_gap_s=0`, `max_clip_s=2`) to score segments",
        f"- Rerank: weight={search_settings.search.rerank_weight}, "
        f"k={search_settings.search.rerank_k}, count={search_settings.search.rerank_count}",
        f"- Calibration: visual={search_settings.search.visual_alpha}*(raw-{search_settings.search.visual_baseline}) "
        f"+ {search_settings.search.relative_score_beta}z; "
        f"caption={search_settings.search.caption_alpha}*(raw-{search_settings.search.caption_baseline}) "
        f"+ {search_settings.search.relative_score_beta}z",
        f"- Fusion: agreement={search_settings.search.fusion_agreement_weight}; "
        f"final_min_score={search_settings.search.final_min_score}",
        f"- Query-type weighting: {search_settings.search.query_type_weighting}",
        f"- Top-K: {top_k}; Recall-K: {recall_k}",
        "",
        "## Summary",
        "",
        _table(results),
        "",
    ]
    if best is not None:
        parts.extend(
            [
                f"## Per video — {best.variant.label} ({best.mode})",
                "",
                _per_video_table(best),
                "",
                f"## Top-10 misses — {best.variant.label} ({best.mode})",
                "",
                _misses(best),
                "",
            ]
        )
    parts.extend(
        [
            "## Notes",
            "",
            "- Latency includes query embedding, Qdrant retrieval, calibration and optional VLM rerank.",
            "- Recall@30/150 measures whether at least one labeled interval appears in the returned top K.",
            "- No-match accuracy is evaluated on explicitly empty-relevance queries.",
            "- Per-query JSON output is provided alongside this report for regression diffing.",
            "",
        ]
    )
    payload = {
        "timestamp": timestamp,
        "label": label,
        "pipelines": list(pipelines),
        "query_count": query_count,
        "video_count": video_count,
        "top_k": top_k,
        "recall_k": recall_k,
        "versions": versions,
        "results": [_variant_payload(result) for result in results],
    }
    path.write_text("\n".join(parts), encoding="utf-8")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path, json_path


async def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SceneSeek retrieval evaluation")
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset.jsonl")
    parser.add_argument("--videos", type=Path, default=ROOT / "videos.json")
    parser.add_argument(
        "--modes",
        choices=["mean", "per_frame", "both"],
        default="both",
        help="which index representation(s) to evaluate",
    )
    parser.add_argument("--limit", type=int, default=None, help="limit number of queries")
    parser.add_argument(
        "--pipeline",
        choices=["legacy", "calibrated", "both"],
        default="legacy",
        help="which scoring pipeline to evaluate",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--recall-k", type=int, default=150)
    parser.add_argument("--label", default=None, help="human-readable run label")
    parser.add_argument("--no-rerank", action="store_true", help="skip rerank variants")
    parser.add_argument(
        "--rerank-weight", type=float, default=None, help="override search.rerank_weight"
    )
    parser.add_argument("--rerank-k", type=int, default=None, help="override search.rerank_k")
    parser.add_argument("--rerank-count", type=int, default=None, help="override search.rerank_count")
    parser.add_argument(
        "--query-type-weighting",
        action="store_true",
        help="enable query-type fusion weights as a separate experiment",
    )
    args = parser.parse_args(argv)

    videos = load_manifest(args.videos)
    dataset = load_dataset(args.dataset)
    if args.limit is not None:
        dataset = dataset[: args.limit]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    state = _load_state()
    modes: list[Mode] = ["mean", "per_frame"] if args.modes == "both" else [args.modes]
    pipelines: list[Literal["legacy", "calibrated"]] = (
        ["legacy", "calibrated"] if args.pipeline == "both" else [args.pipeline]
    )

    mean_settings = eval_settings(
        "mean",
        rerank_weight=args.rerank_weight,
        rerank_k=args.rerank_k,
        pipeline="legacy",
        rerank_count=args.rerank_count,
        query_type_weighting=args.query_type_weighting,
    )
    context = await build_context(mean_settings)
    versions: dict[Mode, str] = {}
    results: list[VariantResult] = []
    try:
        ids = await register_videos(context, videos, state)
        for mode in modes:
            for pipeline in pipelines:
                settings = eval_settings(
                    mode,
                    rerank_weight=args.rerank_weight,
                    rerank_k=args.rerank_k,
                    pipeline=pipeline,
                    rerank_count=args.rerank_count,
                    query_type_weighting=args.query_type_weighting,
                )
                pass_context = AppContext(
                    settings=settings,
                    files=context.files,
                    metadata=context.metadata,
                    vectors=context.vectors,
                    models=context.models,
                )
                version = await index_videos(pass_context, videos, ids, mode)
                versions[mode] = version
                variants = _variants_for(pipeline, mode, no_rerank=args.no_rerank)
                for variant in variants:
                    logger.info("eval_variant_start", mode=mode, pipeline=pipeline, variant=variant.key)
                    results.append(
                        await evaluate_variant(
                            pass_context,
                            dataset,
                            ids,
                            version,
                            mode,
                            variant,
                            top_k=args.top_k,
                            recall_k=args.recall_k,
                        )
                    )
    finally:
        await context.aclose()

    report_path, json_path = write_report(
        results,
        versions,
        len(dataset),
        len(videos),
        mean_settings,
        label=args.label,
        pipelines=pipelines,
        top_k=args.top_k,
        recall_k=args.recall_k,
        dataset_path=args.dataset,
    )
    print(_table(results))
    print(f"\nreport: {report_path}")
    print(f"json: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
