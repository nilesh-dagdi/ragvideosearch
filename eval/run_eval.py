"""Retrieval evaluation for SceneSeek.

Downloads the CC-licensed manifest clips (if missing), indexes them into
dedicated Qdrant collections (``eval_segments`` / ``eval_frames``) and SQLite
under ``eval/media/data``, then compares retrieval variants:

- visual-only, caption-only, fusion, fusion + rerank
- mean segment vectors vs per-frame visual vectors

Metrics: Recall@1/5/10, MRR, temporal IoU (hit if IoU >= 0.3), latency p50/p95.
Reports are written to ``eval/results/{timestamp}.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import urllib.request
import zipfile
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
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
    video: str
    query: str
    relevant: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class Variant:
    key: str
    label: str
    strategy: SearchStrategy
    rerank: bool


@dataclass(slots=True)
class QueryOutcome:
    query_id: str
    video: str
    query: str
    best_iou: float
    first_relevant_rank: int | None
    top_intervals: list[tuple[float, float]]
    latency_ms: float


@dataclass(slots=True)
class VariantResult:
    variant: Variant
    mode: Mode
    outcomes: list[QueryOutcome]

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
    def mrr(self) -> float:
        if not self.outcomes:
            return 0.0
        return statistics.fmean(
            1.0 / outcome.first_relevant_rank if outcome.first_relevant_rank is not None else 0.0
            for outcome in self.outcomes
        )

    @property
    def mean_iou(self) -> float:
        return statistics.fmean(o.best_iou for o in self.outcomes) if self.outcomes else 0.0

    @property
    def p50_ms(self) -> float:
        return _percentile([o.latency_ms for o in self.outcomes], 50)

    @property
    def p95_ms(self) -> float:
        return _percentile([o.latency_ms for o in self.outcomes], 95)

    def _recall(self, k: int) -> float:
        if not self.outcomes:
            return 0.0
        hits = sum(
            1
            for outcome in self.outcomes
            if outcome.first_relevant_rank is not None and outcome.first_relevant_rank <= k
        )
        return hits / len(self.outcomes)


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
        queries.append(
            EvalQuery(
                id=item["id"],
                video=item["video"],
                query=item["query"],
                relevant=tuple((float(start), float(end)) for start, end in item["relevant"]),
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
) -> Settings:
    base = get_settings()
    update: dict[str, float | int] = {"merge_gap_s": 0.0, "max_clip_s": 2.0}
    if rerank_weight is not None:
        update["rerank_weight"] = rerank_weight
    if rerank_k is not None:
        update["rerank_k"] = rerank_k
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


def score_query(
    hits: Sequence[SearchHit], relevant: Sequence[tuple[float, float]]
) -> tuple[float, int | None]:
    best_iou = 0.0
    first_rank: int | None = None
    for rank, hit in enumerate(hits, start=1):
        hit_iou = max(temporal_iou((hit.start_s, hit.end_s), interval) for interval in relevant)
        best_iou = max(best_iou, hit_iou)
        if first_rank is None and hit_iou >= IOU_THRESHOLD:
            first_rank = rank
    return best_iou, first_rank


async def evaluate_variant(
    context: AppContext,
    dataset: Sequence[EvalQuery],
    ids: dict[str, str],
    version: str,
    mode: Mode,
    variant: Variant,
) -> VariantResult:
    engine = build_search_engine(context, version)
    outcomes: list[QueryOutcome] = []
    for entry in dataset:
        video_id = ids[entry.video]
        started = time.perf_counter()
        hits = await engine.search(
            entry.query,
            video_id=video_id,
            top_k=10,
            rerank=variant.rerank,
            strategy=variant.strategy,
        )
        latency_ms = (time.perf_counter() - started) * 1000
        best_iou, first_rank = score_query(hits, entry.relevant)
        outcomes.append(
            QueryOutcome(
                query_id=entry.id,
                video=entry.video,
                query=entry.query,
                best_iou=best_iou,
                first_relevant_rank=first_rank,
                top_intervals=[(round(hit.start_s, 2), round(hit.end_s, 2)) for hit in hits[:3]],
                latency_ms=latency_ms,
            )
        )
        logger.info(
            "eval_query",
            variant=f"{mode}:{variant.key}",
            query_id=entry.id,
            best_iou=round(best_iou, 3),
            rank=first_rank,
            elapsed_ms=round(latency_ms, 1),
        )
    return VariantResult(variant=variant, mode=mode, outcomes=outcomes)


def _table(results: Sequence[VariantResult]) -> str:
    lines = [
        "| Variant | Mode | R@1 | R@5 | R@10 | MRR | mean IoU | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        lines.append(
            f"| {result.variant.label} | {result.mode} | {result.recall_at_1:.3f} | "
            f"{result.recall_at_5:.3f} | {result.recall_at_10:.3f} | {result.mrr:.3f} | "
            f"{result.mean_iou:.3f} | {result.p50_ms:.0f} | {result.p95_ms:.0f} |"
        )
    return "\n".join(lines)


def _per_video_table(result: VariantResult) -> str:
    videos = sorted({outcome.video for outcome in result.outcomes})
    lines = ["| Video | Queries | R@5 | MRR | mean IoU |", "|---|---|---|---|---|"]
    for video in videos:
        subset = [outcome for outcome in result.outcomes if outcome.video == video]
        recalls = sum(
            1
            for outcome in subset
            if outcome.first_relevant_rank is not None and outcome.first_relevant_rank <= 5
        )
        mrr = statistics.fmean(
            (1.0 / outcome.first_relevant_rank) if outcome.first_relevant_rank is not None else 0.0
            for outcome in subset
        )
        mean_iou = statistics.fmean(outcome.best_iou for outcome in subset)
        lines.append(
            f"| {video} | {len(subset)} | {recalls / len(subset):.3f} | {mrr:.3f} | "
            f"{mean_iou:.3f} |"
        )
    return "\n".join(lines)


def _misses(result: VariantResult, limit: int = 12) -> str:
    misses = [
        outcome
        for outcome in result.outcomes
        if outcome.first_relevant_rank is None or outcome.first_relevant_rank > 5
    ]
    if not misses:
        return "No misses in the top 5."
    lines = ["| Query | Video | Best IoU | Rank | Top hit intervals |", "|---|---|---|---|---|"]
    for outcome in misses[:limit]:
        rank = outcome.first_relevant_rank if outcome.first_relevant_rank is not None else "-"
        intervals = ", ".join(f"{start:.1f}-{end:.1f}" for start, end in outcome.top_intervals)
        lines.append(
            f"| {outcome.query_id} | {outcome.video} | {outcome.best_iou:.3f} | {rank} | {intervals} |"
        )
    return "\n".join(lines)


def _primary(results: Sequence[VariantResult]) -> VariantResult | None:
    for result in results:
        if result.variant.key == "fusion+rerank":
            return result
    return max(results, key=lambda item: (item.recall_at_5, item.mrr), default=None)


def write_report(
    results: Sequence[VariantResult],
    versions: dict[Mode, str],
    query_count: int,
    video_count: int,
    search_settings: Settings,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{timestamp}.md"
    best = _primary(results)
    parts = [
        f"# SceneSeek evaluation - {timestamp}",
        "",
        f"- Queries: **{query_count}** across **{video_count}** CC-licensed clips",
        f"- Index versions: {', '.join(f'{mode}={version}' for mode, version in versions.items())}",
        f"- Hit criterion: temporal IoU >= {IOU_THRESHOLD}",
        "- Merging disabled in eval (`merge_gap_s=0`, `max_clip_s=2`) to score segments",
        f"- Rerank: weight={search_settings.search.rerank_weight}, "
        f"k={search_settings.search.rerank_k}",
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
                f"## Top-5 misses — {best.variant.label} ({best.mode})",
                "",
                _misses(best),
                "",
            ]
        )
    parts.extend(
        [
            "## Notes",
            "",
            "- Latency includes query embedding, Qdrant retrieval and optional VLM rerank.",
            "- `per_frame` uses frame-level visual points (built by re-indexing with "
            "`segmentation.vector_mode=per_frame`).",
            "",
        ]
    )
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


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
        "--rerank-weight", type=float, default=None, help="override search.rerank_weight"
    )
    parser.add_argument("--rerank-k", type=int, default=None, help="override search.rerank_k")
    args = parser.parse_args(argv)

    videos = load_manifest(args.videos)
    dataset = load_dataset(args.dataset)
    if args.limit is not None:
        dataset = dataset[: args.limit]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    state = _load_state()
    modes: list[Mode] = ["mean", "per_frame"] if args.modes == "both" else [args.modes]

    mean_settings = eval_settings("mean", rerank_weight=args.rerank_weight, rerank_k=args.rerank_k)
    context = await build_context(mean_settings)
    versions: dict[Mode, str] = {}
    results: list[VariantResult] = []
    try:
        ids = await register_videos(context, videos, state)
        for mode in modes:
            settings = eval_settings(mode, rerank_weight=args.rerank_weight, rerank_k=args.rerank_k)
            pass_context = AppContext(
                settings=settings,
                files=context.files,
                metadata=context.metadata,
                vectors=context.vectors,
                models=context.models,
            )
            version = await index_videos(pass_context, videos, ids, mode)
            versions[mode] = version
            if mode == "mean":
                variants = [
                    Variant("visual", "visual-only", "visual", False),
                    Variant("caption", "caption-only", "caption", False),
                    Variant("fusion", "fusion", "fusion", False),
                    Variant("fusion+rerank", "fusion+rerank", "fusion", True),
                ]
            else:
                variants = [
                    Variant("per_frame", "per-frame visual", "per_frame", False),
                    Variant("per_frame+rerank", "per-frame+rerank", "per_frame", True),
                ]
            for variant in variants:
                logger.info("eval_variant_start", mode=mode, variant=variant.key)
                results.append(
                    await evaluate_variant(pass_context, dataset, ids, version, mode, variant)
                )
    finally:
        await context.aclose()

    report_path = write_report(results, versions, len(dataset), len(videos), mean_settings)
    print(_table(results))
    print(f"\nreport: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
