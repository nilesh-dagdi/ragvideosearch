"""Benchmark search latency under concurrency from the command line."""

from __future__ import annotations

import argparse
import asyncio
import time
from collections.abc import Sequence

import numpy as np

from sceneseek.config import get_settings
from sceneseek.deps import AppContext, build_context, build_search_engine
from sceneseek.pipeline.indexing import compute_index_version
from sceneseek.pipeline.search import SearchEngine

DEFAULT_QUERIES = [
    "a person walking",
    "someone crying",
    "a wide landscape",
    "two people talking",
    "a dragon flying",
    "close-up of a face",
    "an animal running",
    "dark night scene",
    "a celebration",
    "something scary",
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark SceneSeek search latency")
    parser.add_argument("--video-id", help="restrict to one video")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=1, help="repeat each query N times")
    parser.add_argument("--mode", choices=["on", "off", "both"], default="both")
    parser.add_argument("--queries", help="comma-separated queries (defaults to a built-in set)")
    return parser


def _queries(raw: str | None) -> list[str]:
    if not raw:
        return DEFAULT_QUERIES
    return [item.strip() for item in raw.split(",") if item.strip()]


async def _run_mode(
    engine: SearchEngine,
    queries: Sequence[str],
    *,
    top_k: int,
    rerank: bool,
    concurrency: int,
    rounds: int,
    video_id: str | None,
) -> list[float]:
    semaphore = asyncio.Semaphore(concurrency)
    latencies: list[float] = []

    async def one(query: str) -> None:
        async with semaphore:
            started = time.perf_counter()
            await engine.search(query, video_id=video_id, top_k=top_k, rerank=rerank)
            latencies.append(time.perf_counter() - started)

    await asyncio.gather(*(one(query) for query in queries for _ in range(rounds)))
    return latencies


def _summarize(latencies: Sequence[float]) -> dict[str, float]:
    if not latencies:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "n": float(len(latencies)),
        "p50": float(np.percentile(latencies, 50)),
        "p95": float(np.percentile(latencies, 95)),
        "max": float(np.max(latencies)),
    }


async def _select_index_version(context: AppContext, video_id: str | None) -> str:
    if video_id:
        row = await context.metadata.get_video(video_id)
        if row is None:
            raise SystemExit(f"unknown video id: {video_id}")
        if row.index_version is None:
            raise SystemExit(f"video {video_id} is not indexed")
        return row.index_version
    return compute_index_version(
        context.settings, caption_prompt_version=context.models.caption_prompt_version
    )


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    context = await build_context(settings)
    try:
        index_version = await _select_index_version(context, args.video_id)
        engine = build_search_engine(context, index_version)
        queries = _queries(args.queries)
        modes = ["off", "on"] if args.mode == "both" else [args.mode]

        print("| rerank | n | p50 (ms) | p95 (ms) | max (ms) | target |")
        print("|---|---|---|---|---|---|")
        for mode in modes:
            latencies = await _run_mode(
                engine,
                queries,
                top_k=args.top_k,
                rerank=mode == "on",
                concurrency=args.concurrency,
                rounds=args.rounds,
                video_id=args.video_id,
            )
            summary = _summarize(latencies)
            target_s = 4.0 if mode == "on" else 0.5
            passed = summary["p95"] < target_s
            print(
                f"| {mode} | {int(summary['n'])} "
                f"| {summary['p50'] * 1000:.0f} | {summary['p95'] * 1000:.0f} "
                f"| {summary['max'] * 1000:.0f} "
                f"| {'PASS' if passed else 'FAIL'} (<{target_s * 1000:.0f}) |"
            )
        return 0
    finally:
        await context.aclose()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
