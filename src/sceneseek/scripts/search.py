"""Search indexed videos from the command line."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence

from sceneseek.config import get_settings
from sceneseek.deps import build_context
from sceneseek.pipeline.indexing import compute_index_version
from sceneseek.pipeline.search import SearchEngine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search SceneSeek")
    parser.add_argument("query", help="natural-language query")
    parser.add_argument("--video-id", help="restrict to one video")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--no-rerank", action="store_true", help="skip VLM reranking")
    parser.add_argument("--json", action="store_true", help="emit JSON")
    return parser


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    context = await build_context(settings)
    try:
        if args.video_id:
            row = await context.metadata.get_video(args.video_id)
            if row is None:
                raise SystemExit(f"unknown video id: {args.video_id}")
            if row.index_version is None:
                raise SystemExit(f"video {args.video_id} is not indexed")
            index_version = row.index_version
        else:
            index_version = compute_index_version(
                settings,
                caption_prompt_version=context.models.caption_prompt_version,
            )

        engine = SearchEngine(
            settings,
            metadata=context.metadata,
            vectors=context.vectors,
            image_embedder=context.models.image_embedder,
            text_embedder=context.models.text_embedder,
            reranker=context.models.reranker,
            index_version=index_version,
        )
        hits = await engine.search(
            args.query,
            video_id=args.video_id,
            top_k=args.top_k,
            rerank=not args.no_rerank,
        )
        if args.json:
            print(json.dumps([hit.model_dump(mode="json") for hit in hits], indent=2))
        else:
            if not hits:
                print("no results")
            for position, hit in enumerate(hits, start=1):
                summary = hit.caption.summary if hit.caption else ""
                print(
                    f"{position}. score={hit.score:.3f} "
                    f"[{hit.start_s:.2f}-{hit.end_s:.2f}s] "
                    f"{hit.video_id[:8]} {summary}"
                )
        return 0
    finally:
        await context.aclose()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
