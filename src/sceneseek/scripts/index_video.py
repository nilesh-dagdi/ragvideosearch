"""Register and index a video file (or re-index an existing video id)."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import asdict
from pathlib import Path

from sceneseek.config import get_settings
from sceneseek.deps import AppContext, build_context
from sceneseek.ingest.probe import probe_video
from sceneseek.pipeline.indexing import Indexer
from sceneseek.store.metadata import VideoRow


async def _file_chunks(path: Path) -> AsyncIterator[bytes]:
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            yield chunk


async def _register(context: AppContext, path: Path) -> str:
    if not path.is_file():
        raise SystemExit(f"not a file: {path}")
    stored = await context.files.save_video(_file_chunks(path), path.name)
    meta = await asyncio.to_thread(probe_video, stored.path, context.settings.clips.ffmpeg_dir)
    row = VideoRow(
        id=stored.id,
        filename=path.name,
        path=context.files.relative(stored.path),
        duration_s=meta.duration_s,
        fps=meta.fps,
        width=meta.width,
        height=meta.height,
    )
    await context.metadata.add_video(row)
    return stored.id


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Index a video for SceneSeek")
    parser.add_argument("path", nargs="?", type=Path, help="video file to add and index")
    parser.add_argument("--video-id", help="re-index an existing video id")
    return parser


async def _run(path: Path | None, video_id: str | None) -> int:
    if (path is None) == (video_id is None):
        raise SystemExit("provide exactly one of: PATH or --video-id")
    settings = get_settings()
    context = await build_context(settings)
    try:
        if video_id is not None:
            resolved_id = video_id
        else:
            assert path is not None
            resolved_id = await _register(context, path)
        indexer = Indexer(
            settings,
            metadata=context.metadata,
            vectors=context.vectors,
            files=context.files,
            image_embedder=context.models.image_embedder,
            text_embedder=context.models.text_embedder,
            captioner=context.models.captioner,
            caption_prompt_version=context.models.caption_prompt_version,
        )
        result = await indexer.index(resolved_id)
        print(json.dumps(asdict(result), indent=2))
        return 0 if result.status == "ready" else 1
    finally:
        await context.aclose()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(_run(args.path, args.video_id))


if __name__ == "__main__":
    raise SystemExit(main())
