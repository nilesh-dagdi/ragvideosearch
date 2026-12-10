from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from sceneseek.clips.cutter import ClipCutter
from sceneseek.config import Settings
from sceneseek.domain.errors import InvalidInputError, NotFoundError
from sceneseek.ingest.probe import probe_video
from sceneseek.store.files import FileStore
from sceneseek.store.metadata import MetadataStore, VideoRow


@dataclass
class ClipEnv:
    settings: Settings
    files: FileStore
    metadata: MetadataStore
    cutter: ClipCutter
    video_id: str


async def _chunks(path: Path) -> AsyncIterator[bytes]:
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 16):
            yield chunk


async def _make_env(settings: Settings, sample_video: Path) -> ClipEnv:
    settings.ensure_dirs()
    files = FileStore(
        settings.data_dir,
        allowed_ext=settings.limits.allowed_ext,
        max_bytes=settings.limits.max_upload_mb * 1024 * 1024,
    )
    metadata = MetadataStore(settings.db_path)
    stored = await files.save_video(_chunks(sample_video), sample_video.name)
    meta = probe_video(stored.path, settings.clips.ffmpeg_dir)
    video_id = stored.id
    await metadata.add_video(
        VideoRow(
            id=video_id,
            filename=sample_video.name,
            path=files.relative(stored.path),
            duration_s=meta.duration_s,
            fps=meta.fps,
            width=meta.width,
            height=meta.height,
            status="ready",
        )
    )
    return ClipEnv(
        settings=settings,
        files=files,
        metadata=metadata,
        cutter=ClipCutter(settings, files=files, metadata=metadata),
        video_id=video_id,
    )


@pytest.mark.asyncio
async def test_cut_with_padding_and_cache_hit(
    settings: Settings, sample_video: Path, binaries: tuple[str, str]
) -> None:
    env = await _make_env(settings, sample_video)
    try:
        first = await env.cutter.cut(env.video_id, 2.0, 4.0)
        assert not first.cached
        assert first.start_s == pytest.approx(1.5)
        assert first.end_s == pytest.approx(4.5)
        assert first.path.is_file()
        assert first.path.parent == env.files.cache_dir

        meta = probe_video(first.path, settings.clips.ffmpeg_dir)
        assert abs(meta.duration_s - first.duration_s) <= 0.5

        row = await env.metadata.get_clip(first.clip_id)
        assert row is not None
        assert row.path == env.files.relative(first.path)

        second = await env.cutter.cut(env.video_id, 2.0, 4.0)
        assert second.cached
        assert second.path == first.path
        assert second.clip_id == first.clip_id
    finally:
        env.metadata.close()


@pytest.mark.asyncio
async def test_padding_clamps_at_start(
    settings: Settings, sample_video: Path, binaries: tuple[str, str]
) -> None:
    env = await _make_env(settings, sample_video)
    try:
        result = await env.cutter.cut(env.video_id, 0.0, 0.5)
        assert result.start_s == 0.0
        assert result.end_s == pytest.approx(1.0)
    finally:
        env.metadata.close()


@pytest.mark.asyncio
async def test_fast_copy(settings: Settings, sample_video: Path, binaries: tuple[str, str]) -> None:
    env = await _make_env(settings, sample_video)
    try:
        result = await env.cutter.cut(env.video_id, 2.0, 4.0, fast_copy=True)
        assert result.path.is_file()
        meta = probe_video(result.path, settings.clips.ffmpeg_dir)
        assert meta.duration_s > 0.5
    finally:
        env.metadata.close()


@pytest.mark.asyncio
async def test_rejects_bad_input(
    settings: Settings, sample_video: Path, binaries: tuple[str, str]
) -> None:
    env = await _make_env(settings, sample_video)
    try:
        with pytest.raises(InvalidInputError):
            await env.cutter.cut(env.video_id, 3.0, 3.0)
        with pytest.raises(InvalidInputError):
            await env.cutter.cut(env.video_id, -1.0, 2.0)
        with pytest.raises(InvalidInputError):
            await env.cutter.cut(env.video_id, 10.0, 12.0)
        with pytest.raises(NotFoundError):
            await env.cutter.cut("missing", 0.0, 1.0)
    finally:
        env.metadata.close()
