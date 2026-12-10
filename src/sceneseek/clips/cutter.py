"""ffmpeg clip cutter with padding, cache, timeout, and duration verification."""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path

import structlog

from sceneseek.config import Settings
from sceneseek.domain.errors import (
    ClipCutError,
    InvalidInputError,
    NotFoundError,
)
from sceneseek.ingest.probe import probe_video
from sceneseek.store.files import FileStore
from sceneseek.store.metadata import ClipRow, MetadataStore
from sceneseek.util import resolve_binary

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class ClipResult:
    clip_id: str
    path: Path
    cached: bool
    start_s: float
    end_s: float
    duration_s: float


class ClipCutter:
    def __init__(
        self,
        settings: Settings,
        *,
        files: FileStore,
        metadata: MetadataStore,
    ) -> None:
        self._settings = settings
        self._files = files
        self._metadata = metadata
        self._semaphore = asyncio.Semaphore(settings.clips.concurrency)

    def _source_path(self, stored: str) -> Path:
        path = Path(stored)
        if not path.is_absolute():
            path = self._settings.data_dir / path
        if not path.is_file():
            raise NotFoundError(f"source video missing: {path}")
        return path

    async def cut(
        self,
        video_id: str,
        start_s: float,
        end_s: float,
        *,
        fast_copy: bool | None = None,
    ) -> ClipResult:
        if not math.isfinite(start_s) or not math.isfinite(end_s):
            raise InvalidInputError("clip bounds must be finite")
        if start_s < 0 or end_s <= start_s:
            raise InvalidInputError("invalid clip bounds")
        row = await self._metadata.get_video(video_id)
        if row is None:
            raise NotFoundError(f"video {video_id} not found")
        if row.status != "ready":
            raise InvalidInputError(f"video {video_id} is not ready")
        if start_s >= row.duration_s:
            raise InvalidInputError("start is past the end of the video")

        pad = self._settings.clips.pad_s
        start = max(0.0, start_s - pad)
        end = min(row.duration_s, end_s + pad)
        if end - start <= 1e-3:
            raise InvalidInputError("clip is empty after clamping")

        mode = fast_copy if fast_copy is not None else self._settings.clips.fast_copy
        key = f"{video_id}:{start:.3f}:{end:.3f}:{'copy' if mode else 'encode'}"
        if not mode:
            key += f":{self._settings.clips.crf}:{self._settings.clips.preset}"
        clip_id = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        path = self._files.cache_path(key)

        if path.is_file() and path.stat().st_size > 0:
            await self._record(clip_id, video_id, start, end, path)
            return ClipResult(clip_id, path, True, start, end, end - start)

        async with self._semaphore:
            if not (path.is_file() and path.stat().st_size > 0):
                source = self._source_path(row.path)
                await self._render(source, path, start, end, mode)

        await self._record(clip_id, video_id, start, end, path)
        logger.info(
            "clip_cut",
            video_id=video_id,
            clip_id=clip_id,
            start_s=round(start, 2),
            end_s=round(end, 2),
            fast_copy=mode,
        )
        return ClipResult(clip_id, path, False, start, end, end - start)

    async def _record(
        self,
        clip_id: str,
        video_id: str,
        start_s: float,
        end_s: float,
        path: Path,
    ) -> None:
        await self._metadata.upsert_clip(
            ClipRow(
                id=clip_id,
                video_id=video_id,
                start_s=start_s,
                end_s=end_s,
                path=self._files.relative(path),
            )
        )

    async def _render(
        self,
        source: Path,
        destination: Path,
        start_s: float,
        end_s: float,
        fast_copy: bool,
    ) -> None:
        ffmpeg = resolve_binary("ffmpeg", self._settings.clips.ffmpeg_dir)
        length = end_s - start_s
        args = [
            ffmpeg,
            "-nostdin",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_s:.3f}",
            "-i",
            str(source),
            "-t",
            f"{length:.3f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
        ]
        if fast_copy:
            args += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
        else:
            args += [
                "-c:v",
                "libx264",
                "-preset",
                self._settings.clips.preset,
                "-crf",
                str(self._settings.clips.crf),
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-movflags",
                "+faststart",
            ]
        temporary = destination.with_name(destination.name + ".part")
        args += ["-f", "mp4", str(temporary)]
        try:
            await self._run(args, self._settings.clips.timeout_s)
            meta = await asyncio.to_thread(probe_video, temporary, self._settings.clips.ffmpeg_dir)
            tolerance = 2.0 if fast_copy else max(0.5, length * 0.05)
            if abs(meta.duration_s - length) > tolerance:
                raise ClipCutError(
                    f"clip duration {meta.duration_s:.2f}s differs from requested {length:.2f}s"
                )
            os.replace(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    @staticmethod
    async def _run(args: list[str], timeout_s: float) -> None:
        try:
            process = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise ClipCutError(f"could not start ffmpeg: {exc}") from exc
        try:
            _, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_s)
        except TimeoutError as exc:
            process.kill()
            await process.wait()
            raise ClipCutError("ffmpeg timed out") from exc
        if process.returncode != 0:
            message = stderr.decode("utf-8", errors="replace").strip()
            raise ClipCutError(f"ffmpeg failed: {message[:400]}")
