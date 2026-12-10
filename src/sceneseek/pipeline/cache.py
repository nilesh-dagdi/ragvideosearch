"""Persistent caption cache keyed by frame content + prompt version."""

from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path

import structlog

from sceneseek.domain.models import Caption, SegmentFrames
from sceneseek.store.files import FileStore

logger = structlog.get_logger(__name__)


class CaptionCache:
    def __init__(self, files: FileStore, prompt_version: str) -> None:
        self._files = files
        self._prompt_version = prompt_version

    def key(self, segment: SegmentFrames) -> str:
        hasher = hashlib.sha256()
        hasher.update(self._prompt_version.encode("utf-8"))
        hasher.update(b"|frames|")
        for frame in segment.frames:
            hasher.update(len(frame.image_jpeg).to_bytes(4, "big"))
            hasher.update(frame.image_jpeg)
        return hasher.hexdigest()

    def _path(self, segment: SegmentFrames) -> Path:
        return self._files.cache_path(self.key(segment), suffix=".json")

    async def get(self, segment: SegmentFrames) -> Caption | None:
        return await asyncio.to_thread(self._read, self._path(segment))

    @staticmethod
    def _read(path: Path) -> Caption | None:
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            return Caption.model_validate_json(raw)
        except ValueError:
            logger.warning("caption_cache_corrupt", path=str(path))
            return None

    async def put(self, segment: SegmentFrames, caption: Caption) -> None:
        await asyncio.to_thread(self._write, self._path(segment), caption.model_dump_json())

    @staticmethod
    def _write(path: Path, text: str) -> None:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
