"""Local file store: streaming uploads, clips, and hash-keyed cache."""

from __future__ import annotations

import hashlib
import os
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from sceneseek.domain.errors import (
    InvalidInputError,
    StorageError,
    UnsupportedMediaError,
    UploadTooLargeError,
)


@dataclass(frozen=True, slots=True)
class StoredFile:
    id: str
    path: Path
    size_bytes: int
    sha256: str


class FileStore:
    def __init__(
        self,
        root: Path,
        *,
        allowed_ext: list[str] | None = None,
        max_bytes: int | None = None,
    ) -> None:
        self.root = root.expanduser().resolve()
        self.videos_dir = self.root / "videos"
        self.clips_dir = self.root / "clips"
        self.cache_dir = self.root / "cache"
        self._allowed_ext = {ext.lower() for ext in (allowed_ext or [".mp4"])}
        self._max_bytes = max_bytes
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        for directory in (self.root, self.videos_dir, self.clips_dir, self.cache_dir):
            directory.mkdir(parents=True, exist_ok=True)

    async def save_video(self, chunks: AsyncIterator[bytes], filename: str) -> StoredFile:
        suffix = Path(filename).suffix.lower()
        if suffix not in self._allowed_ext:
            raise UnsupportedMediaError(f"unsupported extension {suffix or '(none)'}")

        file_id = uuid.uuid4().hex
        destination = self.videos_dir / f"{file_id}{suffix}"
        temporary = destination.with_suffix(destination.suffix + ".part")
        hasher = hashlib.sha256()
        size = 0
        try:
            with temporary.open("wb") as handle:
                async for chunk in chunks:
                    size += len(chunk)
                    if self._max_bytes is not None and size > self._max_bytes:
                        raise UploadTooLargeError(f"upload exceeds {self._max_bytes} bytes")
                    hasher.update(chunk)
                    handle.write(chunk)
            if size == 0:
                raise InvalidInputError("uploaded file is empty")
            os.replace(temporary, destination)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

        return StoredFile(
            id=file_id,
            path=destination,
            size_bytes=size,
            sha256=hasher.hexdigest(),
        )

    def resolve(self, relative: str) -> Path:
        candidate = (self.root / relative.replace("\\", "/")).resolve()
        if not candidate.is_relative_to(self.root):
            raise StorageError(f"path escapes file store: {relative}")
        return candidate

    def relative(self, path: Path) -> str:
        resolved = path.resolve()
        if not resolved.is_relative_to(self.root):
            raise StorageError(f"path outside file store: {path}")
        return str(resolved.relative_to(self.root))

    def exists(self, relative: str) -> bool:
        return self.resolve(relative).is_file()

    def delete(self, relative: str) -> None:
        self.resolve(relative).unlink(missing_ok=True)

    def clip_path(self, clip_id: str) -> Path:
        return self.clips_dir / f"{clip_id}.mp4"

    def cache_path(self, key: str, *, suffix: str = ".mp4") -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        return self.cache_dir / f"{digest}{suffix}"
