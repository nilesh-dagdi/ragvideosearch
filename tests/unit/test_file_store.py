from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from sceneseek.domain.errors import (
    InvalidInputError,
    StorageError,
    UnsupportedMediaError,
    UploadTooLargeError,
)
from sceneseek.store.files import FileStore


async def _chunks(*parts: bytes) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


@pytest.mark.asyncio
async def test_save_video_streams_and_hashes(tmp_path: Path) -> None:
    store = FileStore(tmp_path, allowed_ext=[".mp4"], max_bytes=100)
    stored = await store.save_video(_chunks(b"abc", b"def"), "My Clip.MP4")

    assert stored.path.read_bytes() == b"abcdef"
    assert stored.sha256 == hashlib.sha256(b"abcdef").hexdigest()
    assert stored.size_bytes == 6
    assert stored.path.suffix == ".mp4"
    assert store.relative(stored.path).startswith("videos")


@pytest.mark.asyncio
async def test_rejects_unsupported_extension(tmp_path: Path) -> None:
    store = FileStore(tmp_path, allowed_ext=[".mp4"])
    with pytest.raises(UnsupportedMediaError):
        await store.save_video(_chunks(b"data"), "clip.avi")


@pytest.mark.asyncio
async def test_rejects_oversized_upload_and_cleans_up(tmp_path: Path) -> None:
    store = FileStore(tmp_path, allowed_ext=[".mp4"], max_bytes=5)
    with pytest.raises(UploadTooLargeError):
        await store.save_video(_chunks(b"123", b"456"), "clip.mp4")
    assert list(store.videos_dir.iterdir()) == []


@pytest.mark.asyncio
async def test_rejects_empty_upload(tmp_path: Path) -> None:
    store = FileStore(tmp_path, allowed_ext=[".mp4"])
    with pytest.raises(InvalidInputError):
        await store.save_video(_chunks(), "clip.mp4")
    assert list(store.videos_dir.iterdir()) == []


def test_path_traversal_is_blocked(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    assert store.resolve("videos/x.mp4").is_relative_to(store.root)
    with pytest.raises(StorageError):
        store.resolve("../escape.mp4")


def test_relative_outside_root_raises(tmp_path: Path) -> None:
    store = FileStore(tmp_path / "store")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"x")
    with pytest.raises(StorageError):
        store.relative(outside)


def test_cache_path_is_deterministic(tmp_path: Path) -> None:
    store = FileStore(tmp_path)
    first = store.cache_path("video:0:1.0:2.0")
    second = store.cache_path("video:0:1.0:2.0")
    other = store.cache_path("video:0:2.0:3.0")
    assert first == second
    assert first != other
    assert first.parent == store.cache_dir


@pytest.mark.asyncio
async def test_delete_is_idempotent(tmp_path: Path) -> None:
    store = FileStore(tmp_path, allowed_ext=[".mp4"])
    stored = await store.save_video(_chunks(b"data"), "clip.mp4")
    relative = store.relative(stored.path)
    assert store.exists(relative)
    store.delete(relative)
    assert not store.exists(relative)
    store.delete(relative)
