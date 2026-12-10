from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from sceneseek.config import Settings, get_settings, load_settings
from sceneseek.util import resolve_binary, run_capture


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    remote_enabled = os.environ.get("SCENESEEK_REMOTE") == "1"
    gpu_enabled = os.environ.get("SCENESEEK_GPU") == "1"
    for item in items:
        if "remote" in item.keywords and not remote_enabled:
            item.add_marker(pytest.mark.skip(reason="remote model server not enabled"))
        if "gpu" in item.keywords and not gpu_enabled:
            item.add_marker(pytest.mark.skip(reason="GPU not enabled"))


@pytest.fixture
def settings(tmp_path: Path) -> Iterator[Settings]:
    s = load_settings(paths={"data_dir": str(tmp_path)})
    s.ensure_dirs()
    yield s


@pytest.fixture(scope="session")
def ffmpeg_dir() -> str:
    return os.environ.get("SCENESEEK_FFMPEG_DIR", get_settings().clips.ffmpeg_dir)


@pytest.fixture(scope="session")
def binaries(ffmpeg_dir: str) -> tuple[str, str]:
    try:
        ffmpeg = resolve_binary("ffmpeg", ffmpeg_dir)
        ffprobe = resolve_binary("ffprobe", ffmpeg_dir)
    except FileNotFoundError:
        pytest.skip("ffmpeg/ffprobe not available")
    return ffmpeg, ffprobe


@pytest.fixture
def sample_video(tmp_path: Path, binaries: tuple[str, str]) -> Path:
    """10s video with hard cuts at ~3s and ~6s."""
    ffmpeg, _ = binaries
    out = tmp_path / "sample.mp4"
    args = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=3:size=320x240:rate=25",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:duration=3:size=320x240:rate=25",
        "-f",
        "lavfi",
        "-i",
        "smptebars=duration=4:size=320x240:rate=25",
        "-filter_complex",
        "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map",
        "[v]",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        str(out),
    ]
    proc = run_capture(args, timeout=120)
    if proc.returncode != 0:
        pytest.skip(f"ffmpeg sample generation failed: {proc.stderr[:300]}")
    return out
