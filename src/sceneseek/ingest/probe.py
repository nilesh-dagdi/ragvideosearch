"""ffprobe wrapper: read video metadata."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

from sceneseek.domain.errors import ProbeError, UnsupportedMediaError
from sceneseek.domain.models import VideoMeta
from sceneseek.util import resolve_binary, run_capture


def _parse_rate(value: str | None) -> float | None:
    if not value:
        return None
    try:
        rate = float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return None
    return rate if rate > 0 else None


def _as_float(value: object) -> float | None:
    try:
        result = float(str(value))
    except (TypeError, ValueError):
        return None
    return result


def probe_video(path: Path, ffprobe_bin: str | None = None) -> VideoMeta:
    """Probe ``path`` and return validated :class:`VideoMeta`.

    Raises :class:`UnsupportedMediaError` when there is no video stream and
    :class:`ProbeError` when ffprobe fails or output is unparseable.
    """
    binary = resolve_binary("ffprobe", ffprobe_bin)
    args = [
        binary,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = run_capture(args, timeout=60.0)
    if proc.returncode != 0:
        raise ProbeError(f"ffprobe failed for {path.name}: {proc.stderr.strip()}")

    try:
        data: dict[str, Any] = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:  # pragma: no cover - defensive
        raise ProbeError(f"invalid ffprobe JSON for {path.name}: {exc}") from exc

    streams = data.get("streams") or []
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not video_streams:
        raise UnsupportedMediaError(f"{path.name} has no video stream")

    stream = video_streams[0]
    fmt = data.get("format") or {}

    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ProbeError(f"{path.name} has invalid dimensions {width}x{height}")

    fps = _parse_rate(stream.get("avg_frame_rate")) or _parse_rate(stream.get("r_frame_rate"))
    if fps is None:
        raise ProbeError(f"{path.name} has no usable frame rate")

    duration = _as_float(fmt.get("duration")) or _as_float(stream.get("duration"))
    nb_frames_raw = stream.get("nb_frames")
    nb_frames = int(nb_frames_raw) if nb_frames_raw not in (None, "N/A") else None
    if (duration is None or duration <= 0) and nb_frames:
        duration = nb_frames / fps
    if duration is None or duration <= 0:
        raise ProbeError(f"{path.name} has no usable duration")

    try:
        return VideoMeta(
            duration_s=duration,
            fps=fps,
            width=width,
            height=height,
            codec=str(stream.get("codec_name") or ""),
            nb_frames=nb_frames,
            has_audio=any(s.get("codec_type") == "audio" for s in streams),
        )
    except ValueError as exc:
        raise ProbeError(f"invalid video metadata for {path.name}: {exc}") from exc
