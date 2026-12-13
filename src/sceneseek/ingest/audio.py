"""Audio extraction for ASR: ffmpeg -> 16 kHz mono PCM16 WAV."""

from __future__ import annotations

import hashlib
from pathlib import Path

from sceneseek.domain.errors import AsrError
from sceneseek.util import resolve_binary, run_capture


def audio_hash(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def extract_audio_wav(
    video_path: Path,
    out_path: Path,
    *,
    ffmpeg_dir: str | None = None,
    sample_rate: int = 16000,
    timeout_s: float = 600.0,
) -> Path:
    """Extract a 16 kHz mono PCM16 WAV from ``video_path``.

    Returns the output path. Raises :class:`AsrError` when ffmpeg has no audio
    stream to copy or the command fails.
    """
    ffmpeg = resolve_binary("ffmpeg", ffmpeg_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    args = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(out_path),
    ]
    try:
        proc = run_capture(args, timeout=timeout_s)
    except OSError as exc:
        raise AsrError(f"ffmpeg audio extraction failed: {exc}") from exc
    if proc.returncode != 0 or not out_path.is_file():
        detail = (proc.stderr or "").strip()[:200]
        raise AsrError(f"no audio extracted from {video_path.name}: {detail or proc.returncode}")
    return out_path


def read_wav_bytes(path: Path) -> bytes:
    data = path.read_bytes()
    if len(data) < 44:
        raise AsrError("extracted WAV is empty or truncated")
    return data
