"""Scene detection via PySceneDetect's AdaptiveDetector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from scenedetect import AdaptiveDetector, SceneManager, open_video

from sceneseek.domain.errors import SceneDetectionError


def detect_scenes(
    path: Path,
    *,
    min_scene_len: int = 15,
    adaptive_threshold: float = 3.0,
    downscale: int | None = None,
    duration_s: float | None = None,
) -> list[tuple[float, float]]:
    """Return scene spans in seconds covering the whole timeline.

    Detection runs on a downscaled stream for speed. If no cuts are found, a
    single span covering the video is returned.
    """
    try:
        video = open_video(str(path))
    except Exception as exc:
        raise SceneDetectionError(f"could not open video {path.name}: {exc}") from exc

    manager = SceneManager()
    if downscale is not None:
        manager.downscale = downscale
    else:
        manager.auto_downscale = True
    manager.add_detector(
        AdaptiveDetector(adaptive_threshold=adaptive_threshold, min_scene_len=min_scene_len)
    )

    try:
        manager.detect_scenes(video, show_progress=False)
        scene_list = manager.get_scene_list()
        video_duration = float(cast(Any, video).duration.seconds)
    except Exception as exc:
        raise SceneDetectionError(f"scene detection failed for {path.name}: {exc}") from exc
    finally:
        video.close()

    spans = [(float(start.seconds), float(end.seconds)) for start, end in scene_list]
    spans = [(s, e) for s, e in spans if e > s]
    if not spans:
        total = duration_s if duration_s is not None else video_duration
        return [(0.0, total)]
    return spans
