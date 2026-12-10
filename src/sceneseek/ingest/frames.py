"""Frame sampling with PyAV.

Decodes the video once, sequentially, and captures the frame closest to each
requested (center-weighted) timestamp. Frames are resized and JPEG-encoded for
transfer to the remote model server.
"""

from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import av
from PIL import Image

from sceneseek.domain.errors import FrameExtractionError
from sceneseek.domain.models import Frame, SegmentFrames

SegmentSpec = tuple[int, float, float]  # (index, start_s, end_s)


def center_weighted_times(start_s: float, end_s: float, count: int) -> list[float]:
    """Evenly spaced samples kept off the exact edges of the segment."""
    if count <= 0 or end_s <= start_s:
        return []
    span = end_s - start_s
    return [start_s + (i + 0.5) * span / count for i in range(count)]


def _encode(frame: Any, max_side: int, quality: int) -> bytes:
    image: Image.Image = frame.to_image()
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def _frame_time(frame: Any, stream: Any, fallback_index: int) -> float:
    time = frame.time
    if time is not None:
        return float(time)
    if frame.pts is not None and stream.time_base is not None:
        return float(frame.pts * stream.time_base)
    rate = float(stream.average_rate) if stream.average_rate else 25.0
    return fallback_index / rate


def sample_segment_frames(
    video_path: Path,
    segments: Sequence[SegmentSpec],
    *,
    video_id: str,
    frames_per_segment: int,
    max_image_side: int = 448,
    jpeg_quality: int = 85,
) -> list[SegmentFrames]:
    """Sample and resize frames for each segment.

    Returns results in the same order as ``segments``.
    """
    specs = [spec for spec in segments if spec[2] > spec[1]]
    if not specs:
        return []

    targets: list[tuple[float, int]] = []
    for index, start, end in specs:
        for t in center_weighted_times(start, end, frames_per_segment):
            targets.append((t, index))
    targets.sort(key=lambda item: item[0])

    collected: dict[int, list[Frame]] = {index: [] for index, _, _ in specs}

    try:
        container = av.open(str(video_path))
    except Exception as exc:
        raise FrameExtractionError(f"could not open {video_path.name}: {exc}") from exc

    try:
        stream = container.streams.video[0]
        pointer = 0
        previous_frame: Any = None
        previous_time: float | None = None
        decoded_any = False

        for frame_index, frame in enumerate(container.decode(stream)):
            decoded_any = True
            current_time = _frame_time(frame, stream, frame_index)

            while pointer < len(targets) and current_time >= targets[pointer][0]:
                target_time, seg_index = targets[pointer]
                chosen = frame
                if (
                    previous_frame is not None
                    and previous_time is not None
                    and abs(previous_time - target_time) <= abs(current_time - target_time)
                ):
                    chosen = previous_frame
                encoded = _encode(chosen, max_image_side, jpeg_quality)
                collected[seg_index].append(Frame(timestamp_s=target_time, image_jpeg=encoded))
                pointer += 1

            previous_frame = frame
            previous_time = current_time
            if pointer >= len(targets):
                break

        if not decoded_any:
            raise FrameExtractionError(f"{video_path.name} decoded no video frames")

        # targets beyond the last decoded frame fall back to the final frame
        while pointer < len(targets):
            target_time, seg_index = targets[pointer]
            source = previous_frame
            if source is None:
                raise FrameExtractionError(f"{video_path.name} produced no frame")
            encoded = _encode(source, max_image_side, jpeg_quality)
            collected[seg_index].append(Frame(timestamp_s=target_time, image_jpeg=encoded))
            pointer += 1
    except FrameExtractionError:
        raise
    except Exception as exc:
        raise FrameExtractionError(f"frame extraction failed for {video_path.name}: {exc}") from exc
    finally:
        container.close()

    results: list[SegmentFrames] = []
    for index, start, end in specs:
        frames = tuple(sorted(collected.get(index, []), key=lambda f: f.timestamp_s))
        results.append(
            SegmentFrames(
                video_id=video_id,
                index=index,
                start_s=start,
                end_s=end,
                frames=frames,
            )
        )
    return results
