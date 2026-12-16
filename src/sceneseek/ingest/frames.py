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
import numpy as np
from numpy.typing import NDArray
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


def _visual_signature(image_jpeg: bytes) -> NDArray[np.float64]:
    image = Image.open(BytesIO(image_jpeg)).convert("L").resize((16, 16), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float64) / 255.0


def _visual_difference(left: Frame, right: Frame) -> float:
    try:
        a = _visual_signature(left.image_jpeg)
        b = _visual_signature(right.image_jpeg)
    except OSError:
        return 1.0
    return float(np.mean(np.abs(a - b)))


def _select_diverse_frames(
    frames: Sequence[Frame],
    *,
    target_count: int,
    start_s: float,
    end_s: float,
    min_diff: float,
) -> list[Frame]:
    ordered = sorted(frames, key=lambda frame: frame.timestamp_s)
    if target_count <= 0 or not ordered:
        return []
    if len(ordered) <= target_count:
        return ordered

    span = max(0.0, end_s - start_s)
    minimum_gap = max(0.01, span / max(target_count * 3.0, 1.0))
    selected: list[Frame] = []
    used_times: set[float] = set()

    for slot in range(target_count):
        ideal_time = start_s + (slot + 0.5) * span / target_count
        fallback: Frame | None = None
        chosen: Frame | None = None
        candidates = sorted(
            ordered,
            key=lambda frame: (abs(frame.timestamp_s - ideal_time), frame.timestamp_s),
        )
        for frame in candidates:
            if frame.timestamp_s in used_times:
                continue
            if selected and frame.timestamp_s - selected[-1].timestamp_s < minimum_gap:
                continue
            if fallback is None:
                fallback = frame
            if min_diff <= 0 or not selected or _visual_difference(selected[-1], frame) >= min_diff:
                chosen = frame
                break
        selected_frame = chosen or fallback
        if selected_frame is not None:
            selected.append(selected_frame)
            used_times.add(selected_frame.timestamp_s)

    if len(selected) < target_count:
        for frame in ordered:
            if len(selected) >= target_count:
                break
            if frame.timestamp_s not in used_times:
                selected.append(frame)
                used_times.add(frame.timestamp_s)

    selected.sort(key=lambda frame: frame.timestamp_s)
    return selected[:target_count]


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


def sample_rerank_segment_frames(
    video_path: Path,
    segments: Sequence[SegmentSpec],
    *,
    video_id: str,
    target_frames: int,
    candidate_multiplier: int = 2,
    max_image_side: int = 448,
    jpeg_quality: int = 85,
    min_visual_diff: float = 0.015,
) -> list[SegmentFrames]:
    """Sample diverse, timestamped frames for VLM reranking.

    This samples extra frames, then selects an evenly spread, visually distinct
    subset of ``target_frames`` frames for every segment.
    """
    specs = [spec for spec in segments if spec[2] > spec[1]]
    if not specs or target_frames <= 0:
        return []

    candidate_frames = min(32, max(target_frames, target_frames * candidate_multiplier))
    targets: list[tuple[float, int]] = []
    for index, start, end in specs:
        for timestamp in center_weighted_times(start, end, candidate_frames):
            targets.append((timestamp, index))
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
        raise FrameExtractionError(f"rerank frame extraction failed for {video_path.name}: {exc}") from exc
    finally:
        container.close()

    results: list[SegmentFrames] = []
    for index, start, end in specs:
        selected = _select_diverse_frames(
            collected.get(index, []),
            target_count=target_frames,
            start_s=start,
            end_s=end,
            min_diff=min_visual_diff,
        )
        results.append(
            SegmentFrames(
                video_id=video_id,
                index=index,
                start_s=start,
                end_s=end,
                frames=tuple(selected),
            )
        )
    return results
