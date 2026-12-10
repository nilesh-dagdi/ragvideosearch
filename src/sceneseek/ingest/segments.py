"""Pure segment building: clamp, cover, merge-short, split-long.

All functions are deterministic and side-effect free so they can be property
tested.
"""

from __future__ import annotations

from collections.abc import Sequence

from sceneseek.config import SegmentationConfig
from sceneseek.ids import segment_id as _segment_id

Span = tuple[float, float]

_EPS = 1e-6


def _clamp_and_sort(scenes: Sequence[Span], duration_s: float) -> list[Span]:
    clamped: list[Span] = []
    for start, end in scenes:
        s = max(0.0, min(float(start), duration_s))
        e = max(0.0, min(float(end), duration_s))
        if e - s > _EPS:
            clamped.append((s, e))
    clamped.sort()
    # remove overlaps deterministically
    result: list[Span] = []
    for s, e in clamped:
        if result and s < result[-1][1]:
            s = result[-1][1]
        if e - s > _EPS:
            result.append((s, e))
    return result


def _ensure_coverage(spans: list[Span], duration_s: float) -> list[Span]:
    if not spans:
        return [(0.0, duration_s)]
    covered: list[Span] = []
    for s, e in spans:
        if covered and s > covered[-1][1] + _EPS:
            covered[-1] = (covered[-1][0], s)
        covered.append((s, e))
    if covered[0][0] > _EPS:
        covered[0] = (0.0, covered[0][1])
    if covered[-1][1] < duration_s - _EPS:
        covered[-1] = (covered[-1][0], duration_s)
    return covered


def _merge_short(spans: list[Span], min_segment_s: float) -> list[Span]:
    result = list(spans)
    changed = True
    while changed and len(result) > 1:
        changed = False
        for i, (start, end) in enumerate(result):
            if (end - start) < min_segment_s:
                if i > 0:
                    prev_start, _ = result[i - 1]
                    result[i - 1] = (prev_start, end)
                    del result[i]
                else:
                    next_end = result[1][1]
                    result[0] = (start, next_end)
                    del result[1]
                changed = True
                break
    return result


def _split_long(span: Span, cfg: SegmentationConfig) -> list[Span]:
    start, end = span
    if (end - start) <= cfg.max_segment_s:
        return [span]

    window = min(cfg.window_s, cfg.max_segment_s)
    overlap = min(cfg.overlap_s, window * 0.9)
    step = max(window - overlap, _EPS)

    windows: list[Span] = []
    pos = start
    while pos < end - _EPS:
        win_end = min(pos + window, end)
        windows.append((pos, win_end))
        if win_end >= end - _EPS:
            break
        pos += step

    if len(windows) >= 2 and (windows[-1][1] - windows[-1][0]) < cfg.min_segment_s:
        prev_start, _ = windows[-2]
        windows[-2] = (prev_start, windows[-1][1])
        windows.pop()
    return windows


def build_segments(
    scenes: Sequence[Span], duration_s: float, cfg: SegmentationConfig
) -> list[Span]:
    """Build final segment spans from raw scene spans.

    Guarantees (given duration_s > 0): spans are sorted, non-overlapping except
    for intentional overlap inside split long scenes, lie within
    ``[0, duration_s]``, satisfy ``start < end``, and cover the whole timeline.
    """
    if duration_s <= 0:
        return []

    clamped = _clamp_and_sort(scenes, duration_s)
    covered = _ensure_coverage(clamped, duration_s)
    merged = _merge_short(covered, cfg.min_segment_s)

    segments: list[Span] = []
    for span in merged:
        segments.extend(_split_long(span, cfg))

    # final safety: clamp, sort, drop empties
    final: list[Span] = []
    for s, e in segments:
        s = max(0.0, min(s, duration_s))
        e = max(0.0, min(e, duration_s))
        if e - s > _EPS:
            final.append((s, e))
    final.sort()
    return final


def segment_id(video_id: str, index: int, index_version: str) -> str:
    """Deterministic point id for idempotent indexing."""
    return _segment_id(video_id, index, index_version)
