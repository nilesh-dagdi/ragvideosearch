"""Deterministic identifiers shared by SQL rows and Qdrant points."""

from __future__ import annotations

import uuid

_NAMESPACE = uuid.NAMESPACE_URL


def segment_id(video_id: str, index: int, index_version: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{video_id}:{index}:{index_version}"))


def frame_id(segment_id: str, frame_ts: float, index_version: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{segment_id}:{frame_ts:.6f}:{index_version}"))


def speech_chunk_id(video_id: str, index: int, speech_version: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{video_id}:speech:{index}:{speech_version}"))
