from __future__ import annotations

from sceneseek.store.vector import frame_point_id, segment_point_id


def test_segment_point_id_is_deterministic() -> None:
    first = segment_point_id("video-a", 3, "v1-abc")
    second = segment_point_id("video-a", 3, "v1-abc")
    assert first == second
    assert first != segment_point_id("video-a", 4, "v1-abc")
    assert first != segment_point_id("video-a", 3, "v1-def")
    assert first != segment_point_id("video-b", 3, "v1-abc")


def test_frame_point_id_distinguishes_timestamp() -> None:
    assert frame_point_id("seg", 1.0, "v1") != frame_point_id("seg", 1.5, "v1")
    assert frame_point_id("seg", 1.0, "v1") == frame_point_id("seg", 1.0, "v1")
