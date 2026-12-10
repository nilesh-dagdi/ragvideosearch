from __future__ import annotations

import pytest
from pydantic import ValidationError

from sceneseek.domain.models import (
    Caption,
    Person,
    Segment,
    VideoMeta,
    caption_text,
)


def test_caption_requires_summary() -> None:
    with pytest.raises(ValidationError):
        Caption(summary="")
    cap = Caption(summary="a boy sits on a bench")
    assert cap.actions == []
    assert cap.people == []


def test_caption_text_includes_emotion_and_tags() -> None:
    cap = Caption(
        summary="A young boy sits alone on a bench",
        actions=["looks down", "wipes a tear"],
        objects=["bench", "tree"],
        scene="park, autumn, daytime",
        people=[
            Person(
                description="young boy",
                emotion="sad",
                body_language="slumped shoulders",
            )
        ],
        mood="melancholic",
        tags=["autumn", "sadness"],
    )
    text = caption_text(cap)
    assert "sad" in text
    assert "slumped shoulders" in text
    assert "autumn" in text
    assert "park" in text
    assert text.startswith("A young boy sits alone on a bench")


def test_caption_text_omits_empty_sections() -> None:
    text = caption_text(Caption(summary="empty street"))
    assert text == "empty street"


def test_segment_rejects_bad_bounds() -> None:
    with pytest.raises(ValidationError):
        Segment(
            segment_id="s",
            video_id="v",
            index=0,
            start_s=5.0,
            end_s=5.0,
        )


def test_segment_requires_sorted_frame_times() -> None:
    with pytest.raises(ValidationError):
        Segment(
            segment_id="s",
            video_id="v",
            index=0,
            start_s=0.0,
            end_s=2.0,
            frame_times_s=[1.0, 0.5],
        )


def test_video_meta_validation() -> None:
    meta = VideoMeta(duration_s=10.0, fps=30.0, width=1920, height=1080, codec="h264")
    assert meta.nb_frames is None
    with pytest.raises(ValidationError):
        VideoMeta(duration_s=0.0, fps=30.0, width=1920, height=1080)
