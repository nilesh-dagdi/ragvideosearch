from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image

from sceneseek.config import Settings
from sceneseek.ingest.frames import sample_segment_frames
from sceneseek.ingest.probe import probe_video
from sceneseek.ingest.scenes import detect_scenes
from sceneseek.ingest.segments import build_segments


def test_probe_metadata(sample_video: Path, binaries: tuple[str, str]) -> None:
    _, ffprobe = binaries
    meta = probe_video(sample_video, ffprobe)
    assert 9.0 <= meta.duration_s <= 11.0
    assert meta.width == 320
    assert meta.height == 240
    assert abs(meta.fps - 25.0) < 0.5
    assert meta.codec


def test_detects_known_cuts(sample_video: Path) -> None:
    spans = detect_scenes(sample_video, duration_s=10.0)
    boundaries = [end for _, end in spans[:-1]]
    assert any(abs(b - 3.0) < 1.0 for b in boundaries), spans
    assert any(abs(b - 6.0) < 1.0 for b in boundaries), spans


def test_end_to_end_ingest(sample_video: Path, settings: Settings) -> None:
    cfg = settings.segmentation
    spans = build_segments(detect_scenes(sample_video, duration_s=10.0), 10.0, cfg)
    specs = [(i, start, end) for i, (start, end) in enumerate(spans)]
    sampled = sample_segment_frames(
        sample_video,
        specs,
        video_id="vid-test",
        frames_per_segment=cfg.frames_per_segment,
        max_image_side=448,
    )

    assert len(sampled) == len(specs)
    for seg in sampled:
        assert seg.video_id == "vid-test"
        assert len(seg.frames) == cfg.frames_per_segment
        for frame in seg.frames:
            assert frame.image_jpeg
            with Image.open(BytesIO(frame.image_jpeg)) as image:
                assert image.format == "JPEG"
                assert max(image.size) <= 448
