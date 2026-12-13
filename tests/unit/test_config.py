from __future__ import annotations

from pathlib import Path

import pytest

from sceneseek.config import LimitsConfig, Settings, load_settings


def test_loads_yaml_defaults() -> None:
    settings = Settings()
    assert "siglip2" in settings.models.image_embedder
    assert settings.models.text_embedder == "BAAI/bge-m3"
    assert settings.embed_server.batch_size == 16
    assert settings.vlm.num_ctx == 8192
    assert settings.search.rerank is True


def test_large_video_defaults() -> None:
    settings = Settings()
    assert settings.limits.max_upload_mb == 20480
    assert settings.index.timeout_s == 0.0
    assert settings.index.timeout_factor == 3.0
    assert settings.index.min_timeout_s == 1800.0


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCENESEEK_VLM__MODEL", "qwen-test:9b")
    monkeypatch.setenv("SCENESEEK_SEARCH__RERANK", "false")
    settings = Settings()
    assert settings.vlm.model == "qwen-test:9b"
    assert settings.search.rerank is False


def test_allowed_ext_normalized() -> None:
    limits = LimitsConfig(allowed_ext=["MP4", ".mov"])
    assert limits.allowed_ext == [".mp4", ".mov"]


def test_data_paths_resolve(tmp_path: Path) -> None:
    settings = load_settings(paths={"data_dir": str(tmp_path)})
    assert settings.data_dir == tmp_path.resolve()
    assert settings.videos_dir == tmp_path.resolve() / "videos"
    settings.ensure_dirs()
    assert settings.videos_dir.is_dir()


def test_invalid_segment_bounds() -> None:
    with pytest.raises(ValueError):
        load_settings(segmentation={"min_segment_s": 10.0, "max_segment_s": 5.0})


def test_overlap_must_be_less_than_window() -> None:
    with pytest.raises(ValueError):
        load_settings(segmentation={"window_s": 5.0, "overlap_s": 5.0})
