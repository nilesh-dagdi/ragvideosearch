from __future__ import annotations

from pathlib import Path

from sceneseek.config import load_settings
from sceneseek.pipeline.indexing import compute_index_version


def test_index_version_is_stable_and_sensitive(tmp_path: Path) -> None:
    base = load_settings(paths={"data_dir": str(tmp_path)})
    version = compute_index_version(base, caption_prompt_version="caption-v1")

    assert version == compute_index_version(base, caption_prompt_version="caption-v1")
    assert version.startswith("v1-")

    other_prompt = compute_index_version(base, caption_prompt_version="caption-v2")
    assert other_prompt != version

    per_frame = load_settings(
        paths={"data_dir": str(tmp_path)},
        segmentation={"vector_mode": "per_frame"},
    )
    assert compute_index_version(per_frame, caption_prompt_version="caption-v1") != version


def test_index_version_changes_with_model_ids(tmp_path: Path) -> None:
    base = load_settings(paths={"data_dir": str(tmp_path)})
    changed = load_settings(
        paths={"data_dir": str(tmp_path)},
        models={"image_embedder": "other/model"},
    )
    assert compute_index_version(base, caption_prompt_version="c") != compute_index_version(
        changed, caption_prompt_version="c"
    )
