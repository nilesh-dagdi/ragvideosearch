from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from sceneseek.config import Settings, load_settings


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    remote_enabled = os.environ.get("SCENESEEK_REMOTE") == "1"
    gpu_enabled = os.environ.get("SCENESEEK_GPU") == "1"
    for item in items:
        if "remote" in item.keywords and not remote_enabled:
            item.add_marker(pytest.mark.skip(reason="remote model server not enabled"))
        if "gpu" in item.keywords and not gpu_enabled:
            item.add_marker(pytest.mark.skip(reason="GPU not enabled"))


@pytest.fixture
def settings(tmp_path: Path) -> Iterator[Settings]:
    s = load_settings(paths={"data_dir": str(tmp_path)})
    s.ensure_dirs()
    yield s
