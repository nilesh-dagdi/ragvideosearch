from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from sceneseek.api.main import declared_content_too_large
from sceneseek.worker.tasks import resolve_index_timeout

CAP_BYTES = 2048 * 1024 * 1024


def _index(**overrides: Any) -> Any:
    values: dict[str, Any] = {
        "timeout_s": 0.0,
        "timeout_factor": 3.0,
        "timeout_grace_s": 900.0,
        "min_timeout_s": 1800.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_explicit_timeout_wins_over_duration() -> None:
    assert resolve_index_timeout(_index(timeout_s=1800.0), 10_000.0) == 1800.0


def test_auto_timeout_keeps_minimum_for_short_clip() -> None:
    assert resolve_index_timeout(_index(), 300.0) == 1800.0


def test_auto_timeout_scales_for_feature_movie() -> None:
    assert resolve_index_timeout(_index(), 9752.96) == pytest.approx(30_158.88)


def test_content_length_guard_allows_missing_or_small_values() -> None:
    assert not declared_content_too_large(None, CAP_BYTES)
    assert not declared_content_too_large("", CAP_BYTES)
    assert not declared_content_too_large("not-a-number", CAP_BYTES)
    assert not declared_content_too_large(str(CAP_BYTES), CAP_BYTES)


def test_content_length_guard_allows_multipart_overhead() -> None:
    assert not declared_content_too_large(str(CAP_BYTES + 512 * 1024), CAP_BYTES)


def test_content_length_guard_rejects_oversized_body() -> None:
    assert declared_content_too_large(str(3 * 1024**3), CAP_BYTES)
    assert declared_content_too_large(str(CAP_BYTES + 2 * 1024 * 1024), CAP_BYTES)
