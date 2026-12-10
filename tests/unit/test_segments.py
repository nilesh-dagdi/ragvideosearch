from __future__ import annotations

import itertools

import pytest
from hypothesis import HealthCheck, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from sceneseek.config import SegmentationConfig
from sceneseek.ingest.segments import build_segments, segment_id

DEFAULT = SegmentationConfig()


def test_no_scenes_covers_timeline() -> None:
    assert build_segments([], 4.0, DEFAULT) == [(0.0, 4.0)]


def test_merges_short_scene_into_neighbor() -> None:
    spans = build_segments([(0.0, 1.0), (1.0, 5.0)], 5.0, DEFAULT)
    assert spans == [(0.0, 5.0)]


def test_splits_long_scene_with_overlap() -> None:
    spans = build_segments([(0.0, 20.0)], 20.0, DEFAULT)
    assert len(spans) >= 3
    for start, end in spans:
        assert end - start <= DEFAULT.max_segment_s + 1e-6
        assert start < end
    assert spans[0][0] == pytest.approx(0.0)
    assert spans[-1][1] == pytest.approx(20.0)
    # consecutive windows overlap
    for (_, prev_end), (next_start, _) in itertools.pairwise(spans):
        assert next_start < prev_end


def test_fills_gaps_and_extends_bounds() -> None:
    spans = build_segments([(2.0, 5.0), (6.0, 8.0)], 10.0, DEFAULT)
    assert spans[0][0] == pytest.approx(0.0)
    assert spans[-1][1] == pytest.approx(10.0)
    for (_, prev_end), (next_start, _) in itertools.pairwise(spans):
        assert next_start <= prev_end + 1e-6


def test_segment_id_deterministic() -> None:
    a = segment_id("vid", 3, "v1-abc")
    b = segment_id("vid", 3, "v1-abc")
    c = segment_id("vid", 4, "v1-abc")
    assert a == b
    assert a != c


@hyp_settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    scenes=st.lists(
        st.tuples(
            st.floats(min_value=0, max_value=60, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0, max_value=60, allow_nan=False, allow_infinity=False),
        ),
        max_size=25,
    ),
    duration=st.floats(min_value=0.5, max_value=60, allow_nan=False, allow_infinity=False),
)
def test_segment_invariants(scenes: list[tuple[float, float]], duration: float) -> None:
    cfg = DEFAULT
    spans = build_segments(scenes, duration, cfg)

    assert spans, "segments must not be empty for positive duration"
    for start, end in spans:
        assert 0.0 <= start < end <= duration + 1e-6
    assert spans == sorted(spans)
    assert spans[0][0] == pytest.approx(0.0, abs=1e-6)
    assert spans[-1][1] == pytest.approx(duration, abs=1e-6)
    for (_, prev_end), (next_start, _) in itertools.pairwise(spans):
        assert next_start <= prev_end + 1e-6, "segments must cover without gaps"


@hyp_settings(max_examples=50, deadline=None)
@given(
    scenes=st.lists(
        st.tuples(
            st.floats(min_value=0, max_value=60, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0, max_value=60, allow_nan=False, allow_infinity=False),
        ),
        max_size=10,
    ),
    duration=st.floats(min_value=1, max_value=60, allow_nan=False, allow_infinity=False),
)
def test_segment_building_is_deterministic(
    scenes: list[tuple[float, float]], duration: float
) -> None:
    assert build_segments(scenes, duration, DEFAULT) == build_segments(scenes, duration, DEFAULT)
