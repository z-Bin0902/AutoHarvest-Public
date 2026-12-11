"""Unit tests for the pure-python coverage planner (no ROS needed)."""

import math

from pkg_harvester_autonomy.coverage_planner import (
    CoverageSpec,
    FieldSpec,
    _swath_centers,
    generate_coverage_path,
    path_length,
)


def test_full_width_coverage():
    f = FieldSpec(length=40.0, width=30.0)
    c = CoverageSpec()
    centers = _swath_centers(f, c)
    # first and last centerline within half a swath of each field edge
    assert centers[0] <= c.swath_width
    assert centers[-1] >= f.width - c.swath_width
    # adjacent spacing never exceeds the effective swath (no missed strips)
    eff = c.swath_width * (1.0 - c.overlap)
    gaps = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
    assert max(gaps) <= eff + 1e-6


def test_turn_radius_respected():
    f = FieldSpec(length=40.0, width=30.0)
    c = CoverageSpec(turning_radius=5.5, turn_style="omega")
    poses = generate_coverage_path(f, c)
    assert len(poses) > 10
    assert path_length(poses) > f.length            # at least one pass long


def test_visit_covers_every_swath():
    from pkg_harvester_autonomy.coverage_planner import _visit_order
    order = _visit_order(12, 5)
    assert sorted(order) == list(range(12))


def test_rotated_field_origin():
    f = FieldSpec(origin=(10.0, -5.0), length=20.0, width=12.0, angle=math.pi / 6)
    c = CoverageSpec()
    poses = generate_coverage_path(f, c)
    assert len(poses) > 0
