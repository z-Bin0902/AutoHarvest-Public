"""The C++ hot loops (planning_native.cpp via native.py) give the Python reference's results bit for bit."""
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))   # sibling test helpers
from autohar_planning_core import native
from autohar_planning_core import planning_core as pc
from autohar_planning_core.harvest_grid import HarvestGrid
from test_planning_core import CFG, VG

pytestmark = pytest.mark.skipif(native.lib is None and shutil.which('g++') is None, reason='no C++ compiler')
GEOM = pc.Geometry(VG)


def both(fn):
    """fn() with the C++ library, then with the Python reference."""
    lib = native.lib
    try:
        a = fn()
        native.lib = None
        b = fn()
    finally:
        native.lib = lib
    return a, b


def world(cls=HarvestGrid, seed=0):
    """Rice field with harvested strips, banks, unknown specks and random sweep/passage/regularization history."""
    rng = np.random.default_rng(seed)
    g = cls((-30., -30., 30., 30.))
    yy, xx = np.indices(g.shape)
    X, Y = (xx+g.k0[0]+.5)*g.cell, (yy+g.k0[1]+.5)*g.cell
    g.cls[:] = pc.RICE
    g.cls[(abs(Y) < 6.) | (abs(X-8.) < 3.)] = pc.HARVESTED
    g.cls[(Y < -20.) | (X > 22.) | (rng.random(g.shape) < .002)] = pc.BLOCKED
    g.cls[rng.random(g.shape) < .01] = pc.UNKNOWN
    g.cls[rng.random(g.shape) < .005] = pc.NEVER
    g.t_obs[:] = rng.uniform(0., 10., g.shape)
    g.t_sweep[:] = np.where(rng.random(g.shape) < .3, rng.uniform(0., 12., g.shape), -1e9)
    g.t_trav[:] = np.where(rng.random(g.shape) < .3, rng.uniform(0., 12., g.shape), -1e9)
    g.reg[:] = rng.choice([pc.RICE, pc.HARVESTED, pc.BLOCKED], g.shape)
    g.t_reg[:] = np.where(rng.random(g.shape) < .5, rng.uniform(0., 14., g.shape), -2e9)
    if hasattr(g, 'harvested'):
        g.harvested[:] = rng.random(g.shape) < .2
    g.refresh()
    return g, rng


def test_native_library_is_loaded_where_a_compiler_exists():
    assert native.lib is not None, native.status


@pytest.mark.parametrize('cls', [pc.PlanningGrid, HarvestGrid])
def test_class_lookup(cls):
    g, rng = world(cls)
    for use_reg in (False, True):
        g.use_reg = use_reg
        iy, ix = rng.integers(0, g.shape[0], 5000), rng.integers(0, g.shape[1], 5000)
        a, b = both(lambda: g.effective(iy, ix))
        assert np.array_equal(a, b)
        x, y = rng.uniform(-35., 35., (2, 70, 70))          # some points outside the grid
        a, b = both(lambda: g.classes_at(x, y))
        assert a.shape == b.shape and np.array_equal(a, b)


def test_keepout_hits_and_clearance():
    g, rng = world()
    hard = pc.HardBoundary(g, 0., 0., 30., pc.boundary_clearance(CFG, GEOM))
    poses = np.column_stack([rng.uniform(-25., 25., 2000), rng.uniform(-25., 25., 2000), rng.uniform(-4., 4., 2000)])
    s = rng.uniform(0., 3., 2000)
    for args in ((), (3, s, 1.5), (0, s, 1.)):
        a, b = both(lambda: hard.hits(poses, GEOM.keepout_pts, *args))
        assert np.array_equal(a, b) and 0 < a.sum() < len(a)
    a, b = both(lambda: [hard.clearance_at(poses[i:i+40], GEOM.keepout_pts) for i in range(0, 2000, 40)])
    assert a == b


def test_reeds_shepp_sampling():
    rng = np.random.default_rng(4)
    for _ in range(100):
        s = (rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-math.pi, math.pi))
        t = (rng.uniform(-15, 15), rng.uniform(-15, 15), rng.uniform(-math.pi, math.pi))
        for segs in pc.reeds_shepp(s, t, 4.)[:3]:
            a, b = both(lambda: pc.sample_segments(segs, s, 4.))
            assert len(a) == len(b)
            for p, q in zip(a, b):
                assert p['gear'] == q['gear'] and np.array_equal(p['xy'], q['xy']) and np.array_equal(p['yaw'], q['yaw'])


def test_footprint_on_ground():
    g, rng = world()
    blocked = 0
    for _ in range(60):
        x0, y0, h0 = rng.uniform(-10., 10.), rng.uniform(-8., 8.), rng.uniform(-3.2, 3.2)
        k, s = rng.uniform(-.25, .25), -np.linspace(0., rng.uniform(1., 8.), 25)
        th = h0+k*s
        ds = np.r_[0., np.diff(s)]
        xy = np.column_stack([x0+np.cumsum(ds*np.cos(th)), y0+np.cumsum(ds*np.sin(th))])
        extra = rng.integers(0, g.shape[0]*g.shape[1], 300)
        for rects in (GEOM.ground_rects, GEOM.header_rects):
            for req in ('harvested', 'driven', 'observed', 'open', 'measured_edge'):
                for kw in ({}, dict(extra=extra), dict(centres_only=True)):
                    a, b = both(lambda: pc.footprint_on_ground(g, rects, xy, th, req, **kw))
                    assert a == b, (req, kw)
                    blocked += not a
    assert blocked                                           # the comparison covered blocked runs too


def test_corner_search():
    # the bank corner of test_field_mission: banks south (y < -2.5) and east (x > 6), the south pass cut
    g = HarvestGrid((-30., -8., 12., 25.))
    yy, xx = np.indices(g.shape)
    X, Y = (xx+g.k0[0]+.5)*g.cell, (yy+g.k0[1]+.5)*g.cell
    g.cls[:] = pc.RICE
    g.cls[(X < 2.+GEOM.cutter_x) & (Y > -2.5) & (Y < 1.55)] = pc.HARVESTED
    g.cls[(Y < -2.5) | (X > 6.)] = pc.BLOCKED
    g.t_obs[:] = 100.
    g.refresh()
    pose = (2., 0., 0.)
    hard = pc.HardBoundary(g, pose[0], pose[1], 30., pc.boundary_clearance(CFG, GEOM))
    lat = 1.6+pc.boundary_clearance(CFG, GEOM)+g.cell
    goal = dict(o=(6., -2.5), h=math.pi/2, m=(-1., 0.), lat=(lat, lat+1.2), along=(-2., 15.))
    a, b = both(lambda: pc.corner_search(g, GEOM, CFG, pose, goal, hard))
    assert a[0] is not None and len(a[0]) == len(b[0])
    for p, q in zip(a[0], b[0]):
        assert p['gear'] == q['gear'] and np.array_equal(p['xy'], q['xy']) and np.array_equal(p['yaw'], q['yaw'])
    drop = lambda info: {k: v for k, v in info.items() if k != 'seconds'}
    assert drop(a[1]) == drop(b[1])
    # time slices on the C++ search: the same turn
    steps = pc.corner_search_steps(g, GEOM, CFG, pose, goal, hard, slice_s=0.)
    sliced = next(r for r in steps if r is not None)
    assert drop(sliced[1]) == drop(a[1]) and all(np.array_equal(p['xy'], q['xy']) for p, q in zip(sliced[0], a[0]))


@pytest.mark.parametrize('seed', [0, 17, 1117])
def test_line_scoring_matches_reference_at_band_edges(seed):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(301, 4))[:, ::2]  # non-contiguous inputs
    points[:6] = [[0, .2], [0, -.2], [0, np.nextafter(.2, np.inf)],
                  [0, np.nextafter(.2, 0)], [0, np.nextafter(-.2, -np.inf)], [0, 0]]
    origins = np.vstack([np.zeros((2, 2)), rng.normal(size=(19, 2))])
    normals = np.vstack([[[0., 1.], [0., 1.]], rng.normal(size=(19, 2))])
    for band in (0., .2, 1.):
        expected = (np.abs(np.einsum('hk,hnk->hn', normals, points[None]-origins[:, None])) <= band).sum(1)
        actual = native.line_inliers(origins, normals, points, band)
        np.testing.assert_array_equal(actual, expected)
        assert np.argmax(actual) == np.argmax(expected)
    np.testing.assert_array_equal(native.line_inliers(origins, normals, points[:0], .2), np.zeros(len(origins), int))
    assert native.line_inliers(origins[:0], normals[:0], points, .2).shape == (0,)


@pytest.mark.parametrize('count,dtype', [(120, np.float64), (6101, np.float64), (120, np.float32)])
def test_full_line_fit_matches_reference(count, dtype):
    from autohar_planning_core import map_regularize as mr
    rng = np.random.default_rng(1117)
    x = np.linspace(-20., 20., count)
    points = np.column_stack([x, .3*x + rng.normal(0, .03, count)]).astype(dtype)
    a, b = both(lambda: mr.fit_lines(points, .2, 3., 30, 3, 1., .25, seed=7))
    assert len(a) == len(b) and a
    for left, right in zip(a, b):
        assert left.keys() == right.keys()
        for key in left:
            np.testing.assert_array_equal(left[key], right[key])
    assert mr.fit_lines(points[:0], .2, 3., 30, 3, 1., .25) == []


def test_regularization_layers_match_reference():
    from autohar_planning_core import map_regularize as mr
    rng = np.random.default_rng(8)
    labels = np.full((180, 200), pc.RICE, np.uint8)
    for y, x in enumerate(90 + rng.integers(-3, 4, 180)):
        labels[y, x:] = pc.HARVESTED
    labels[20:150, 170:172] = pc.BLOCKED
    labels[30:33, 35:38] = pc.UNKNOWN
    executed = np.zeros(labels.shape, bool)
    executed[70:75, :100] = True
    confidence = np.full(labels.shape, .95, np.float32)
    a, b = both(lambda: mr.regularize(labels, confidence, executed, (0., 0.), .25))
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert a[2] == b[2]
