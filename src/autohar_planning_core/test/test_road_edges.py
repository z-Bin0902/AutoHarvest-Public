"""Road/bank outer-pass regressions on small observed semantic maps."""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_planning_core import CFG, VG, field, pc


POSE = (0., 0., 0.)


def edge_field(surface=pc.ROAD, side=1, strip=0., boundary=-2.):
    g = field(lambda X, Y: side * Y >= boundary + strip,
              bounds=(-8., -12., 36., 18.))
    iy, ix = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    x = (ix + g.k0[0] + .5) * g.cell
    y = (iy + g.k0[1] + .5) * g.cell
    outside = side * y < boundary
    if surface == 'mixed':
        g.cls[outside & (x < 12.)] = pc.BLOCKED
        g.cls[outside & (x >= 12.)] = pc.ROAD
    else:
        g.cls[outside] = surface
    g.refresh()
    cfg = copy.deepcopy(CFG)
    cfg['mission']['crop_side'] = side
    return g, cfg, pc.Geometry(VG), x, y


@pytest.mark.parametrize('surface', [pc.ROAD, pc.BLOCKED, 'mixed'])
@pytest.mark.parametrize('side', [1, -1])
@pytest.mark.parametrize('strip', [0., 1.])
def test_outer_pass_follows_road_or_bank_across_a_harvested_strip(
        surface, side, strip):
    g, cfg, geom, _, _ = edge_field(surface, side, strip)
    edge, _ = pc.detect_edge(g, POSE, cfg, geom, survey=True)
    assert edge is not None
    assert edge.get('outer_bank') is True
    assert edge['side'] == side
    # The existing 4 x 0.25 m window accepts 75% support; on the mirrored
    # side its nearest qualifying candidate is 0.375 m from the true edge.
    assert abs(edge['a'] - side * -2.) <= .5
    assert abs(edge['b']) < .02
    assert edge['x_hi'] - edge['x_lo'] >= 20.


@pytest.mark.parametrize('surface', [pc.ROAD, pc.BLOCKED, 'mixed'])
@pytest.mark.parametrize('side', [1, -1])
def test_later_pass_still_follows_the_standing_crop(surface, side):
    g, cfg, geom, _, _ = edge_field(surface, side, strip=1.)
    edge, _ = pc.detect_edge(g, POSE, cfg, geom, survey=False)
    assert edge is not None
    assert not edge.get('outer_bank', False)
    assert abs(edge['a'] - side * -1.) <= g.cell


@pytest.mark.parametrize('surface', [pc.UNKNOWN, pc.CONFLICT, pc.NEVER])
def test_unknown_ground_cannot_supply_a_physical_outer_edge(surface):
    g, cfg, geom, _, _ = edge_field(surface)
    edge, _ = pc.detect_edge(g, POSE, cfg, geom, survey=True)
    assert edge is None


@pytest.mark.parametrize('front_surface', [pc.ROAD, pc.BLOCKED])
@pytest.mark.parametrize('side', [1, -1])
def test_outer_corner_at_road_or_bank_keeps_full_footprint_clearance(
        front_surface, side):
    g, cfg, geom, x, _ = edge_field(pc.ROAD, side)
    g.cls[x >= 16.] = front_surface
    g.refresh()
    edge, _ = pc.detect_edge(g, POSE, cfg, geom, survey=True)
    assert edge is not None and edge.get('outer_bank')
    front = pc.detect_front(g, POSE, edge, geom, cfg)
    assert not front['assumed']
    assert front['hard_end']
    assert abs(front['f0'][0] - 16.) <= .5
    planner = pc.Planner(cfg, geom)
    planner._grid = g
    lateral = planner._entry_lateral(edge, front)
    outer = (-min(geom.body[2], geom.header[2]) if side > 0
             else max(geom.body[3], geom.header[3]))
    assert lateral >= outer + planner.clearance + g.cell - 1e-9


def test_road_front_does_not_change_later_crop_edge_corner_behavior():
    g, cfg, geom, x, _ = edge_field(pc.ROAD)
    g.cls[x >= 16.] = pc.ROAD
    g.refresh()
    edge, _ = pc.detect_edge(g, POSE, cfg, geom, survey=False)
    front = pc.detect_front(g, POSE, edge, geom, cfg)
    assert not front['assumed']
    assert not front['hard_end']


@pytest.mark.parametrize('side', [1, -1])
def test_road_following_path_keeps_body_and_header_inside_the_field(side):
    g, cfg, geom, _, _ = edge_field(pc.ROAD, side, boundary=-3.)
    edge, _ = pc.detect_edge(g, POSE, cfg, geom, survey=True)
    assert edge is not None and edge.get('outer_bank')
    planner = pc.Planner(cfg, geom)
    planner._grid = g
    planner._update_hard(g, POSE)
    path, _ = planner._edge_path(POSE, edge)
    assert path[0]['xy'][-1, 0] > 10.
    poses = np.column_stack([path[0]['xy'], path[0]['yaw']])
    _, footprint_y = pc.place(poses, geom.keepout_pts)
    assert (side * footprint_y >= -3. - 1e-9).all()
    assert (side * footprint_y[-1] + 3.).min() >= planner.clearance


def test_road_remains_passable_and_a_blocked_obstacle_still_stops_the_path():
    g, cfg, geom, x, _ = edge_field(pc.ROAD, boundary=-3.)
    edge, _ = pc.detect_edge(g, POSE, cfg, geom, survey=True)
    assert edge is not None and edge.get('outer_bank')
    # A physical obstacle blocks both field and road; the original hard keep-out
    # must still reject it even though ROAD supplies the outer-pass reference.
    g.cls[(x >= 12.) & (x < 13.)] = pc.BLOCKED
    g.refresh()
    planner = pc.Planner(cfg, geom)
    planner._grid = g
    planner._update_hard(g, POSE)
    assert not planner.hard.masks(np.array([0.]), np.array([-6.]))[1][0]
    path, _ = planner._edge_path(POSE, edge)
    poses = np.column_stack([path[0]['xy'], path[0]['yaw']])
    assert not planner.hard.hits(poses, geom.keepout_pts).any()
    assert path[0]['stop_at_end']
    assert path[0]['boundary']['stop_at'] is not None
    assert path[0]['xy'][-1, 0] + geom.header_front < 12.
