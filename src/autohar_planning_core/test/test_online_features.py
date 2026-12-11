"""LiDAR height consistency, speed profile, plan lease and narrow-headland opening passes."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))   # sibling test helpers
from autohar_planning_core import planning_core as pc
from autohar_planning_core.walking import WalkingCore
from test_planning_core import CFG, VG, field


def test_height_factor_per_class():
    sem = np.array([0, 0, 2, 2, 1, 1, 3, 3, 3])
    h = np.array([1.0, .3, .2, 1.0, .5, 1.6, 0., .5, 2.])
    f = pc.height_factor(sem, h, CFG['planning']['height_consistency'])
    assert f[0] == pytest.approx(1.1) and f[1] == pytest.approx(.5)          # standing rice / rice label on the ground
    assert f[2] == pytest.approx(1.1) and f[3] == pytest.approx(.5)          # stubble / "harvested" at canopy height
    assert f[4] == pytest.approx(1.1) and f[5] == pytest.approx(.6)          # raised road / implausibly high road
    assert (f[6:] >= 1.).all() and f[7] == pytest.approx(1.1)               # impassable is never down-weighted


def rows(sem, z, conf=.9):
    n = len(sem)
    a = np.zeros(n, dtype=[('kx', '<i4'), ('ky', '<i4'), ('semantic', '<u2'), ('confidence', '<f4'), ('flags', '<u2'),
                           ('active', 'u1'), ('layer', 'u1'), ('z', '<f4'), ('observed_s', '<f4')])
    a['kx'] = np.arange(n)
    a['semantic'], a['z'], a['confidence'], a['active'], a['layer'] = sem, z, conf, 1, 1
    return a


def test_apply_delta_scales_confidence_unless_on_road():
    g = pc.PlanningGrid((0, 0, 10, 10))
    g.height_cfg = CFG['planning']['height_consistency']
    g.apply_delta(rows([0, 0], [10.0, 9.3]), 0., ground_z=9.)                 # rice at 1.0 m / 0.3 m
    iy, ix = -g.k0[1], -g.k0[0]
    assert g.conf[iy, ix] == pytest.approx(.99) and g.conf[iy, ix + 1] == pytest.approx(.45)
    g.ground_is_road = True                                                     # heights not field-relative
    g.apply_delta(rows([0, 0], [10.0, 9.3]), 1., ground_z=9.)
    assert g.conf[iy, ix + 1] == pytest.approx(.9)


def test_speed_profile_curvature_stop_and_restart():
    C = dict(CFG['control'], lateral_accel_max=.35)
    th = np.linspace(0, math.pi / 2, 80)
    arc = pc.segment(np.column_stack([3 * np.sin(th), 3 * (1 - np.cos(th))]), th, 1, True, 1.5, 'T')
    back = pc.segment(np.column_stack([np.linspace(3, 3, 30), np.linspace(3, 0, 30)]), np.full(30, math.pi / 2), -1, False, .5, 'R')
    path = pc.speed_profile([arc, back], C)
    v = path[0]['v_profile']
    assert v[len(v) // 2] == pytest.approx(math.sqrt(.35 * 3), rel=.03)       # R = 3 m lateral acceleration limit
    assert v[-1] == 0.                                                          # stop before the gear change
    assert 0. < path[1]['v_profile'][0] <= C.get('profile_start_speed', .2)   # pull away again at creep speed
    d = np.diff(path[0]['s'])
    assert np.all(v[:-1] <= np.sqrt(v[1:] ** 2 + 2 * C['decel'] * d) + 1e-9)    # deceleration limit honoured
    assert path[1]['t_profile'][-1] > path[0]['t_profile'][-1] > 0


def test_stale_plan_keeps_tracking_while_slowing_down():
    core = WalkingCore(CFG, VG, (-30, -30, 30, 30))
    th = np.linspace(0, 1., 200)
    sg = pc.segment(np.column_stack([6 * np.sin(th), 6 * (1 - np.cos(th))]), th, 1, True, .8, 'EDGE')
    plan = dict(path=[sg], maneuver=None)
    core.controller.v = .8
    pose = (0., 0., 0.)
    fresh = core.control_step(0., pose, .8, plan, plan_age=.1)
    stale = [core.control_step(.1 * (i + 1), pose, .8, plan, plan_age=1.) for i in range(5)]
    assert fresh['lease'] == 'fresh' and all(c['lease'] == 'stale_slowdown' for c in stale)
    speeds = [c['v'] for c in stale]
    assert all(b < a for a, b in zip(speeds, speeds[1:]))                       # decelerating, not dropping to zero
    assert speeds[0] == pytest.approx(fresh['v'] - CFG['control']['decel'] * .1, abs=.01)   # one decel step per tick
    assert all(c['w'] > 0 for c in stale)                                       # still steering along the curve


def test_opening_pass_is_one_swath_into_the_crop_and_bounded():
    # crop on the left of a vehicle heading +x along the edge; harvested strip behind and on the right
    g = field(lambda X, Y: (Y > 1.2) & (X < 40))
    planner = pc.Planner(CFG, pc.Geometry(VG))
    pose = (10., 0., 0.)
    planner._update_hard(g, pose)
    e, _ = pc.detect_edge(g, pose, CFG, planner.geom, None)
    assert e and e['side'] == 1
    geom = planner.geom
    stride = 2 * geom.half_width - CFG['planning']['overlap_m']
    out = dict(path=None, maneuver=None)
    res = planner._start_opening(0., g, pose, dict(e, end_world=[38., 1.2]), out, '')
    assert res is not None and planner.state == 'OPENING' and planner.maneuver['kind'] == 'OPENING'
    follow = planner.maneuver['path'][-1]
    current_line = e['a'] + geom.edge_offset(1, CFG['planning']['overlap_m'])
    assert follow['xy'][:, 1].mean() == pytest.approx(current_line + stride, abs=.25)
    assert abs(pc.wrap(follow['yaw'][0])) < .05 and follow['cut']
    assert all(sg['gear'] > 0 for sg in planner.maneuver['path'])   # the left header overhang is still over rice
    # a pass counts only after the vehicle reached the new lane; a dropped plan is re-planned with the same index
    assert planner.opening['count'] == 0
    planner._start_opening(0., g, pose, dict(e, end_world=[38., 1.2]), dict(out), '')
    assert planner.maneuver['info']['pass_index'] == 1
    for k in range(CFG['planning']['opening_passes_max']):
        planner._opening_entered(planner.maneuver)
        assert planner.opening['count'] == k + 1
        res = planner._start_opening(0., g, pose, dict(e, end_world=[38., 1.2]), dict(out), '')
        if k + 1 < CFG['planning']['opening_passes_max']:
            assert res is not None and planner.maneuver['info']['pass_index'] == k + 2
    assert res is None                                                          # bounded per corner


def test_opening_ends_where_the_next_lane_has_no_crop_and_seek_looks_beyond_the_corner():
    # v6 closed loop: after the opening passes the nearest crop edges all lay within 8 m of a boxed corner and
    # the far-target filter was applied after taking them, so the vehicle stood still for good
    geom = pc.Geometry(VG)
    stride = 2 * geom.half_width - CFG['planning']['overlap_m']
    g = field(lambda X, Y: (Y > 1.2) & (Y < 1.2 + 1.5 * stride) & (X < 40) | (X > 24) & (X < 28) & (Y < -6))
    planner = pc.Planner(CFG, geom)
    pose = (10., 0., 0.)
    planner._update_hard(g, pose)
    e, _ = pc.detect_edge(g, pose, CFG, geom, None)
    out = dict(path=None, maneuver=None)
    assert planner._start_opening(0., g, pose, dict(e, end_world=[38., 1.2]), out, '') is not None
    planner._opening_entered(planner.maneuver)
    planner.opening['count'] = 2                                                # lane 3 lies beyond the crop band
    assert planner._start_opening(0., g, pose, dict(e, end_world=[38., 1.2]), dict(out), '') is None
    dist = lambda q: math.hypot(q[0] - pose[0], q[1] - pose[1])
    near, far = planner._seek_entries(g, pose), planner._seek_entries(g, pose, 12.)
    assert near and far and min(map(dist, far)) > min(map(dist, near)) + 4
    # the targeted crop edge (entry + cutter lead along the entry heading) is the far one
    lead = geom.cutter_x + 1.
    assert all(math.hypot(q[0] + lead * math.cos(q[2]) - pose[0], q[1] + lead * math.sin(q[2]) - pose[1]) >= 12. - 5.
               for q in far)


def test_vehicle_standing_on_a_segment_start_after_gear_change_moves():
    core = WalkingCore(CFG, VG, (-30, -30, 30, 30))
    back = pc.segment(np.column_stack([np.linspace(0, -4, 41), np.zeros(41)]), np.zeros(41), -1, False, .5, 'R')
    fwd = pc.segment(np.column_stack([np.linspace(-4, 6, 101), np.zeros(101)]), np.zeros(101), 1, True, .8, 'F')
    plan = dict(path=[back, fwd], maneuver=dict(kind='SEEK_CROP', id=1, created=0., seg=1, path=[back, fwd]))
    pose, v = (-4., 0., 0.), 0.
    for i in range(30):                       # the vehicle stands exactly on the forward segment's first sample
        cmd = core.control_step(.1 * i, pose, v, plan, 0.)
        v = cmd['v']
        pose = (pose[0] + v * .1, 0., 0.)
    assert v > .3 and pose[0] > -3.5


def test_seek_takes_a_route_around_a_wall_when_no_direct_candidate_is_feasible():
    geom = pc.Geometry(VG)
    g = pc.PlanningGrid((-30, -30, 30, 30))
    ky, kx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    X, Y = (kx + g.k0[0] + .5) * g.cell, (ky + g.k0[1] + .5) * g.cell
    g.cls[:] = np.where((abs(X - 5) < .5) & (Y < 8), pc.BLOCKED, pc.HARVESTED)
    g.t_obs[:] = 0
    g.refresh()
    P = pc.Planner(CFG, geom)
    pose = (0., 0., 0.)
    P._update_hard(g, pose)
    entry = (12., 0., 0.)
    plan = P._plan_maneuver(0., g, pose, 'SEEK_CROP', [entry], {})
    assert plan['word'] == 'ROUTE' and math.isfinite(plan['eval']['cost'])
    xy = np.vstack([s['xy'] for s in plan['path']])
    assert xy[:, 1].max() > 8. and np.linalg.norm(xy[-1] - (np.array(entry[:2]) + [CFG['planning']['follow_after_entry_m'], 0])) < .5

    # A detour that passes the local geometry check still needs mission admission.
    P.candidate_admission = lambda path: 'mission_footprint_rejected'
    rejected = P._plan_maneuver(0., g, pose, 'SEEK_CROP', [entry], {})
    assert rejected['failed'] and P.candidate_rejections['mission_footprint_rejected'] > 0
