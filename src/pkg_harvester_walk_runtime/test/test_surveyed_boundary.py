import json
from pathlib import Path

import numpy as np
import pytest

from autohar_planning_core import load_config, planning_core as pc
from autohar_planning_core.surveyed_grid import SurveyedGrid
from autohar_planning_core.walking import WalkingCore
from pkg_harvester_localization.gnss_parser import enu_to_lla
from pkg_harvester_walk_runtime.contracts import DELTA
from pkg_harvester_walk_runtime.planning_process import PlanningProcess
from pkg_harvester_walk_runtime.surveyed_boundary import (
    SCHEMA, SurveyedBoundary, import_landstar, transform_xy, validate_ring)

SRC = Path(__file__).resolve().parents[2]
RING = np.array([[-12., -10.], [30., -10.], [30., 30.], [-12., 30.]])
ORIGIN = [12.0, 24.0, 3.0]


def row(x, y, semantic=pc.RICE, t=1., active=True):
    a = np.zeros(1, dtype=DELTA)
    a['kx'], a['ky'] = np.floor(np.array([x, y])/.25).astype(int)
    a['x'], a['y'] = x, y
    a['layer'], a['active'], a['confidence'] = 1, active, 1.
    a['semantic'], a['observed_s'] = semantic, t
    return a


def boundary(path, *, confirmed=False):
    llh = np.array([enu_to_lla(x, y, 0., ORIGIN) for x, y in RING])
    d = dict(schema=SCHEMA, id='test-survey', datum='CGCS2000',
             source_software='LandStar', source_crs='EPSG:4509',
             boundary_reference='inner_bank_edge',
             ring_lonlat=llh[:, [1, 0]].tolist(),
             progress_policy='inside_unharvested_executed_passage_only',
             projection_confirmed=confirmed, alignment_confirmed=confirmed,
             alignment_evidence='offline test fixture only' if confirmed else '')
    path.write_text(json.dumps(d))
    return path


def test_landstar_excludes_base_closes_ring_and_never_authorizes_driving(tmp_path):
    p = tmp_path/'field.dat'
    p.write_text('base_1,,752430,3560235,9\n'
                 '1,line,753200,3559300,14\n2,line,753220,3559300,14\n'
                 '3,line,753220,3559320,14\n4,line,753200,3559320,14\n')
    doc = import_landstar(p, 'EPSG:4509')
    assert len(doc['ring_xy']) == 4 and doc['area_m2'] == pytest.approx(400.)
    assert doc['source_software'] == 'LandStar / 测地通'
    assert not doc['alignment_confirmed'] and not doc['projection_confirmed']
    back = transform_xy(doc['ring_lonlat'], 'EPSG:4326', 'EPSG:4509')
    np.testing.assert_allclose(back, doc['ring_xy'], atol=.001)


@pytest.mark.parametrize('points', [
    [[0., 0.], [2., 2.], [0., 2.], [2., 0.]],
    [[0., 0.], [1., 0.], [2., 0.]],
    [[0., 0.], [1., float('nan')], [1., 1.]],
])
def test_invalid_polygons_rejected(points):
    with pytest.raises(ValueError):
        validate_ring(points)


def test_alignment_confirmation_requires_both_facts_and_evidence(tmp_path):
    p = boundary(tmp_path/'survey.json')
    assert not SurveyedBoundary(p).confirmed
    d = json.loads(p.read_text())
    d['alignment_confirmed'] = True
    p.write_text(json.dumps(d))
    assert not SurveyedBoundary(p).confirmed
    d['projection_confirmed'] = True
    p.write_text(json.dumps(d))
    assert not SurveyedBoundary(p).confirmed
    d['alignment_evidence'] = 'known control points checked'
    p.write_text(json.dumps(d))
    survey = SurveyedBoundary(p)
    assert survey.confirmed
    np.testing.assert_allclose(survey.local_ring(ORIGIN), RING, atol=.002)
    with pytest.raises(ValueError, match='over 10 km'):
        survey.local_ring([40., 120., 10.])


def test_prior_is_unharvested_and_does_not_forge_sensor_freshness():
    g = SurveyedGrid(RING, 'one')
    assert g.crop_seen.sum() > 10000 and not g.harvested.any()
    assert g.local_observation((0., 0., 0.)) is None
    assert g.classes_at(np.array([0., 50.]), np.array([0., 0.])).tolist() == [pc.RICE, pc.BLOCKED]


@pytest.mark.parametrize('semantic', [pc.RICE, pc.ROAD, pc.HARVESTED, pc.UNKNOWN])
def test_visual_labels_do_not_change_progress(semantic):
    g = SurveyedGrid(RING, 'one')
    before = g.crop_seen.copy()
    g.apply_delta(row(0., 0., semantic), 1.)
    assert not g.harvested.any()
    np.testing.assert_array_equal(g.crop_seen, before)
    assert g.classes_at(np.array([.125]), np.array([.125]))[0] == pc.RICE


def test_obstacle_overlay_survives_unknown_and_never_relaxes_bank_or_erases_progress():
    g = SurveyedGrid(RING, 'one')
    p = np.array([[.125, .125]])
    g.harvest(p, 1., cutter=True)
    g.apply_delta(row(0., 0., pc.BLOCKED, 2.), 2.)
    assert g.harvested.sum() == 1
    assert g.classes_at(p[:, 0], p[:, 1])[0] == pc.BLOCKED
    ix, iy, _ = g.index(*p.T)
    assert not g.confirmed_reverse_ground(iy, ix)[0]
    g.apply_delta(row(0., 0., 65535, 3., active=False), 3.)
    assert g.classes_at(*p.T)[0] == pc.BLOCKED
    g.apply_delta(row(0., 0., pc.HARVESTED, 4.), 4.)
    assert g.classes_at(*p.T)[0] == pc.HARVESTED
    assert g.confirmed_reverse_ground(iy, ix)[0]
    # A fresh visual crop report cannot cancel the measured cut; stale obstacles cannot win.
    g.apply_delta(row(0., 0., pc.RICE, 5.), 5.)
    assert g.confirmed_reverse_ground(iy, ix)[0]
    g.apply_delta(row(0., 0., pc.BLOCKED, 2.), 6.)
    assert g.classes_at(*p.T)[0] == pc.HARVESTED
    assert g.local_observation((0., 0., 0.)) == 5.
    g.apply_delta(row(30.01, 0., pc.HARVESTED, 7.), 7.)
    g.harvest(np.array([[30.125, .125]]), 7., cutter=True)
    assert g.classes_at(np.array([30.125]), np.array([.125]))[0] == pc.BLOCKED
    assert g.harvested.sum() == 1


def test_active_measured_forward_motion_only(monkeypatch):
    cfg = load_config(SRC/'autohar_planning_core/config/planning.json')
    vehicle = json.loads((SRC/'pkg_harvester_description/config/tracked_measured.json').read_text())
    core = WalkingCore(cfg, vehicle, mission='whole_field')
    core.grid = SurveyedGrid(RING, 'one', vehicle['input_sha256'])
    core.reg_cfg = dict(enabled=False)
    core.field = None
    monkeypatch.setattr(core.outer_policy, 'local_step', lambda *a: dict(stop=True, path=None))
    for i in range(5):
        core.plan_step(i*.1, (i*.05, 0., 0.), .5, mission_active=False, sample_time=i*.1)
    assert not core.grid.harvested.any()
    for i in range(5, 10):
        core.plan_step(i*.1, (i*.05, 0., 0.), .5, mission_active=True, sample_time=i*.1)
    n = core.grid.harvested.sum()
    assert n > 0
    # Clock ticks with no movement, stale/repeated source times, reverse and a pose jump
    # must not invent a corridor of cut crop.
    core.plan_step(1., (.45, 0., 0.), 0., sample_time=.9)
    core.plan_step(1.1, (.40, 0., 0.), -.5, sample_time=1.1)
    core.plan_step(1.2, (15., 0., 0.), 0., sample_time=1.2)
    assert core.grid.harvested.sum() == n
    # Re-arming cannot connect the old stopped position to a newly located pose.
    core.plan_step(1.3, (15., 0., 0.), 0., mission_active=False, sample_time=1.3)
    core.plan_step(1.4, (15.1, 0., 0.), .5, sample_time=1.4)
    assert core.grid.harvested.sum() == n


def test_explicit_checkpoint_identity_and_fresh_job():
    a = SurveyedGrid(RING, 'one', 'geometry')
    a.harvest(np.array([[.125, .125]]), 1., cutter=True)
    data = a.snapshot('map')
    fresh = SurveyedGrid(RING, 'one', 'geometry')
    assert not fresh.harvested.any()
    fresh.restore(data, 'map')
    assert fresh.harvested.sum() == 1
    assert fresh.local_observation((0., 0., 0.)) is None
    assert fresh.changed == {(0, 0)}
    with pytest.raises(ValueError, match='policy mismatch'):
        SurveyedGrid(RING, 'other', 'geometry').restore(data, 'map')


@pytest.mark.parametrize('confirmed', [False, True])
def test_process_publishes_idle_prior_and_gates_alignment(tmp_path, confirmed):
    cfg = load_config(SRC/'autohar_planning_core/config/planning.json')
    vehicle = json.loads((SRC/'pkg_harvester_description/config/tracked_measured.json').read_text())
    p = PlanningProcess(cfg, vehicle, 'whole_field',
                        surveyed_boundary=str(boundary(tmp_path/'survey.json', confirmed=confirmed)))
    try:
        p.send('reference', ORIGIN)
        p.send('tick', 1., [(row(0., 0., pc.HARVESTED, 1.), 1., 0.)],
               (0., 0., 0.), 0., True, True, False, True, 1.)
        reply = p.receive(15.)
        assert reply and reply[0] == 'plan', reply
        info, h = reply[3:5]
        assert info['surveyed_boundary']['alignment_confirmed'] == confirmed
        assert info['local_map_ready'] == confirmed
        if not confirmed:
            assert info['reason'] == 'surveyed_alignment_unconfirmed'
        assert reply[2]['stop'] and len(h[1]) == 0
        assert len(h) == 4 and np.count_nonzero(h[3][1] == pc.RICE) > 10000
        # The prior itself cannot keep the live obstacle watcher fresh.
        p.send('tick', 10., [], (0., 0., 0.), 0., True, True, False, True, 10.)
        stale = p.receive(15.)
        assert stale[0] == 'plan' and not stale[3]['local_map_ready']
    finally:
        p.close()


def test_unverified_boundary_start_does_not_request_vehicle_enable():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from std_srvs.srv import Trigger
    from pkg_harvester_walk_runtime.ros_runtime import WalkingRuntime
    gate = SimpleNamespace(state='IDLE', start=Mock())
    node = SimpleNamespace(manual=False, estop=False, paused=False, request=None,
                           manual_release=dict(state='not_requested', reason=''),
                           gate=gate, surveyed_boundary='candidate.json',
                           result={'surveyed_boundary': {'alignment_confirmed': False}},
                           get_logger=lambda: SimpleNamespace(warning=Mock()))
    response = WalkingRuntime.start(node, None, Trigger.Response())
    assert not response.success and 'alignment_unconfirmed' in response.message
    gate.start.assert_not_called()
