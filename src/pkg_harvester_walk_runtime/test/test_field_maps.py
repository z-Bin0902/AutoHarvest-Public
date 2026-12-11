import json
from pathlib import Path

import numpy as np
import pytest
from autohar_planning_core import load_config, planning_core as pc
from autohar_planning_core.field_grid import FieldGrid
from pkg_harvester_localization.gnss_parser import enu_to_lla
from pkg_harvester_walk_runtime.contracts import DELTA
from pkg_harvester_walk_runtime.field_maps import FieldMaps, resume_reference
from pkg_harvester_walk_runtime.planning_process import PlanningProcess

SRC = Path(__file__).resolve().parents[2]
ORIGIN = [47., 133., 83.]
RING = np.array([[0., 0.], [24., 0.], [24., 12.], [10., 12.], [10., 22.], [0., 22.]])
ENTRY = np.array([-3., 1.])


def test_geographic_selection_at_another_origin_and_shared_entry(tmp_path):
    maps = FieldMaps(tmp_path, 8.)
    field_id = maps.register(ORIGIN, RING, ENTRY)
    moved_origin = enu_to_lla(8., 7., 0., ORIGIN)
    selected, vertices, entry = maps.find(moved_origin, (0., 0.))
    assert selected == field_id
    np.testing.assert_allclose(vertices, RING-[8., 7.], atol=.002)
    np.testing.assert_allclose(entry, ENTRY-[8., 7.], atol=.002)
    assert maps.find(ORIGIN, (18., 17.)) is None  # in the concavity, outside the field
    assert maps.find(ORIGIN, (-4., 0.))[0] == field_id
    assert maps.find(ORIGIN, (24.5, 9.)) is None  # near an unregistered side, away from the entry
    assert maps.register(ORIGIN, RING, ENTRY) == field_id
    # Survey the opposite side of the entry road. The shared road cannot select a field.
    second = maps.register(ORIGIN, RING+[-36., 0.], [-10., 1.])
    assert second != field_id
    with pytest.raises(ValueError, match='ambiguous'):
        maps.find(ORIGIN, (-6.5, 1.))
    assert maps.find(ORIGIN, (4., 8.))[0] == field_id
    doc = json.loads((tmp_path/(field_id+'.json')).read_text())
    assert set(doc) == {'schema','id','entry','origin','ring'}


def observation(x, y, t):
    row = np.zeros(1, dtype=DELTA)
    row['kx'], row['ky'] = int(np.floor(x/.25)), int(np.floor(y/.25))
    row['layer'], row['active'], row['confidence'] = 1, 1, .95
    row['semantic'], row['observed_s'] = pc.RICE, t
    return row


def test_fresh_job_and_explicit_resume_through_the_planning_process(tmp_path):
    cfg = load_config(SRC/'autohar_planning_core/config/planning.json')
    vehicle = json.loads((SRC/'pkg_harvester_description/config/tracked_measured.json').read_text())
    maps = FieldMaps(tmp_path/'maps', 8.)
    field_id = maps.register(ORIGIN, RING, ENTRY)
    saved = tmp_path/'job.npz'
    g = FieldGrid()
    g.geometry_id = vehicle['input_sha256']
    g.apply_delta(observation(4., 3., 1.), 1.)
    g.harvest(np.array([[4.125,3.125]]), 1.)
    np.savez_compressed(saved, **g.snapshot('old_run'), geodetic_origin=ORIGIN, field_ring=RING,
                        field_entry=ENTRY, field_id=field_id)
    assert resume_reference(tmp_path/'new.npz') is None
    assert resume_reference(saved) == (ORIGIN, 'old_run')
    for resume in (False, True):
        p = PlanningProcess(cfg, vehicle, 'whole_field', str(maps.directory))
        try:
            pose = (4.,3.,0.) if resume else (0.,0.,0.)
            ref = ORIGIN if resume else enu_to_lla(4.,3.,0.,ORIGIN)
            p.send('reference', ref)
            if resume:
                p.send('restore', str(saved), 'old_run')
            p.send('tick', 2., [(observation(*pose[:2],2.), 2., 0.)], pose, 0., True, True, True, True, 2.)
            response = p.receive(12.)
            assert response and response[0]=='plan', response
            mission = response[3]['field']
            assert mission['field_id'] == field_id
            assert mission['field_map_source'] == ('checkpoint' if resume else 'catalog')
            assert mission['phase']=='ACQUIRE' and not mission['boundary_closed'] and mission['unknown_inside_m2']>0
            assert len(response[4][1]) == int(resume)
        finally:
            p.close()


def test_checkpoint_cannot_resume_from_an_unrelated_field(tmp_path):
    cfg = load_config(SRC/'autohar_planning_core/config/planning.json')
    vehicle = json.loads((SRC/'pkg_harvester_description/config/tracked_measured.json').read_text())
    g = FieldGrid()
    g.geometry_id = vehicle['input_sha256']
    state = tmp_path/'old.npz'
    np.savez_compressed(state, **g.snapshot('old'), geodetic_origin=ORIGIN,
                        field_entry=ENTRY, field_ring=RING, field_id='one')
    p = PlanningProcess(cfg, vehicle, 'whole_field')
    try:
        p.send('reference', ORIGIN)
        p.send('restore', str(state), 'old')
        p.send('tick', 2., [(observation(100.,100.,2.),2.,0.)], (100.,100.,0.), 0., True,True,True,True,2.)
        reply = p.receive(12.)
        assert reply[0]=='error' and 'outside_requested_resume_field' in reply[1]
    finally:
        p.close()


def test_ambiguous_entry_stops_and_explicit_restart_rechecks_position(tmp_path):
    cfg = load_config(SRC/'autohar_planning_core/config/planning.json')
    vehicle = json.loads((SRC/'pkg_harvester_description/config/tracked_measured.json').read_text())
    maps = FieldMaps(tmp_path, 8.)
    target = maps.register(ORIGIN, RING, ENTRY)
    maps.register(ORIGIN, RING+[-36., 0.], [-10., 1.])
    p = PlanningProcess(cfg, vehicle, 'whole_field', str(tmp_path))
    try:
        p.send('reference', ORIGIN)
        for t, x, y in [(1., -6.5,1.), (2., 4.,3.)]:
            if t == 2.:
                p.send('resume')
            p.send('tick', t, [(observation(x,y,t),t,0.)], (x,y,0.), 0., True,True,True,True,t)
            reply = p.receive(12.)
            assert reply[0]=='plan', reply
            info=reply[3]
            if t == 1.:
                assert reply[2]['stop'] and info['field']['blocked'] and not info['history_ready']
                assert info['field']['reason']=='ambiguous_geographic_field_match'
            else:
                assert info['field']['field_id']==target and info['state']=='ACQUIRE' and not info['field']['boundary_closed']
    finally:
        p.close()
