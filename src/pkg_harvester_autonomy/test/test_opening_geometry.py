"""Geometry/profile consistency and candidate safety semantics (CPU only)."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

from pkg_harvester_autonomy.control_validation.vehicle import Vehicle
from pkg_harvester_autonomy.control_validation.simulation_geometry import (
    narrow_vehicle, resize_urdf, resize_controllers, audit_urdf_bounds)
from pkg_harvester_autonomy.control_validation.opening_turns import three_point_candidate
from pkg_harvester_autonomy.control_validation.virgin_field import VirginScene, VirginConfig, PlanRejected
from pkg_harvester_autonomy.fields2cover_planner import _body_box


@pytest.fixture(scope='module')
def models():
    import xacro
    root = Path(__file__).resolve().parents[3]
    source = xacro.process_file(str(root/'src/pkg_harvester_simulation/urdf/harvester_gz.urdf.xacro')).toxml()
    vehicle = narrow_vehicle()
    resized = resize_urdf(source,vehicle,'/tmp/narrow_sim_test_controllers.yaml')
    return root,source,resized,vehicle


def element_value(element):
    return element.tag,element.attrib,(element.text or '').strip(),[element_value(c) for c in element]


def test_header_sensor_frames_and_longitudinal_geometry_preserved(models):
    _,source,resized,v = models
    a,b = ET.fromstring(source),ET.fromstring(resized)
    for name in ('header_feeder_house','camera_link','lidar_link','imu_link'):
        before = a.find(f"./link[@name='{name}']")
        if before is not None:
            assert element_value(before) == element_value(b.find(f"./link[@name='{name}']"))
    assert element_value(a.find("./joint[@name='header_lift_joint']")) == element_value(b.find("./joint[@name='header_lift_joint']"))
    for old in a.findall('joint'):
        new = b.find(f"./joint[@name='{old.get('name')}']")
        if old.find('origin') is not None:
            p,q = old.find('origin').get('xyz').split(),new.find('origin').get('xyz').split()
            assert float(p[0]) == pytest.approx(float(q[0]))
            assert float(p[2]) == pytest.approx(float(q[2]))
    assert a.get('name') == 'harvester'
    assert b.get('name') == 'harvester_narrow_sim'
    with pytest.raises(ValueError,match='ALREADY_RESIZED'):
        resize_urdf(resized,v,'/tmp/test.yaml')


def test_generated_collision_visual_and_wheel_envelope_matches_planner(models):
    root,_,resized,v = models
    audit = audit_urdf_bounds(resized,root/'src/pkg_harvester_description')
    x0,x1,y0,y1 = _body_box(v)
    assert audit['body_min'][0] >= x0
    assert audit['body_max'][0] <= x1
    assert audit['body_min'][1] >= y0
    assert audit['body_max'][1] <= y1
    assert y1-y0 == pytest.approx(2.4,abs=.001)
    assert _body_box(Vehicle())[3]-_body_box(Vehicle())[2] > 2.92
    assert v.cutting_y-v.cutting_width/2 < y0
    assert v.cutting_y+v.cutting_width/2 > y1


def test_tracks_controller_and_urdf_agree_without_mutating_original(models):
    import yaml
    root,_,resized,v = models
    source = yaml.safe_load((root/'src/pkg_harvester_simulation/config/controllers.yaml').read_text())
    result = resize_controllers(source,v)
    params = result['ackermann_steering_controller']['ros__parameters']
    model = ET.fromstring(resized)
    def y(joint):
        return float(model.find(f"./joint[@name='{joint}']/origin").get('xyz').split()[1])
    assert params['front_wheel_track'] == pytest.approx(y('drive_fl_joint')-y('drive_fr_joint'))
    assert params['rear_wheel_track'] == pytest.approx(y('steer_rl_joint')-y('steer_rr_joint'))
    assert params['front_steering'] is False
    assert params['front_wheels_names'] == ['drive_fr_joint','drive_fl_joint']
    assert source['ackermann_steering_controller']['ros__parameters']['front_wheel_track'] == 2.020


@pytest.mark.parametrize('side',[-1,1])
def test_three_point_rear_steer_endpoint_cusps_and_reverse_body_yaw(side):
    v = narrow_vehicle()
    plan = three_point_candidate(v,side=side,start=(3.,-2.,.7))
    assert not plan['executable']
    assert [s['gear'] for s in plan['segments']] == [1,-1,1]
    assert plan['gear_changes'] == 2
    assert plan['position_error_m'] < 1e-9
    assert plan['heading_error_rad'] < 1e-9
    for segment in plan['segments']:
        samples = plan['samples'][segment['first']:segment['last']+1]
        assert samples[0]['stop_required'] and samples[-1]['stop_required']
        assert samples[0]['speed_mps'] == samples[-1]['speed_mps'] == 0
        assert segment['header_command'] == 'up' and not segment['harvesting']
        for a,b in zip(samples,samples[1:]):
            dx,dy = b['x']-a['x'],b['y']-a['y']
            along = dx*math.cos(a['yaw'])+dy*math.sin(a['yaw'])
            assert along*segment['gear'] > 0
            assert max(abs(b[k]) for k in ('rear_joint_right_rad','rear_joint_left_rad')) <= v.joint_limit


def test_narrow_model_opens_fresh_strip_without_precleared_headland():
    cfg = VirginConfig(length=80,width=40)
    scene = VirginScene(cfg,narrow_vehicle(),start=(10.,10.,0.))
    assert scene.initial_clear*.05**2 < 30
    scene.move(20.,0.,'first_opening')
    assert scene.distance == pytest.approx(20.)
    # Straight opening is not permission for a turn through future crop.
    segment = three_point_candidate(scene.vehicle)['segments'][0]
    d,k = segment['signed_length_m'],segment['curvature']
    with pytest.raises(PlanRejected,match='UNCUT_CROP'):
        scene.move(d,k,'unprepared_turn')


@pytest.mark.parametrize('value',[float('nan'),2.,3.])
def test_unreviewed_body_scales_rejected(value):
    with pytest.raises(ValueError):
        narrow_vehicle(value)
