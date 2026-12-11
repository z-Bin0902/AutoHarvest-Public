"""Antenna installation profiles: heading constant = X - 90, lever arm to the receiver's main antenna."""
from pathlib import Path
import datetime
import pytest
import yaml
from pkg_harvester_localization import gnss_installation as gi
from pkg_harvester_localization.harvest_map import load_config

CONFIG = Path(__file__).parents[1]/'config'


def test_relation_to_constant_and_recording_date():
    assert gi.offset_deg('standard') == 0. and gi.offset_deg('swapped') == 180.
    before = int(datetime.datetime(2026, 10, 8, 6, tzinfo=datetime.timezone.utc).timestamp())*10**9
    after = int(datetime.datetime(2026, 11, 2, tzinfo=datetime.timezone.utc).timestamp())*10**9
    assert gi.for_recording(before) == 'swapped' and gi.for_recording(after) == 'standard'


@pytest.mark.parametrize('name,installation,offset,y', [('harvest_navigation.yaml', 'standard', 0., .605),
                                                        ('harvest_mapping.yaml', 'standard', 0., .605)])
def test_shipped_configs_are_consistent(name, installation, offset, y, monkeypatch):
    monkeypatch.delenv(gi.ENV, raising=False)
    raw = yaml.safe_load((CONFIG/name).read_text())
    cfg = load_config(CONFIG/name)
    assert cfg['gnss_antenna_installation'] == installation and cfg['gnss_heading_offset_deg'] == offset
    assert cfg['imu_to_left_antenna_m'][1] == pytest.approx(y)
    # The explicit keys in the file already match the selected profile (consumers that read YAML directly).
    assert raw['gnss_heading_offset_deg'] == offset and raw['imu_to_left_antenna_m'] == cfg['imu_to_left_antenna_m']
    if 'fusion' in raw and 'lever_arm_imu_to_left_antenna_m' in raw['fusion']:
        assert raw['fusion']['lever_arm_imu_to_left_antenna_m'] == cfg['imu_to_left_antenna_m']


def test_environment_override_for_replay(monkeypatch):
    monkeypatch.setenv(gi.ENV, 'swapped')
    cfg = load_config(CONFIG/'harvest_navigation.yaml')
    assert cfg['gnss_heading_offset_deg'] == 180. and cfg['imu_to_left_antenna_m'][1] == pytest.approx(-.595)
    assert cfg['fusion']['lever_arm_imu_to_left_antenna_m'] == cfg['imu_to_left_antenna_m']
    monkeypatch.setenv(gi.ENV, 'upside_down')
    with pytest.raises(ValueError):
        load_config(CONFIG/'harvest_navigation.yaml')


@pytest.mark.parametrize('raw_heading, expected_enu_yaw', [(90., 90.), (180., 0.), (270., -90.), (0., 180.)])
def test_live_receiver_baseline_to_vehicle_pose(raw_heading, expected_enu_yaw):
    import json
    import numpy as np
    from pkg_harvester_localization.inertial_filter import initialized

    src = CONFIG.parents[1]
    templates = [json.loads((src/path).read_text())['navigation'] for path in (
        'pkg_harvester_walk_runtime/config/sensors.json', 'autohar_semantic_mapping/config/run.json')]
    live = [templates[0], gi.resolve(templates[1], 'standard'), load_config(CONFIG/'harvest_navigation.yaml')]
    for cfg in live:
        assert cfg['gnss_heading_offset_deg'] == 0.
        arm = cfg['imu_to_left_antenna_m']
        assert arm[1] == pytest.approx(.605)
        assert np.allclose(arm,cfg['fusion']['lever_arm_imu_to_left_antenna_m'])
        # Receiver reports the main antenna's position; initialized() must subtract its rotated lever arm.
        fix = dict(stamp_ns=1, heading_deg=(raw_heading-cfg['gnss_heading_offset_deg'])%360,
                   position_enu_m=[5.,6.,7.], velocity_enu_mps=[0.,0.,0.])
        z = dict(stamp_ns=[1], quat=[[0.,0.,0.,1.]], gyro=[[0.,0.,0.]])
        protocol = dict(vehicle_forward_in_imu=[1.,0.,0.], lever_arm_imu_to_left_antenna_m=arm)
        p, _, rotation, _ = initialized(z,[fix],protocol)
        yaw = np.deg2rad(expected_enu_yaw)
        assert np.allclose(rotation[:,0],[np.cos(yaw),np.sin(yaw),0.],atol=1e-8)
        assert np.allclose(p + rotation @ arm,fix['position_enu_m'])
