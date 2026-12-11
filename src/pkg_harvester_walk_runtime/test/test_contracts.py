import copy
import math
from pathlib import Path
import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from pkg_harvester_walk_runtime.contracts import navigation_pose, valid_stamp, DELTA, decode_delta, delta_message

ROOT = Path(__file__).resolve().parents[2]
VEHICLE = json.loads((ROOT/'pkg_harvester_description/config/tracked_measured.json').read_text())


def test_measured_center_and_signed_velocity():
    rotation = Rotation.from_euler('z',math.pi/2)*Rotation.from_matrix(VEHICLE['rotation_C_from_IMU'])
    def row(t,y):
        imu = np.array([0.,y,0.])-rotation.apply(VEHICLE['imu_to_track_contact_midpoint_m'])
        return [t,1,imu.tolist(),rotation.as_quat().tolist()]
    payload = dict(poses=[row(10**9,0.),row(12*10**8,.1)],frame_id='map',
                   navigation_status={'map_eligible':True},reference_schema='autohar.rigid_reference.v1',
                   position_reference='imu_origin',rotation_from='imu',rotation_to='enu')
    pose = navigation_pose(payload,VEHICLE)
    assert pose['pose'] == pytest.approx((0.,.1,math.pi/2))
    assert pose['v'] == pytest.approx(.5)
    payload['poses'][-1][1] = 2
    with pytest.raises(ValueError,match='discontinuity'):
        navigation_pose(payload,VEHICLE)


def test_replayed_stale_future_time_rejected():
    assert valid_stamp(100,120,90,1e-6)
    assert not valid_stamp(100,120,100,1)
    assert not valid_stamp(100,2*10**9,0,1)
    assert not valid_stamp(2*10**9,100,0,1)


def test_delta_layout_and_nonfinite_rejected():
    builtin = pytest.importorskip('builtin_interfaces.msg')
    rows = np.zeros(2,dtype=DELTA)
    rows['layer'],rows['active'],rows['semantic'] = 1,1,0
    message = delta_message(rows,builtin.Time(sec=1),'map')
    assert len(decode_delta(message)) == 2
    bad = copy.deepcopy(message)
    bad.fields[0].offset = 1
    with pytest.raises(ValueError,match='fields'):
        decode_delta(bad)
    rows['x'][0] = np.nan
    with pytest.raises(ValueError,match='nonfinite'):
        decode_delta(delta_message(rows,builtin.Time(sec=1),'map'))


def bridge_payload(stamp, mode='imu_bridge'):
    rotation = Rotation.from_matrix(VEHICLE['rotation_C_from_IMU'])
    return dict(
        poses=[[stamp - 100000000, 0, [0., 0., 0.], rotation.as_quat().tolist()],
               [stamp, 0, [0., 0., 0.], rotation.as_quat().tolist()]],
        frame_id='map', reference_schema='autohar.rigid_reference.v1',
        position_reference='imu_origin', rotation_from='imu', rotation_to='enu',
        navigation_status=dict(
            map_eligible=mode == 'fused', drive_eligible=True, mode=mode,
            reason='stale_gnss' if mode == 'imu_bridge' else 'ready',
            gnss_fix_stamp_ns=8200000000, imu_bridge_until_ns=11200000000))


def test_navigation_bridge_metadata_and_absolute_expiry():
    from pkg_harvester_walk_runtime.contracts import input_readiness
    pose = navigation_pose(bridge_payload(11000000000), VEHICLE)
    assert pose['gnss_fix_stamp_ns'] == 8200000000
    assert pose['imu_bridge_until_ns'] == 11200000000
    assert input_readiness(pose, 8000000000, 11100000000, 1., 2.5, 11200000000) == (True, True)
    # Even a recent pose cannot extend the fixed GNSS-loss deadline.
    assert input_readiness(pose, 11000000000, 11200000000, 1., 2.5, 11200000000) == (False, True)
    assert input_readiness(pose, 0, 11100000000, 1., 2.5, 11200000000) == (True, False)
    assert input_readiness(pose, 11300000000, 11100000000, 1., 2.5, 11200000000) == (True, False)
    pose['valid'] = False
    assert input_readiness(pose, 8000000000, 11100000000, 1., 2.5, 11200000000) == (False, False)


@pytest.mark.parametrize('map_stamp,expected_deadline', [
    (0, 0), (5000000000, 0), (8000000000, 11200000000),
])
def test_runtime_grants_map_grace_only_for_a_recent_map(map_stamp, expected_deadline):
    import threading
    from types import SimpleNamespace
    from pkg_harvester_walk_runtime.ros_runtime import WalkingRuntime
    from pkg_harvester_walk_runtime.contracts import input_readiness
    from pkg_harvester_walk_runtime.core import DriveGate

    clock = SimpleNamespace(nanoseconds=10000000000)
    runtime = SimpleNamespace(
        lock=threading.Lock(), pose=None, frame=None, chain=None, epoch=None,
        map_stamp=map_stamp, map_grace_until_ns=0,
        source_pose_timeout=1., source_map_timeout=2.5,
        vehicle=VEHICLE, error='', pose_issue='',
        get_clock=lambda: SimpleNamespace(now=lambda: clock))
    WalkingRuntime.receive_pose(runtime, SimpleNamespace(data=json.dumps(bridge_payload(clock.nanoseconds))))
    assert runtime.error == ''
    assert runtime.map_grace_until_ns == expected_deadline
    if not expected_deadline:
        return

    gate = DriveGate()
    gate.state = 'RUNNING'
    # GNSS returns before the deadline. Mapping can finish the new frame while
    # localization has already switched back to fused poses.
    for stamp, mode in [(10800000000, 'imu_bridge'), (10900000000, 'fused')]:
        clock.nanoseconds = stamp
        WalkingRuntime.receive_pose(runtime, SimpleNamespace(data=json.dumps(bridge_payload(stamp, mode))))
        assert runtime.map_grace_until_ns == expected_deadline
        pose_ok, map_ok = input_readiness(runtime.pose, map_stamp, stamp, 1., 2.5, expected_deadline)
        assert pose_ok and map_ok
        gate.step(stamp / 1e9, .2, .2, 0., 0., pose_ok and map_ok, True, True, True)
        assert gate.state == 'RUNNING'

    pose_ok, map_ok = input_readiness(runtime.pose, map_stamp, expected_deadline, 1., 2.5, expected_deadline)
    assert pose_ok and not map_ok
    gate.step(expected_deadline / 1e9, .2, .2, 0., 0., pose_ok and map_ok, True, True, True)
    assert gate.state == 'HOLD'
    assert gate.step(expected_deadline / 1e9 + 10.1, .2, .2, 0., 0., False, True, True, True) == (0., 0., 'disable')
    assert gate.state == 'FAULT'
    assert input_readiness(runtime.pose, 11000000000, expected_deadline, 1., 2.5, expected_deadline) == (True, True)


@pytest.mark.parametrize('pose_first', [True, False])
def test_pose_and_map_keep_one_planning_clock(pose_first):
    import threading
    from collections import deque
    from types import SimpleNamespace
    from builtin_interfaces.msg import Time
    from pkg_harvester_walk_runtime.ros_runtime import WalkingRuntime

    now = 1_791_856_400
    runtime = SimpleNamespace(lock=threading.Lock(), epoch=None, map_epoch=None, pending=deque(maxlen=8),
        diagnostics=SimpleNamespace(observation=lambda *args: None),
        pose=None, frame=None, chain=None, map_stamp=0, source_pose_timeout=1., source_map_timeout=2.5,
        vehicle=VEHICLE, error='', get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=now*10**9)))
    def pose():
        WalkingRuntime.receive_pose(runtime, SimpleNamespace(data=json.dumps(bridge_payload(now*10**9, 'fused'))))
    if pose_first:
        pose()
    rows = np.zeros(2, dtype=DELTA)
    rows['observed_s'] = [27.5, 28.]    # Map process started before the walking process.
    for n in range(2):
        WalkingRuntime.receive_map(runtime, delta_message(rows, Time(sec=now), 'map'))
        assert runtime.error == ''
        received = runtime.pending[-1][0]['observed_s']
        np.testing.assert_allclose(received, [now-runtime.epoch-0.5, now-runtime.epoch])
        assert runtime.epoch == (1_791_856_400 if pose_first else 1_791_856_372)
        now += 1
        pose()
        rows['observed_s'] += 1


def test_status_expires_the_cached_pose_at_the_same_instant_as_walking():
    from types import SimpleNamespace
    from pkg_harvester_walk_runtime.contracts import input_readiness
    from pkg_harvester_walk_runtime.ros_runtime import WalkingRuntime

    stamp = 11_000_000_000
    runtime = SimpleNamespace(pose=None, source_pose_timeout=1.)
    def check(now, expected_valid, reason):
        nav = WalkingRuntime.navigation_summary(runtime, now)
        assert nav['valid'] == input_readiness(runtime.pose, now, now, 1., 2.5)[0] == expected_valid
        assert nav['reason'] == reason
        assert (nav['valid_for_s'] > 0) == expected_valid
        assert nav['last_pose_stamp_ns'] == (runtime.pose and runtime.pose['stamp'])
        return nav

    check(stamp, False, 'waiting_for_pose')
    runtime.pose = navigation_pose(bridge_payload(stamp, 'fused'), VEHICLE)
    check(stamp-1, False, 'pose_stamp_in_future')
    check(stamp+999_999_999, True, 'ready')
    check(stamp+1_000_000_000, False, 'pose_stale')
    check(stamp+70_490_000_000, False, 'pose_stale')
    runtime.pose = navigation_pose(bridge_payload(stamp), VEHICLE)
    assert check(stamp, True, 'stale_gnss')['valid_for_s'] == pytest.approx(.2)
    check(stamp+200_000_000, False, 'imu_bridge_unavailable')
    runtime.pose = navigation_pose(bridge_payload(stamp+300_000_000, 'fused'), VEHICLE)
    check(stamp+300_000_000, True, 'ready')


def test_walked_snapshot_uses_valid_wire_classes():
    from pkg_harvester_walk_runtime.contracts import encode_walk_semantic
    from builtin_interfaces.msg import Time
    internal = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 255, 65535])
    rows = np.zeros(len(internal), dtype=DELTA)
    rows['semantic'] = encode_walk_semantic(internal)
    rows['active'], rows['layer'] = 1, 1
    decoded = decode_delta(delta_message(rows, Time(sec=1), 'map'))
    assert decoded['semantic'].tolist() == [0, 1, 2, 3, 65535, 65535, 2, 2, 65535, 65535, 65535]
