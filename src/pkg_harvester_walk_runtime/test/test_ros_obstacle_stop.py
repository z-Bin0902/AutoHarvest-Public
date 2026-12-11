"""Measure mapped-obstacle and independent stop-input responses through the preview CAN plant."""
import json
import os
import signal
import subprocess
import time

import pytest

rclpy = pytest.importorskip('rclpy')
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Bool, String
from pkg_can_transceiver_cpp.msg import CanFrame
from pkg_harvester_walk_runtime.contracts import decode_delta, stamp_ns
from autohar_planning_core.planning_core import BLOCKED


@pytest.mark.parametrize('scenario', ['mapped_wall', 'stop_pulse'])
def test_observation_to_preview_stop(scenario, tmp_path, monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', '183')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    log = (tmp_path / 'launch.log').open('w')
    process = subprocess.Popen(
        ['ros2', 'launch', 'pkg_harvester_walk_runtime', 'walk.launch.py',
         'mode:=simulation', 'mission:=first_corner', 'record:=false'],
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    rclpy.init()
    node = rclpy.create_node('stop_chain_observer')
    trace = {name: [] for name in ('map', 'tracks', 'tx', 'rpm', 'plant', 'state')}
    def observe(name, stamp, value):
        trace[name].append((stamp, value))
    def can(msg, name, identifier):
        if msg.id != identifier or not msg.is_extended or msg.dlc != 8:
            return
        if name == 'tx':
            value = any(msg.data[:4])
        else:
            value = int(msg.data[0]) + 256 * int(msg.data[1])
        observe(name, stamp_ns(msg.header.stamp), value)
    def plant(msg):
        row = json.loads(msg.data)
        observe('plant', row['source_stamp_ns'], row)
    def state(msg):
        row = json.loads(msg.data)
        observe('state', node.get_clock().now().nanoseconds,
                [row['gate'], row['reason'], row['phase'], row['planning_reason'],
                 row['local_observation_ns'], row['command']])
    def map_delta(msg):
        rows = decode_delta(msg)
        observe('map', stamp_ns(msg.header.stamp), int((rows['semantic'] == BLOCKED).sum()))
    node.create_subscription(String, '/walk/status', state, 20)
    node.create_subscription(String, '/walk/simulation', plant, 10)
    node.create_subscription(PointCloud2, '/semantic_mapping/delta', map_delta, 10)
    node.create_subscription(JointState, '/c8_track_controller/commands',
                             lambda m: observe('tracks', stamp_ns(m.header.stamp), any(m.velocity)), 20)
    node.create_subscription(CanFrame, '/c8/can_tx_preview',
                             lambda m: can(m, 'tx', 0x18FF0360), 50)
    node.create_subscription(CanFrame, '/c8/can_rx_preview',
                             lambda m: can(m, 'rpm', 0x18FF0364), 50)
    fault = node.create_publisher(String, '/walk/simulation_fault', 10)
    estop = node.create_publisher(Bool, '/mission/estop', 10)

    def wait(predicate, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            assert process.poll() is None
            rclpy.spin_once(node, timeout_sec=.05)
            if predicate():
                return
        pytest.fail(f'{scenario} timed out, last state {trace["state"][-1:]}')

    def moving():
        return (all(trace.values()) and trace['plant'][-1][1]['v'] > .2
                and trace['tracks'][-1][1] and trace['tx'][-1][1] and trace['rpm'][-1][1] > 0
                and trace['state'][-1][1][0] == 'RUNNING'
                and trace['state'][-1][1][2] == 'EDGE_HARVEST')

    def first_after(name, after, predicate):
        return next((t for t, value in trace[name] if t >= after and predicate(value)), None)

    result = {'scenario': scenario, 'vehicle': 'kinematic preview plant',
              'raw_obstacle_detection': 'unmeasured', 'physical_stop_distance_m': None,
              'clock': 'single-host source timestamps, nanoseconds', 'physical_can': False}
    try:
        wait(lambda: moving() and fault.get_subscription_count() and estop.get_subscription_count(), 70)
        if scenario == 'mapped_wall':
            fault.publish(String(data='forward_wall'))
            wait(lambda: trace['plant'][-1][1].get('wall_observation_ns'), 5)
            start = trace['plant'][-1][1]['wall_observation_ns']
            wait(lambda: any(t == start and n > 0 for t, n in trace['map']), 2)
            # Ensure walking actually consumed a plan based on the post-wall observation.
            def response_state(v):
                return (v[4] >= start and v[0] == 'RUNNING' and not any(v[5])
                        and ('不可通行' in v[3] or v[2] == 'OBSTACLE_STOP'))
        else:
            start = node.get_clock().now().nanoseconds
            estop.publish(Bool(data=True))
            estop.publish(Bool(data=False))
            def response_state(v):
                return v[:2] == ['FAULT', 'estop'] and not any(v[5])
        result['input_stamp_ns'] = start
        wait(lambda: first_after('state', start, response_state), 6)
        wait(lambda: first_after('tracks', start, lambda moving: not moving), 2)
        command = first_after('tracks', start, lambda moving: not moving)
        wait(lambda: first_after('tx', command, lambda moving: not moving), 2)
        tx = first_after('tx', command, lambda moving: not moving)
        wait(lambda: first_after('rpm', tx, lambda speed: speed == 0), 2)
        rpm = first_after('rpm', tx, lambda speed: speed == 0)
        wait(lambda: first_after('plant', rpm, lambda row: row['v'] == 0 and row['w'] == 0), 2)
        stopped = first_after('plant', rpm, lambda row: row['v'] == 0 and row['w'] == 0)
        if scenario == 'stop_pulse':
            wait(lambda: trace['plant'][-1][0] >= stopped + 500_000_000, 2)
            assert all(not moving for t, moving in trace['tracks'] if t >= command)
            assert all(not moving for t, moving in trace['tx'] if t >= tx)
        result['from_input_ms'] = {k: (t-start)/1e6 for k, t in
                                   [('zero_tracks', command), ('zero_preview_tx', tx),
                                    ('zero_preview_rpm', rpm), ('stationary_plant_observation', stopped)]}
    finally:
        (tmp_path / 'trace.json').write_text(json.dumps(trace))
        (tmp_path / 'stop_chain.json').write_text(json.dumps(result, indent=2))
        node.destroy_node()
        rclpy.try_shutdown()
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
        log.close()
