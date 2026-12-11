"""Whole-field ROS acceptance, exclusively on preview CAN in an isolated domain: the shipped edge-following flow (outer
pass along the edges, headland laps until the measured turning room suffices, interior lanes, cleanup, audit) in real
time, the planner in its own process under the plan timeout."""
import json
import os
import signal
import subprocess
import time
import pytest
rclpy = pytest.importorskip('rclpy')
from std_msgs.msg import String
from sensor_msgs.msg import PointCloud2
from rclpy.qos import QoSProfile, DurabilityPolicy
from pkg_harvester_walk_runtime.contracts import decode_delta


def test_complete_field_on_actual_plugins(tmp_path):
    env = dict(os.environ,ROS_DOMAIN_ID='199',ROS_LOCALHOST_ONLY='1')
    os.environ.update(ROS_DOMAIN_ID='199',ROS_LOCALHOST_ONLY='1')
    log = (tmp_path/'runtime.log').open('w')
    p = subprocess.Popen(['ros2','launch','pkg_harvester_walk_runtime','walk.launch.py',
        'mode:=simulation','mission:=whole_field'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    rclpy.init()
    node = rclpy.create_node('whole_field_acceptance')
    states,trajectory,harvest = [],[],[]
    node.create_subscription(String,'/walk/status',lambda m:states.append(json.loads(m.data)),10)
    node.create_subscription(String,'/walk/simulation',lambda m:trajectory.append(json.loads(m.data)),10)
    node.create_subscription(PointCloud2,'/walk/harvested_map',lambda m:harvest.append(len(decode_delta(m))),
                             QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
    last = None
    try:
        deadline = time.monotonic()+2400
        while time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.05)
            assert p.poll() is None,'launch exited'
            if states:
                state = states[-1]
                phase = state.get('phase')
                if phase != last:
                    print(json.dumps(dict(phase=phase,mission=state.get('mission',{})),ensure_ascii=False),flush=True)
                    last=phase
                assert state['gate'] != 'FAULT',state
                if state['gate']=='COMPLETE':
                    break
        assert states[-1]['gate']=='COMPLETE',states[-1]
        field=states[-1]['mission']
        assert field['complete'] and field['boundary_closed']
        assert field['preparation']=='headland_laps' and field['turning_room']['enough'],field.get('turning_room')
        assert field['remaining_m2']==0 and field['unknown_inside_m2']==0
        # Phase history from the mission itself: a phase with nothing to do (e.g. headland laps beside harvested
        # ground, CLEANUP with no residual) can last less than one 0.2 s status sample.
        assert all(s in field['phases'] for s in ['ACQUIRE','PREPARE','HEADLAND_LAPS','COVERAGE','CLEANUP','AUDIT']),field['phases']
        assert max(harvest)>0
        assert states[-1]['command']==[0.,0.]
        assert trajectory[-1]['v']==0 and trajectory[-1]['w']==0
        (tmp_path/'result.json').write_text(json.dumps(states[-1],ensure_ascii=False,indent=2))
    finally:
        node.destroy_node();rclpy.try_shutdown()
        if p.poll() is None:
            p.send_signal(signal.SIGINT)
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=5)
        log.close()
        (tmp_path/'states.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in states))
        (tmp_path/'trajectory.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in trajectory))
        if not (tmp_path/'result.json').exists():
            print((tmp_path/'runtime.log').read_text()[-4000:])
