"""Actual ROS/plugin/mission/CAN-preview/plant closed loop. No physical socket."""
import json
import os
import signal
import subprocess
import time
import pytest

rclpy = pytest.importorskip('rclpy')
from std_msgs.msg import String, Bool
from std_srvs.srv import Trigger


def test_ros_command_driven_first_corner(tmp_path):
    os.environ['ROS_DOMAIN_ID'] = '197'
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    log = (tmp_path/'runtime.log').open('w')
    process = subprocess.Popen(['ros2','launch','pkg_harvester_walk_runtime','walk.launch.py',
                                'mode:=simulation','mission:=first_corner'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    rclpy.init()
    node = rclpy.create_node('walking_closed_loop_test')
    states, truth = [],[]
    node.create_subscription(String,'/walk/status',lambda m:states.append(json.loads(m.data)),10)
    node.create_subscription(String,'/walk/simulation',lambda m:truth.append(json.loads(m.data)),10)
    fault = node.create_publisher(String,'/walk/simulation_fault',1)
    pause = node.create_publisher(Bool,'/mission/pause',1)
    start = node.create_client(Trigger,'/walk/start')
    def spin_until(predicate,timeout):
        deadline = time.monotonic()+timeout
        while time.monotonic()<deadline:
            rclpy.spin_once(node,timeout_sec=.05)
            if predicate():
                return
        assert False,states[-3:]
    def restart():
        # the controller disable sent on completion or a fault may still be in flight: the start service refuses
        # (service request pending) until it returns (loop7, 2026-11-10, under load)
        deadline = time.monotonic()+5
        while True:
            request = start.call_async(Trigger.Request())
            spin_until(lambda:request.done(),3)
            if request.result().success or time.monotonic()>deadline:
                break
            end = time.monotonic()+.5
            spin_until(lambda:time.monotonic()>end,1)
        assert request.result().success,request.result().message
        spin_until(lambda:states[-1]['gate']=='RUNNING',5)
    try:
        deadline = time.monotonic()+650
        while time.monotonic()<deadline:
            assert process.poll() is None,'launch exited'
            rclpy.spin_once(node,timeout_sec=.05)
            if states:
                assert states[-1]['gate']!='FAULT',states[-1]
                if states[-1]['milestone_complete']:
                    break
        assert states and states[-1]['milestone_complete'],states[-3:]
        # Edge following (corner_failure edge_follow, 2026-11-08): the local planner turns the corner with planned
        # forward and reverse moves (below); no per-corner three-cut obligations are registered.
        assert not states[-1]['mission']['outer_corners']
        assert truth[-1]['distance_m']>20
        assert any(s['phase']=='ROW_END' for s in states)
        assert any(s['phase']=='CORNER' for s in states)
        assert any(s['reason']=='planned_direction_change' for s in states)
        assert all(s['harvest_map_policy']=='executed_passage' for s in states)
        assert states[-1]['command']==[0.,0.]
        result = dict(status=states[-1],truth=truth[-1],
                      gates=sorted(set(s['gate'] for s in states)))
        # DriveGate (e480a3b): a brief input outage holds at zero; walking resumes only on fresh inputs, an executable
        # path and a stationary vehicle, and an outage beyond 10 s latches a fault.
        restart()
        fault.publish(String(data='map'))
        spin_until(lambda:states[-1]['gate']=='HOLD',4)
        held = len(states)-1
        fault.publish(String(data='none'))
        spin_until(lambda:states[-1]['gate']!='HOLD',13)
        assert all(s['command']==[0.,0.] for s in states[held:-1])
        assert states[-1]['gate']=='RUNNING' or states[-1]['reason']=='input_recovery_timeout',states[-1]
        result['map_outage_held'] = states[-1]['gate']
        if states[-1]['gate']=='FAULT':
            restart()
        fault.publish(String(data='map'))
        spin_until(lambda:states[-1]['gate']=='HOLD',4)
        spin_until(lambda:states[-1]['gate']=='FAULT',13)
        assert states[-1]['reason']=='input_recovery_timeout' and states[-1]['command']==[0.,0.],states[-1]
        fault.publish(String(data='none'))
        end = time.monotonic()+1
        spin_until(lambda:time.monotonic()>end,2)
        assert states[-1]['gate']=='FAULT','input recovery must not restart walking after a latched fault'
        result['map_timeout_latched'] = True
        restart()
        pause.publish(Bool(data=True))
        spin_until(lambda:states[-1]['gate']=='FAULT',1)
        pause.publish(Bool(data=False))
        end = time.monotonic()+.5
        spin_until(lambda:time.monotonic()>end,1)
        assert states[-1]['gate']=='FAULT' and states[-1]['command']==[0.,0.]
        result['pause_release_did_not_rearm'] = True
        (tmp_path/'result.json').write_text(json.dumps(result,indent=2))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
        if process.poll() is None:
            # Let ros2 launch forward one signal; signalling its group duplicates SIGINT.
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL)
                process.wait(timeout=5)
        log.close()
        (tmp_path/'states.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in states))
        (tmp_path/'trajectory.jsonl').write_text(''.join(json.dumps(s)+'\n' for s in truth))
        if not (tmp_path/'result.json').exists():
            print((tmp_path/'runtime.log').read_text()[-10000:])
