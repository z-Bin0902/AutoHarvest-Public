"""Recorded-sensor software load test: production planner/tracker and real C8 dry-run plugin.
Recorded navigation is the observation trajectory, not a command-responsive plant.
Only the preview C8 feedback is simulated. Production motion admission is unchanged.
"""
import argparse
import json
import os
from pathlib import Path
import time
import rclpy
from rclpy.clock import Clock, ClockType
from pkg_can_transceiver_cpp.msg import CanFrame
from pkg_harvester_walk_runtime.ros_runtime import WalkingRuntime
from pkg_harvester_walk_runtime.core import DriveGate
from pkg_harvester_walk_runtime.visual import plan_pieces

class PreviewGate(DriveGate):
    def __init__(self, owner):
        super().__init__();self.owner=owner
    def step(self,now,left,right,actual_v,actual_w,*args,**kwargs):
        # Stop/re-enable concerns the virtual actuator, while planning/tracking
        # always receives the unmodified recorded navigation trajectory.
        if self.state == 'STOPPING':
            actual_v,actual_w=self.owner.preview_v,self.owner.preview_w
        return super().step(now,left,right,actual_v,actual_w,*args,**kwargs)

class WallStampedPublisher:
    def __init__(self,publisher, observe):
        self.publisher, self.observe = publisher, observe
    def publish(self,msg):
        msg.header.stamp=Clock(clock_type=ClockType.SYSTEM_TIME).now().to_msg()
        self.publisher.publish(msg)
        self.observe(msg.velocity)

class RecordedWalkingRuntime(WalkingRuntime):
    def __init__(self,out):
        self.out=out;self.preview_v=self.preview_w=0.;self.tx=[0]*8;self.steer=0;self.tx_time=-1.;self.hb=0
        self.control_rows=[];self.plan_rows=[];self.last_plan_id=-1;self.feedback_count=0
        super().__init__()
        if not self.simulated or not self.get_parameter('use_sim_time').value:
            raise RuntimeError('Recorded load requires simulated_inputs and use_sim_time')
        self.gate=PreviewGate(self)
        self.command_proofs = []
        self.command_pub=WallStampedPublisher(self.command_pub, self.command_proof)
        self.feedback_pub=self.create_publisher(CanFrame,'/c8/can_rx_preview',10)
        self.create_subscription(CanFrame,'/c8/can_tx_preview',self.preview_tx,10)
        self.feedback_timer=self.create_timer(.05,self.feedback,clock=Clock(clock_type=ClockType.STEADY_TIME))
        control=self.core.control_step
        def measured(*args,**kwargs):
            began=time.monotonic_ns();result=control(*args,**kwargs)
            self.control_rows.append(dict(mono_ns=began,ms=(time.monotonic_ns()-began)/1e6,
                left=result.get('v_left',0.),right=result.get('v_right',0.),lease=result.get('lease','')))
            return result
        self.core.control_step=measured
        (out/'walk_ready.json').write_text(json.dumps(dict(ready=True,recorded_observation=True,physical_can=False,source_pose_timeout_s=self.source_pose_timeout,source_map_timeout_s=self.source_map_timeout)))
    def preview_tx(self,msg):
        if not msg.is_extended or msg.dlc!=8:return
        if msg.id==0x18FF0360:self.tx=list(msg.data);self.tx_time=time.monotonic()
        elif msg.id==0x18FF0160:self.steer=msg.data[0]
    def feedback(self):
        enabled=time.monotonic()-self.tx_time<.25 and self.tx[4]>=2
        request=(self.tx[0]+256*self.tx[1])-(self.tx[2]+256*self.tx[3])
        self.preview_v=request/900. if enabled else 0.
        self.preview_w=(1 if self.steer==1 else -1 if self.steer==0x10 else 0)*self.preview_v/3.
        self.hb=(self.hb+1)%256;rpm=round(abs(self.preview_v)*100)
        stamp=Clock(clock_type=ClockType.SYSTEM_TIME).now().to_msg()
        for identifier,data in [
            (0x18FF0064,[0,0,0,0,0,63,0x40 if enabled else 0,0]),
            (0x18FF0164,[1 if self.preview_v>.01 else 2 if self.preview_v<-.01 else 0,self.hb,0,0,0,0xc3 if enabled else 0x80,0,0]),
            (0x18FF0364,[rpm&255,rpm>>8,0,0,0,0,0,1])]:
            msg=CanFrame();msg.header.stamp=stamp;msg.id=identifier;msg.is_extended=True;msg.dlc=8;msg.data=data
            self.feedback_pub.publish(msg);self.feedback_count+=1
    def receive_diagnostics(self,msg):
        # The dry-run hardware keeps its real wall-clock watchdog. Only this
        # diagnostic envelope is adapted to the observation clock for WalkRuntime.
        for item in msg.status:
            if item.name=='c8/control':
                values={v.key:v.value for v in item.values}
                if values.get('dry_run')!='true':
                    self.error='recorded load refuses physical C8';return
        msg.header.stamp=self.get_clock().now().to_msg()
        super().receive_diagnostics(msg)
    def command_proof(self, values):
        from pkg_harvester_walk_runtime.contracts import input_readiness
        wall = self.get_clock().now().nanoseconds
        pose_ok, map_ok = input_readiness(self.pose, self.map_stamp, wall, self.source_pose_timeout,
                                          self.source_map_timeout, self.map_grace_until_ns)
        result = self.result or {}
        plan = result.get('plan', {})
        self.command_proofs.append(dict(mono_ns=time.monotonic_ns(), command=list(values),
            gate=self.gate.state, input_ready=bool(pose_ok and map_ok and result.get('ready') and
                0 < result.get('local_stamp', 0) <= wall and wall-result['local_stamp'] < self.source_map_timeout*1e9),
            c8_ready=all(self.c8.get(k) == 'true' for k in ('armed','feedback_fresh','command_fresh','c8_auto_feedback'))
                and time.monotonic()-self.c8_time < .3,
            recording_ready=self.recording_ready(), executable_plan=bool(not plan.get('stop') and
                any(len(p.get('xy', ())) >= 2 for p in plan.get('path') or ()))))

    def publish_status(self):
        result=self.result
        if result and result['id']!=self.last_plan_id:
            self.last_plan_id=result['id']
            pieces=plan_pieces(result['plan'])
            self.plan_rows.append(dict(mono_ns=time.monotonic_ns(),id=result['id'],phase=result['state'],
                reason=result['reason'],plan_ms=result['plan_ms'],pieces=len(pieces),
                points=sum(len(p[2]) for p in pieces),ready=result['ready'],gate=self.gate.state,
                grid_shifts=result['grid_shifts'],local_stamp=result['local_stamp']))
        super().publish_status()
    def close(self):
        self.feedback_timer.cancel()
        final_gate=self.gate.state
        super().close()
        for name,rows in [('control_timing',self.control_rows),('planning_timing',self.plan_rows),('permitted_commands',self.command_proofs)]:
            (self.out/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
        (self.out/'walk_load_summary.json').write_text(json.dumps(dict(
            control_calls=len(self.control_rows),plans=len(self.plan_rows),feedback_frames=self.feedback_count,
            final_gate=final_gate,final_error=self.error,physical_can=False,
            recorded_trajectory_not_command_responsive=True),indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args,ros=p.parse_known_args()
    if os.environ.get('AUTOHAR_RECORDED_LOAD')!='1' or os.environ.get('ROS_LOCALHOST_ONLY')!='1' or int(os.environ.get('ROS_DOMAIN_ID','0'))<190:
        raise RuntimeError('Load adapter requires explicit isolated test environment')
    args.output.mkdir(parents=True,exist_ok=True);rclpy.init(args=ros);node=RecordedWalkingRuntime(args.output)
    try:rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        node.close();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
