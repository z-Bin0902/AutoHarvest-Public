"""Opt-in ROS adapters. Default transport publishes ONLY to mock topics.

The simulation transport preserves the existing controller, with its measured
software limitations. No physical transport, SocketCAN, heartbeat or DBC code.
"""
import json
import math
import time
import uuid
import signal

import rclpy
from rclpy.action import ActionClient
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Path, Odometry
from nav2_msgs.action import FollowPath
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import Trigger
import tf2_ros

from .arbiter import Arbiter, Command, Feedback
from .mission import Mission, Observation, create_tree
from .virgin_field import VirginConfig, preflight
from .vehicle import Vehicle


def _stamp(msg):
    return msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9


class SimulationGate(Node):
    def __init__(self):
        super().__init__('simulation_command_gate')
        self.mode=self.declare_parameter('transport','mock').value
        if self.mode not in ('mock','simulation'):raise ValueError('Only mock/simulation transports exist')
        if self.mode=='simulation' and not self.get_parameter('use_sim_time').value:
            raise ValueError('Simulation transport requires use_sim_time=true')
        self.vehicle=Vehicle()
        self.arbiter=Arbiter(max_speed=.5)
        self.session=uuid.uuid4().hex
        self.arbiter.claim('nav2',self.session)
        self.seq=0
        self.latest_twist=None;self.latest_header=None;self.lease=(False,-math.inf)
        self.joints=None;self.odom=None;self.stamps={}
        self.pause=False;self.estop=False;self.was_enabled=False
        self.last_header=None;self.last_tick=time.monotonic()
        self.last_output=None
        mock=self.mode=='mock'
        self.base_topic='/control_validation/mock/base_cmd' if mock else '/ackermann_steering_controller/reference_unstamped'
        self.header_topic='/control_validation/mock/header_cmd' if mock else '/header_lift_position_controller/commands'
        self.base_pub=self.create_publisher(Twist,self.base_topic,1)
        self.header_pub=self.create_publisher(Float64MultiArray,self.header_topic,1)
        self.status_pub=self.create_publisher(String,'/control_validation/gate_status',1)
        self.create_subscription(Twist,'/control_validation/nav_cmd_vel',self._twist,1)
        self.create_subscription(Float64MultiArray,'/control_validation/header_target',self._header,1)
        self.create_subscription(Bool,'/control_validation/enable',lambda m:setattr(self,'lease',(m.data,time.monotonic())),1)
        self.create_subscription(Bool,'/mission/pause',lambda m:setattr(self,'pause',m.data),1)
        self.create_subscription(Bool,'/mission/estop',lambda m:setattr(self,'estop',m.data),1)
        self.create_subscription(JointState,'/control_validation/mock/joint_states' if mock else '/joint_states',self._joints,1)
        self.create_subscription(Odometry,'/control_validation/mock/odometry' if mock else '/ackermann_steering_controller/odometry',self._odom,1)
        self.create_service(Trigger,'/control_validation/arm',self._arm)
        self.create_service(Trigger,'/control_validation/reset',self._reset)
        # Wall/steady timer: a stalled /clock must not stall the watchdog.
        self.timer=self.create_timer(.05,self._tick,clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _source_fresh(self,msg,key):
        stamp=_stamp(msg);now=self.get_clock().now().nanoseconds*1e-9
        if not math.isfinite(stamp) or not 0 <= now-stamp <= .5 or stamp <= self.stamps.get(key,-math.inf):
            return False
        self.stamps[key]=stamp
        return True

    def _joints(self,msg):
        if not self._source_fresh(msg,'joints'):return
        try:
            h=msg.position[msg.name.index('header_lift_joint')]
            vr=msg.velocity[msg.name.index('drive_fr_joint')]
            vl=msg.velocity[msg.name.index('drive_fl_joint')]
            self.joints=(time.monotonic(),h,(vr+vl)*self.vehicle.drive_radius/2)
        except (ValueError,IndexError):self.arbiter.fault='JOINT_FIELDS_MISSING'

    def _odom(self,msg):
        if self._source_fresh(msg,'odom'):
            self.odom=(time.monotonic(),msg.twist.twist.angular.z)

    def _feedback(self):
        if self.joints is None or self.odom is None:return None
        jt,h,v=self.joints;ot,w=self.odom
        return Feedback(min(jt,ot),v,w,h)

    def _twist(self,msg):
        v,w=msg.linear.x,msg.angular.z
        if not all(math.isfinite(x) for x in (v,w,msg.linear.y,msg.linear.z,msg.angular.x,msg.angular.y)):
            self.arbiter.fault='NONFINITE_TWIST';return
        unsupported=(abs(msg.linear.y)>1e-9 or abs(msg.linear.z)>1e-9 or
                     abs(msg.angular.x)>1e-9 or abs(msg.angular.y)>1e-9 or
                     (abs(v)<1e-8 and abs(w)>1e-8))
        if unsupported:self.arbiter.fault='UNSUPPORTED_TWIST';return
        self.latest_twist=(time.monotonic(),v,w/v if abs(v)>=1e-8 else 0.0)

    def _header(self,msg):
        if len(msg.data)!=1:self.arbiter.fault='HEADER_FIELDS';return
        self.latest_header=(time.monotonic(),msg.data[0])

    def _arm(self,request,response):
        response.success=not self.estop and not self.pause and self.arbiter.arm(self._feedback(),time.monotonic())
        if response.success:
            self.latest_twist=None;self.lease=(False,-math.inf)
        response.message='ARMED; fresh mission lease and commands required' if response.success else 'Require fresh stopped feedback, clear guards and reset fault'
        return response

    def _reset(self,request,response):
        response.success=self.arbiter.reset(self._feedback(),time.monotonic(),not self.estop)
        self.latest_twist=None;self.lease=(False,-math.inf)
        response.message='Reset leaves gate DISARMED' if response.success else 'Reset refused'
        return response

    def _tick(self):
        now=time.monotonic();fb=self._feedback()
        enabled=self.lease[0] and 0<=now-self.lease[1]<=.3
        if self.was_enabled and self.lease[0] and not enabled:self.arbiter.fault='MISSION_LEASE_LOST'
        self.was_enabled=enabled
        if self.count_publishers(self.base_topic)>1 or self.count_publishers(self.header_topic)>1:
            self.arbiter.fault='DUPLICATE_OUTPUT_PUBLISHER'
        if self.count_publishers('/control_validation/nav_cmd_vel')>1:
            self.arbiter.fault='DUPLICATE_COMMAND_SOURCE'
        header_fresh=self.latest_header is not None and 0<=now-self.latest_header[0]<=.3
        if enabled and not header_fresh:self.arbiter.fault='HEADER_REQUEST_TIMEOUT'
        if header_fresh:
            if not enabled:
                stamp,v,k=now,0.0,0.0
            elif self.latest_twist is not None:
                stamp,v,k=self.latest_twist
            else:
                stamp,v,k=-math.inf,0.0,0.0
            if enabled and not 0<=now-stamp<=.3:
                self.arbiter.fault='COMMAND_TIMEOUT'
            else:
                # Conservative radius for the retained installed single-track
                # controller. Exact two-track joint targets are CPU/mock only.
                if self.mode=='simulation':k=max(-1/6.5,min(1/6.5,k))
                self.seq+=1
                self.arbiter.submit(Command('nav2',self.session,self.seq,stamp,v,k,self.latest_header[1]),now)
        out=self.arbiter.step(fb,now,enabled,self.pause,self.estop)
        self.last_output=out
        twist=Twist();twist.linear.x=out.speed;twist.angular.z=out.yaw_rate
        self.base_pub.publish(twist)
        if fb is not None and self.arbiter._feedback_ok(fb,now):
            if self.last_header is None:self.last_header=fb.header
            step=.5*min(.1,max(0,now-self.last_tick))
            self.last_header+=max(-step,min(step,out.header-self.last_header))
            h=Float64MultiArray();h.data=[self.last_header];self.header_pub.publish(h)
        self.last_tick=now
        status=String();status.data=json.dumps(dict(
            transport=self.mode,armed=self.arbiter.armed,state=out.state,reason=out.reason,
            stopped=out.stopped_confirmed,feedback_fresh=self.arbiter._feedback_ok(fb,now),
            header=fb.header if fb and math.isfinite(fb.header) else None,
            header_source_monotonic=fb.stamp if fb else None,
            controller_geometry_exact=False if self.mode=='simulation' else None,
            physical_stop_verified=False))
        self.status_pub.publish(status)

    def stop(self):
        self.arbiter.armed=False
        self.base_pub.publish(Twist())


class GuardedMission(Node):
    def __init__(self):
        super().__init__('guarded_coverage')
        p=self.declare_parameter
        self.mode=p('transport','mock').value
        if self.mode not in ('mock','simulation'):raise ValueError('Only mock/simulation transports exist')
        if self.mode=='simulation' and not self.get_parameter('use_sim_time').value:
            raise ValueError('Simulation transport requires use_sim_time=true')
        self.frame=p('frame_id','map').value
        self.robot_frame=p('robot_frame','front_drive_axle').value
        # The task is an initially unharvested field, never an inset empty course.
        field=VirginConfig(origin_x=p('field.origin_x',-20.0).value,
                           origin_y=p('field.origin_y',-1.425).value,
                           length=p('field.length',80.0).value,width=p('field.width',23.5).value,
                           angle=p('field.angle',0.0).value,
                           safety_margin=p('boundary.clearance',0.1).value)
        self.preflight=preflight(field)
        # No executable main-car virgin-field plan currently passes. Keep the
        # tested action adapter dormant; there is deliberately no fallback route.
        self.mission=None
        self.paused=False;self.estop=False;self.status=None;self.status_rx=-math.inf
        self.started=False;self.shutting_down=False;self.handles={};self.cancel_sent=set()
        self.ac=ActionClient(self,FollowPath,'/control_validation/mock/follow_path' if self.mode=='mock' else '/follow_path')
        self.tf=tf2_ros.Buffer();self.listener=tf2_ros.TransformListener(self.tf,self)
        self.header_pub=self.create_publisher(Float64MultiArray,'/control_validation/header_target',1)
        self.enable_pub=self.create_publisher(Bool,'/control_validation/enable',1)
        self.status_pub=self.create_publisher(String,'/control_validation/mission_status',1)
        self.path_pub=self.create_publisher(Path,'/control_validation/path',1)
        self.create_subscription(String,'/control_validation/gate_status',self._status,1)
        self.create_subscription(Bool,'/mission/pause',lambda m:setattr(self,'paused',m.data),1)
        self.create_subscription(Bool,'/mission/estop',lambda m:setattr(self,'estop',m.data),1)
        self.observation=None
        self.tree=None
        self.timer=self.create_timer(.2,self._tick,clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _status(self,msg):
        try:
            status=json.loads(msg.data)
            if status.get('transport')!=self.mode:raise ValueError('transport mismatch')
            self.status=status;self.status_rx=time.monotonic()
        except (ValueError,TypeError):
            if self.mission is not None:self.mission.fail('GATE_STATUS_INVALID')

    def _path(self,poses):
        path=Path();path.header.frame_id=self.frame
        for x,y,a in poses:
            p=PoseStamped();p.header.frame_id=self.frame;p.pose.position.x=float(x);p.pose.position.y=float(y)
            p.pose.orientation.z=math.sin(a/2);p.pose.orientation.w=math.cos(a/2);path.poses.append(p)
        return path

    def _cancel(self,token):
        handle=self.handles.get(token)
        if handle is None or token in self.cancel_sent:return
        self.cancel_sent.add(token)
        def ack(future):
            try:self.mission.action.acknowledged(token,bool(future.result().goals_canceling))
            except Exception:self.mission.fail('CANCEL_CALLBACK_ERROR')
        handle.cancel_goal_async().add_done_callback(ack)

    def _send(self,token,poses):
        goal=FollowPath.Goal();goal.path=self._path(poses)
        goal.controller_id='FollowPath';goal.goal_checker_id='goal_checker'
        self.path_pub.publish(goal.path)
        def accepted(future):
            try:
                handle=future.result()
                yes=handle is not None and handle.accepted
                decision=self.mission.action.accepted(token,yes,time.monotonic())
                if yes:
                    self.handles[token]=handle
                    handle.get_result_async().add_done_callback(lambda f:self._result(token,f))
                    if decision=='CANCEL' or self.shutting_down:self._cancel(token)
            except Exception:self.mission.fail('GOAL_CALLBACK_ERROR')
        self.ac.send_goal_async(goal).add_done_callback(accepted)

    def _result(self,token,future):
        try:
            status=future.result().status
            name={4:'SUCCEEDED',5:'CANCELED',6:'ABORTED'}.get(status,'UNKNOWN_RESULT')
            self.mission.action.result(token,name)
        except Exception:self.mission.fail('RESULT_CALLBACK_ERROR')
        finally:
            self.handles.pop(token,None);self.cancel_sent.discard(token)

    def _tick(self):
        if self.shutting_down:return
        if self.mission is None:
            self.enable_pub.publish(Bool(data=False))
            s=String();s.data=json.dumps(dict(state='PLANNING_INFEASIBLE',
                                             transport=self.mode,enabled=False,
                                             preflight=self.preflight))
            self.status_pub.publish(s)
            return
        now=time.monotonic();st=self.status or {}
        good=(now-self.status_rx<=.3 and st.get('feedback_fresh',False) and st.get('armed',False) and st.get('state')!='FAULT')
        try:
            t=self.tf.lookup_transform(self.frame,self.robot_frame,Time())
            age=self.get_clock().now().nanoseconds*1e-9-_stamp(t)
            if not 0<=age<=.5:raise ValueError('stale TF')
            q=t.transform.rotation
            yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
            pose=(t.transform.translation.x,t.transform.translation.y,yaw)
            pose_rx=now-age
        except Exception:
            pose=(0.0,0.0,0.0);pose_rx=-math.inf
        if not self.started:
            if good and math.isfinite(pose_rx) and self.ac.server_is_ready():self.started=True
            else:
                self.enable_pub.publish(Bool(data=False))
                s=String();s.data=json.dumps(dict(state='WAIT_ARM_FEEDBACK_TF_ACTION',transport=self.mode));self.status_pub.publish(s)
                return
        if not self.ac.server_is_ready():self.mission.fail('ACTION_SERVER_LOST')
        header=st.get('header')
        header_stamp=st.get('header_source_monotonic')
        self.observation=Observation(now,pose,pose_rx,header if header is not None else float('nan'),
                                     header_stamp if header_stamp is not None else -math.inf,
                                     st.get('stopped',False),good,self.paused,self.estop)
        self.tree.tick()
        out=self.mission.output
        h=Float64MultiArray();h.data=[out['header']];self.header_pub.publish(h)
        self.enable_pub.publish(Bool(data=out['enabled']))
        if out['cancel']:self._cancel(self.mission.action.token)
        if out['send']:self._send(*out['send'])
        s=String();s.data=json.dumps({k:v for k,v in out.items() if k not in ('send','cancel')});self.status_pub.publish(s)

    def stop(self):
        self.shutting_down=True
        self.enable_pub.publish(Bool(data=False))
        if self.mission is None:return
        self.mission.action.cancel(time.monotonic(),'shutdown')
        self._cancel(self.mission.action.token)


def _run(kind,args=None):
    rclpy.init(args=args,signal_handler_options=SignalHandlerOptions.NO);node=None
    stopping=False
    def request_stop(signum,frame):
        nonlocal stopping
        stopping=True
    prior={sig:signal.signal(sig,request_stop) for sig in (signal.SIGINT,signal.SIGTERM)}
    try:
        node=kind()
        while rclpy.ok() and not stopping:rclpy.spin_once(node,timeout_sec=.1)
    except KeyboardInterrupt:pass
    finally:
        if node is not None:
            if rclpy.ok():
                node.stop()
                # Drain our pending acceptance/cancel/result callbacks only.
                deadline=time.monotonic()+3
                while isinstance(node,GuardedMission) and node.mission is not None and rclpy.ok() and time.monotonic()<deadline and node.mission.action.phase not in ('IDLE','FAILED'):
                    rclpy.spin_once(node,timeout_sec=.05)
                if isinstance(node,GuardedMission) and node.mission is not None and node.mission.action.phase!='IDLE':
                    node.get_logger().warning('Action terminal state unconfirmed at exit; gate lease expires independently')
            node.destroy_node()
        rclpy.try_shutdown()
        for sig,handler in prior.items():signal.signal(sig,handler)


def gate_main(args=None):_run(SimulationGate,args)
def mission_main(args=None):_run(GuardedMission,args)
