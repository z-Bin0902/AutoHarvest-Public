"""Formal walking loop: current semantic deltas + fused pose -> tracks -> C8.

Planning runs in its own process (planning_process) and only produces plans; an I/O thread exchanges
inputs/plans with it. The 20 Hz command timer runs the pursuit controller
on the latest pose and plan: a plan older than its lease is still tracked while the speed is brought down
at the deceleration limit (no zero jumps, no command gaps); past the planner timeout the gate faults.
A manual override (/walk/manual_override, e.g. walk_teleop) makes the runtime release the command topic;
it never resumes by itself afterwards. Heavy perception lives in other processes.
"""
from collections import deque
from pathlib import Path
import os
import json
import math
import threading
import time
import traceback
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from diagnostic_msgs.msg import DiagnosticArray
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger, SetBool
from autohar_planning_core.walking import CommandCore, executable_plan
from .core import DriveGate, assets
from .planning_process import PlanningProcess
from .fault_recording import FaultRecorder
from .storage import configure_environment, output_path
from .contracts import encode_walk_semantic, DELTA, delta_message, decode_delta, navigation_pose, stamp_ns, valid_stamp, input_readiness, pose_availability
from .visual import Monitor


class WalkingRuntime(Node):
    def __init__(self):
        configure_environment()
        super().__init__('walk_runtime')
        config, self.vehicle = assets()
        visual = self.declare_parameter('visual_harvested','').value     # '' = planning.map.visual_harvested
        if visual:
            if visual not in ('crop','label'):
                raise ValueError('invalid visual_harvested policy')
            config['planning']['map'] = dict(config['planning'].get('map',{}),visual_harvested=visual)
        self.visual_harvested = config['planning'].get('map',{}).get('visual_harvested','label')
        self.surveyed_boundary = self.declare_parameter('surveyed_boundary', '').value
        target = self.declare_parameter('field_target_lla', '').value
        if target:
            from .field_maps import datum
            config['field_mission'] = dict(config.get('field_mission', {}), target_lla=datum(json.loads(target)))
        self.mission_mode = self.declare_parameter('mission','whole_field').value
        if self.mission_mode not in ('whole_field','first_corner'):
            raise ValueError('invalid mission mode')
        root = self.declare_parameter('diagnostics_root',os.environ.get('AUTOHAR_DIAGNOSTICS_ROOT','auto')).value
        root = str(output_path(root, 'diagnostics'))
        self.diagnostics = FaultRecorder(root, dict(planning=config,vehicle=self.vehicle,mission=self.mission_mode,
            surveyed_boundary=self.surveyed_boundary))
        self.core = CommandCore(config, self.vehicle)              # control half (this process)
        field_map_dir = self.declare_parameter('field_map_dir','').value
        if field_map_dir:
            field_map_dir = str(output_path(field_map_dir))
        try:
            self.planning = PlanningProcess(config, self.vehicle, self.mission_mode, field_map_dir, self.surveyed_boundary)
        except Exception:
            self.diagnostics.exception('planner_start',traceback.format_exc())
            self.diagnostics.close()
            raise
        self.diagnostics.request_planner = self.request_diagnostic_snapshot
        self.whole_field = self.mission_mode == 'whole_field'
        self.resume_requested = False
        self.state_file = self.declare_parameter('state_file','').value
        if self.state_file:
            self.state_file = str(output_path(self.state_file, directory=False))
        self.restore_pending = self.declare_parameter('resume_job',False).value
        existing_job = bool(self.state_file and Path(self.state_file).is_file())
        if self.restore_pending != existing_job:
            raise ValueError('resume_job requires an existing state_file; a fresh job requires a new file')
        self.last_save = 0.
        self.reference_sent = None
        self.gate = DriveGate()
        self.require_recording = self.declare_parameter('require_recording',False).value
        self.recording = {};self.recording_received = -1.
        self.create_subscription(String,'/walk/recording',self.receive_recording,10)
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.pending = deque(maxlen=128)
        self.pose = None
        self.map_stamp = 0
        self.hold_wall_ns = 0
        self.map_grace_until_ns = 0
        self.frame = None
        self.chain = None
        self.result = None
        self.error = ''
        self.paused = self.estop = False
        self.c8 = {}
        self.c8_time = -1.
        self.c8_stamp = 0
        self.request = None
        self.manual_release = dict(state='not_requested',reason='')
        self.release_stopped_since = None
        self.completed = False
        self.seen_corner = False
        self.initial_yaw = None
        self.edge_since = None
        self.last_status = 0.
        # The first stamped input anchors planning time, even when /clock starts at zero.
        self.epoch = None
        self.map_epoch = None
        self.stop_at_corner = self.declare_parameter('stop_after_first_corner',True).value
        self.auto_start = self.declare_parameter('auto_start',False).value
        self.simulated = self.declare_parameter('simulated_inputs',False).value
        if self.auto_start and not self.simulated:
            raise ValueError('auto_start is only permitted with simulated inputs')
        self.source_pose_timeout = 1.
        self.source_map_timeout = config['timing']['map_stale_s']
        self.plan_timeout = float(config['timing'].get('plan_timeout_s',2.))
        self.plan_fault = float(config['timing'].get('plan_fault_s',10.))
        self.command_pub = self.create_publisher(JointState,'/c8_track_controller/commands',1)
        self.manual = False
        self.create_subscription(Bool,'/walk/manual_override',self.manual_override,
                                 QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.status_pub = self.create_publisher(String,'/walk/status',10)
        self.harvest_pub = self.create_publisher(PointCloud2,'/walk/harvested_delta',10)
        self.harvest_map_pub = self.create_publisher(PointCloud2,'/walk/harvested_map',
            QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.progress_pub = self.create_publisher(PointCloud2,'/walk/progress_map',
            QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.last_harvest_publish = 0.
        self.create_subscription(String,'/semantic_navigation/poses',self.receive_pose,qos_profile_sensor_data)
        self.create_subscription(PointCloud2,'/semantic_mapping/delta',self.receive_map,10)
        self.create_subscription(DiagnosticArray,'/diagnostics',self.receive_diagnostics,10)
        self.create_subscription(Bool,'/mission/pause',lambda m:setattr(self,'paused',m.data),1)
        self.create_subscription(Bool,'/mission/estop',self.receive_estop,10)
        self.create_service(Trigger,'/walk/start',self.start)
        self.create_service(Trigger,'/walk/stop',self.stop)
        self.enable = self.create_client(SetBool,'/c8/enable')
        self.release = self.create_client(Trigger,'/c8/release')
        self.reset_can = self.create_client(Trigger,'/c8/reset_can_fault')
        self.monitor = Monitor(self,self.vehicle)
        self.worker = threading.Thread(target=self.work,name='walking-planner',daemon=True)
        self.worker.start()
        self.create_timer(.05,self.tick)
        self.create_timer(.5,self.publish_monitor)

    def request_diagnostic_snapshot(self, directory):
        if not self.planning.alive():
            raise RuntimeError('planning process exited; only received observations and last plan are available')
        self.planning.send('diagnostic',str(directory),self.frame)

    def capture_exception(self, source):
        self.diagnostics.exception(source,traceback.format_exc(),dict(
            frame=self.frame,pose=self.pose,map_stamp_ns=self.map_stamp,epoch=self.epoch))

    def manual_override(self, msg):
        """Manual teleoperation takes the C8 command topic: halt, disable, release the publisher."""
        if msg.data and not self.manual:
            self.manual = True
            self.gate.halt('manual_override')
            self.call_enable(False)
            if self.command_pub is not None:
                self.destroy_publisher(self.command_pub)
                self.command_pub = None
        elif not msg.data and self.manual:
            self.manual = False
            self.command_pub = self.create_publisher(JointState,'/c8_track_controller/commands',1)

    def receive_estop(self, msg):
        self.estop = msg.data
        if not self.estop:
            return
        # A delivered stop pulse must survive a release before the next 20 Hz tick.
        self.auto_start = False
        if self.manual or self.gate.state == 'FAULT':
            return
        self.gate.halt(self.c8.get('can_fault') or 'estop')
        self.output = (0., 0.)
        self.publish_tracks()
        self.call_enable(False)

    def receive_recording(self, msg):
        try:
            self.recording=json.loads(msg.data);self.recording_received=time.monotonic()
        except (ValueError,TypeError):
            self.recording={}

    def recording_ready(self):
        if not self.require_recording:return True
        state=self.recording.get('state')
        continuing=self.gate.state in ('RUNNING','HOLD','ACK','ARMING','STOPPING')
        handshake = (state == 'recording_idle_tx' and getattr(self, 'simulated', False)
                     and self.gate.state in ('IDLE', 'STOPPING', 'ARMING', 'ACK'))
        return time.monotonic()-self.recording_received<2. and (state=='recording' or handshake or (continuing and state=='recording_with_gaps'))

    def start(self, request, response):
        if self.manual:
            response.success, response.message = False, 'manual override active (teleop owns the tracks)'
        elif self.manual_release['state'] in ('waiting_for_stop','requesting','waiting_for_confirmation'):
            response.success, response.message = False, 'manual release still pending; check /walk/status'
        elif self.estop or self.paused or self.request is not None:
            response.success, response.message = False, 'paused, estop or service request pending'
        elif self.gate.state in ('RUNNING','HOLD','STOPPING','ARMING','ACK'):
            response.success, response.message = False, 'mission already active'
        elif getattr(self, 'surveyed_boundary', '') and not ((self.result or {}).get('surveyed_boundary') or {}).get('alignment_confirmed'):
            response.success, response.message = False, 'surveyed_alignment_unconfirmed; preview only until coordinate alignment is verified'
            self.get_logger().warning(response.message)
        elif not self.recording_ready():
            response.success, response.message = False, 'automatic recording is not ready; check recording output/storage'
        elif self.error:
            response.success, response.message = False, self.error+'; restart after correcting input contract'
        elif self.c8.get('can_fault'):
            self.auto_start = False
            self.output = (0., 0.)
            self.gate.halt(self.c8['can_fault'])
            if self.c8['can_fault'] != 'CAN_bus_off' or not self.reset_can.service_is_ready():
                response.success, response.message = False, 'CAN fault not ready for operator reset'
            else:
                self.request = self.reset_can.call_async(Trigger.Request())
                def reset_complete(future):
                    self.request = None
                    try:
                        reply = future.result()
                        if reply.success:
                            self.manual_release = dict(
                                state='waiting_for_confirmation', reason=reply.message,
                                deadline=time.monotonic()+10.)
                        else:
                            self.manual_release = dict(state='failed',reason=reply.message)
                            self.get_logger().error('CAN operator reset rejected: '+reply.message)
                    except Exception:
                        self.capture_exception('can_operator_reset')
                    # Never call enable here. A second operator start is required
                    # after fresh feedback confirms the explicit manual release.
                self.request.add_done_callback(reset_complete)
                response.success, response.message = True, (
                    'CAN reset requested only; check manual_release=confirmed, then call /walk/start again')
        else:
            self.completed = self.seen_corner = False
            self.initial_yaw = self.pose['pose'][2] if self.pose else None
            self.edge_since = None
            self.resume_requested = True
            self.gate.start(time.monotonic())
            response.success, response.message = True, 'zero/feedback/automatic handshake started'
        return response

    def stop(self, request, response):
        if self.manual:
            response.success, response.message = False, 'manual override owns the tracks'
            return response
        self.gate.halt('operator_stop')
        self.finish_automatic()
        response.success, response.message = True, 'stopping, then explicit manual release; check /walk/status'
        return response

    def finish_automatic(self):
        """An explicit end returns to the lever; pause, faults and reversals retain zero hold."""
        self.output = (0.,0.)
        self.auto_start = False
        if self.manual_release['state'] not in ('waiting_for_stop','requesting','waiting_for_confirmation'):
            self.manual_release = dict(state='waiting_for_stop',reason='waiting_for_fresh_stationary_feedback',
                                       deadline=time.monotonic()+10.)
            self.release_stopped_since = None
        self.call_enable(False)

    def process_manual_release(self):
        state = self.manual_release['state']
        if state not in ('waiting_for_stop','requesting','waiting_for_confirmation'):
            return
        self.output = (0.,0.)
        now = time.monotonic()
        failure = ('manual_release_cancelled_by_override_or_estop' if self.manual or self.estop
                   else 'manual_release_timeout' if now >= self.manual_release['deadline'] else '')
        if failure:
            self.manual_release.update(state='failed',reason=failure)
            self.get_logger().error(failure+'; manual mode is not confirmed')
            return
        fresh = now-self.c8_time < .3 and self.c8.get('feedback_fresh') == 'true'
        if state == 'waiting_for_confirmation':
            if (fresh and self.c8.get('armed') == 'false'
                    and self.c8.get('mode_byte_sent') == '0'
                    and all(self.c8.get(key) == 'false' for key in
                            ('c8_auto_feedback','c8_remote_selected','c8_stop_latched'))):
                self.manual_release.update(state='confirmed',reason='c8_manual_feedback_confirmed')
                self.get_logger().info('C8 manual mode confirmed after explicit release')
            return
        if state == 'requesting':
            return
        if (self.request is not None or getattr(self,'pending_disable',False) or not fresh
                or self.c8.get('armed') != 'false' or self.c8.get('drive_rpm_unsigned') != '0'):
            self.release_stopped_since = None
            return
        if self.release_stopped_since is None:
            self.release_stopped_since = now
        if now-self.release_stopped_since < self.gate.stop_confirm:
            return
        if not self.release.service_is_ready():
            self.manual_release['reason'] = 'c8_release_service_unavailable'
            return
        self.manual_release.update(state='requesting',reason='sending_explicit_manual_release')
        self.request = self.release.call_async(Trigger.Request())
        def complete(future):
            self.request = None
            try:
                reply = future.result()
                if self.manual_release['state'] == 'requesting':
                    self.manual_release.update(
                        state='waiting_for_confirmation' if reply.success else 'failed',
                        reason=reply.message)
                    if not reply.success:
                        self.get_logger().error('C8 manual release rejected: '+reply.message)
            except Exception:
                self.manual_release.update(state='failed',reason='c8_manual_release_service_failed')
                self.capture_exception('c8_manual_release')
            if getattr(self,'pending_disable',False):
                self.pending_disable = False
                self.call_enable(False)
        self.request.add_done_callback(complete)

    def receive_pose(self, msg):
        try:
            data = navigation_pose(json.loads(msg.data),self.vehicle)
            now = self.get_clock().now().nanoseconds
            with self.lock:
                previous = self.pose['stamp'] if self.pose else 0
                if not valid_stamp(data['stamp'],now,previous,self.source_pose_timeout):
                    return
                if self.frame and data['frame'] != self.frame:
                    raise ValueError('map/pose frame changed')
                if self.chain is not None and data['chain'] != self.chain:
                    # Same frame and RTK origin: a localization reset is a pose jump, not a new map. The harvest
                    # history already refuses to bridge jumps; the planner continues on the same grid.
                    self.chain_resets = getattr(self,'chain_resets',0)+1
                self.frame, self.chain = data['frame'], data['chain']
                if data['valid'] and data['nav_mode'] == 'imu_bridge':
                    fix_stamp = data['gnss_fix_stamp_ns']
                    deadline = data['imu_bridge_until_ns']
                    if (0 < fix_stamp <= now < deadline and 0 < self.map_stamp <= now
                            and fix_stamp - self.map_stamp < self.source_map_timeout * 1e9):
                        # Only a map fresh at the last absolute fix gets the fixed outage deadline.
                        # Retain it through fusion recovery until new map updates arrive.
                        self.map_grace_until_ns = max(self.map_grace_until_ns, deadline)
                if self.epoch is None:
                    self.epoch = data['stamp']/1e9
                self.pose = data
                self.pose_issue = ''
        except (ValueError,KeyError,TypeError) as exc:
            # Short windows after start or a reset cannot give a velocity yet: keep the last pose (it ages out
            # and the gate stops for it) instead of latching a fault -- localization may be degraded, not broken.
            if 'two timestamped poses' in str(exc) or 'pose discontinuity' in str(exc):
                self.pose_issue = str(exc)
            else:
                self.error = 'navigation_contract: '+str(exc)
                self.capture_exception('navigation_contract')

    def receive_map(self, msg):
        try:
            now, stamp = self.get_clock().now().nanoseconds, stamp_ns(msg.header.stamp)
            if not valid_stamp(stamp,now,self.map_stamp,self.source_map_timeout):
                return
            rows = decode_delta(msg)
            with self.lock:
                if self.frame and msg.header.frame_id != self.frame:
                    raise ValueError('semantic map frame mismatch')
                if len(self.pending) == self.pending.maxlen:
                    raise ValueError('delta queue overflow; map resynchronization required')
                self.frame = msg.header.frame_id
                if len(rows):
                    if self.map_epoch is None:
                        self.map_epoch = stamp/1e9 - float(rows['observed_s'].max())
                    if self.epoch is None:
                        self.epoch = self.map_epoch
                    # Keep pose, sweep, observation and regularization times on one fixed clock.
                    rows['observed_s'] += self.map_epoch - self.epoch
                self.pending.append((rows,stamp))
                self.map_stamp = stamp
            self.diagnostics.observation(rows,stamp,msg.header.frame_id)
        except (ValueError,TypeError) as exc:
            self.error = 'map_contract: '+str(exc)
            self.capture_exception('map_contract')

    def receive_diagnostics(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        if not valid_stamp(stamp,self.get_clock().now().nanoseconds,self.c8_stamp,.3):
            return
        for status in msg.status:
            if status.name == 'c8/control':
                self.c8 = {v.key:v.value for v in status.values}
                if self.simulated and self.c8.get('dry_run') != 'true':
                    self.error = 'simulated inputs must never control physical CAN'
                self.c8['reason'] = status.message
                self.c8_time = time.monotonic()
                self.c8_stamp = stamp

    def work(self):
        """I/O thread: send inputs to the planning process, receive one plan per tick (queues release the GIL)."""
        try:
            last_harvest = 0.
            while not self.done.wait(.08):
                if not self.planning.alive():
                    raise RuntimeError('planning process exited')
                with self.lock:
                    if self.epoch is None:
                        continue
                    pose = self.pose
                    updates = list(self.pending)
                    self.pending.clear()
                    map_stamp = self.map_stamp
                reference = pose.get('geodetic_origin') if pose else None
                if reference is not None and reference != self.reference_sent:
                    if self.reference_sent is not None:
                        raise ValueError('navigation GNSS datum changed during the job')
                    self.planning.send('reference', reference)
                    self.reference_sent = reference
                if self.restore_pending and pose and self.frame:
                    self.planning.send('restore',self.state_file,self.frame)
                    self.restore_pending = False
                if self.resume_requested:
                    self.planning.send('resume')
                    self.resume_requested = False
                result = self.result
                if result and result['plan'].get('maneuver'):
                    self.planning.send('seg',result['id'],int(result['plan']['maneuver'].get('seg',0)))
                ground = pose['z'] if pose else None
                deltas = [(rows,stamp/1e9-self.epoch,ground) for rows,stamp in updates]
                now = self.get_clock().now().nanoseconds
                pose_ok, map_ok = input_readiness(
                    pose, map_stamp, now, self.source_pose_timeout,
                    self.source_map_timeout, self.map_grace_until_ns)
                harvest = bool(self.frame) and time.monotonic()-last_harvest >= 1.
                started = time.monotonic()
                requested_ns = time.monotonic_ns()
                self.planning.send('tick',now/1e9-self.epoch,deltas,pose['pose'] if pose else None,
                                   pose['v'] if pose else 0.,pose_ok,map_ok,
                                   self.gate.state not in ('IDLE','FAULT','COMPLETE'),harvest,
                                   pose['stamp']/1e9-self.epoch if pose else None, requested_ns)
                reply = None
                while not self.done.is_set():
                    reply = self.planning.receive(.2)
                    if reply is None:
                        if not self.planning.alive():
                            raise RuntimeError('planning process exited')
                        continue
                    if reply[0] == 'diagnostic_error':
                        self.diagnostics.planner_unavailable(*reply[1:])
                        reply = None
                        continue
                    if reply[0] == 'error':
                        raise RuntimeError(reply[1])
                    if reply[0] == 'plan':
                        break
                if reply is None:
                    return
                received_ns = time.monotonic_ns()
                _, plan_id, plan, info, h = reply
                timing = dict(info.get('timing',{}))
                timing['round_trip_ms'] = (received_ns-requested_ns)/1e6
                if timing.get('response_ready_mono_ns') is not None:
                    timing['response_delivery_ms'] = (received_ns-timing['response_ready_mono_ns'])/1e6
                local_stamp = info['local_observed_s']
                corridor_stamp = info['corridor_observed_s']
                self.result = dict(id=plan_id,plan=plan,ready=pose_ok and info['local_map_ready'],state=info['state'],history_ready=info['history_ready'],
                                   local_stamp=round((self.epoch+local_stamp)*1e9) if local_stamp is not None else 0,
                                   corridor_stamp=round((self.epoch+corridor_stamp)*1e9) if corridor_stamp is not None else 0,
                                   grid_shifts=info['grid_shifts'],surveyed_boundary=info.get('surveyed_boundary'),
                                   reason=info['reason'],local=info.get('local'),native=info.get('native'),field=info['field'],plan_ms=info['plan_ms'],
                                   started=started,finished=time.monotonic(),timing=timing)
                self.diagnostics.plan(self.result)
                native = info.get('native') or ''
                if native and not native.startswith('c++') and not getattr(self, 'native_warned', False):
                    # the field flow is tuned and verified on the C++ planner (scripts/build_planner_native.sh)
                    self.native_warned = True
                    self.get_logger().error('Planner runs the Python reference, not C++: ' + native)
                if h is not None:
                    last_harvest = time.monotonic()
                    self.publish_harvest(*h)
                if self.state_file and self.result['history_ready'] and pose and not self.restore_pending and time.monotonic()-self.last_save > 5:
                    self.save_history()
        except Exception:
            self.error = 'planner_worker_failed: '+traceback.format_exc().splitlines()[-1]
            self.capture_exception('planner_worker')

    def publish_harvest(self, changed, all_keys, semantic, progress=None):
        cell = self.planning.cell
        stamp = self.get_clock().now()
        # Wire timestamps use the observing mapper's origin once it is known.
        wire_epoch = self.map_epoch if self.map_epoch is not None else self.epoch
        observed = stamp.nanoseconds/1e9 - wire_epoch
        rows = np.zeros(len(changed),dtype=DELTA)
        rows['kx'],rows['ky'] = changed.T
        rows['x'],rows['y'] = (rows['kx']+.5)*cell,(rows['ky']+.5)*cell
        rows['semantic'],rows['layer'],rows['active'],rows['confidence'] = 2,1,1,1.
        rows['observed_s'] = observed
        self.harvest_pub.publish(delta_message(rows,stamp.to_msg(),self.frame))
        snapshot = np.zeros(len(all_keys),dtype=DELTA)
        snapshot['kx'],snapshot['ky'] = all_keys.T
        snapshot['x'],snapshot['y'] = (snapshot['kx']+.5)*cell,(snapshot['ky']+.5)*cell
        snapshot['semantic'] = encode_walk_semantic(semantic)
        snapshot['layer'],snapshot['active'],snapshot['confidence'] = 1,1,1.
        snapshot['observed_s'] = observed
        self.harvest_map_pub.publish(delta_message(snapshot,stamp.to_msg(),self.frame))
        if progress is not None:
            keys, classes = progress
            field = np.zeros(len(keys), dtype=DELTA)
            field['kx'], field['ky'] = keys.T
            field['x'], field['y'] = (keys.T+.5)*cell
            field['semantic'] = encode_walk_semantic(classes)
            field['layer'], field['active'], field['confidence'] = 1, 1, 1.
            # This is a prior/progress snapshot, not a fresh sensor observation.
            field['observed_s'] = -1e9
            self.progress_pub.publish(delta_message(field,stamp.to_msg(),self.frame))
        self.last_harvest_publish = time.monotonic()

    def save_history(self):
        self.planning.send('save',self.state_file,self.frame)
        self.last_save = time.monotonic()

    def call_enable(self, enabled):
        if self.request is not None:
            # A stop racing with enable must be sent once that request returns.
            if not enabled:
                self.pending_disable = True
            return
        if not self.enable.service_is_ready():
            if enabled:
                self.gate.halt('c8_enable_service_unavailable')
            return
        request = SetBool.Request()
        request.data = enabled
        self.request = self.enable.call_async(request)
        def complete(future):
            self.request = None
            try:
                reply = future.result()
                if enabled:
                    self.gate.response(reply.success,time.monotonic(),reply.message)
            except Exception:
                self.gate.halt('c8_service_failed')
                self.capture_exception('c8_service')
            if getattr(self,'pending_disable',False) or (enabled and self.gate.state == 'FAULT'):
                self.pending_disable = False
                self.call_enable(False)
        self.request.add_done_callback(complete)

    def guard(self):
        """Return True when protection or manual ownership preempts autonomous tracking."""
        if self.c8.get('can_fault'):
            self.auto_start = False
            self.output = (0., 0.)
            if self.gate.state != 'FAULT':
                self.gate.halt(self.c8['can_fault'])
                if not self.manual:
                    self.call_enable(False)
            return True
        if self.manual:
            return True
        if self.gate.state not in ('IDLE','FAULT','COMPLETE') and not self.recording_ready():
            self.gate.halt('automatic_recording_unavailable')
            self.call_enable(False)
            return True
        if self.error or self.paused or self.estop or self.count_publishers('/c8_track_controller/commands') > 1:
            if self.gate.state != 'FAULT':
                self.gate.halt(self.error or ('estop' if self.estop else 'pause_or_multiple_command_owners'))
                self.call_enable(False)
            return True
        return False

    def execute(self):
        if self.gate.state in ('IDLE','FAULT','COMPLETE'):
            return
        now, wall = time.monotonic(), self.get_clock().now().nanoseconds
        result, pose = self.result, self.pose
        pose_ok, map_ok = input_readiness(
            pose, self.map_stamp, wall, self.source_pose_timeout,
            self.source_map_timeout, self.map_grace_until_ns)
        local_stamp = result['local_stamp'] if result else 0
        local_fresh = 0 < local_stamp <= wall and wall-local_stamp < self.source_map_timeout*1e9
        ready = bool(result and result['ready'] and pose_ok and map_ok and local_fresh)
        if self.gate.state == 'HOLD':
            ready = (ready and self.hold_wall_ns < result['corridor_stamp'] <= wall and local_stamp > self.hold_wall_ns and result['started'] > self.gate.hold_started
                     and now-result['started'] <= self.core.plan_lease_s and executable_plan(result['plan']))
        fresh = (now-self.c8_time < .3 and self.c8.get('feedback_fresh') == 'true'
                 and self.c8.get('command_fresh') == 'true')
        plan_age = now-result['started'] if result else 0.
        # A late plan holds like a brief input outage: past the lease the controller has already slowed down, and the
        # vehicle waits at zero for a fresh plan. Only no plan for plan_fault_s latches a fault (as a 2 s fault, two
        # 1 s ticks in a row stopped a recorded replay; age counts from the previous tick's inputs).
        late = bool(result) and plan_age > self.plan_timeout
        ready = ready and not late
        if not ready or not fresh:
            self.unready = dict(plan_ready=bool(result and result['ready']), local_map_stamp=local_stamp,
                                post_hold_map=local_stamp>self.hold_wall_ns,
                                post_hold_corridor=bool(result and result['corridor_stamp']>self.hold_wall_ns), drive_rpm=self.c8.get('drive_rpm_unsigned'),
                                pose_age_s=round((wall-pose['stamp'])/1e9,3) if pose else None,
                                map_age_s=round((wall-self.map_stamp)/1e9,3), c8_age_s=round(now-self.c8_time,3),
                                feedback_fresh=self.c8.get('feedback_fresh'),command_fresh=self.c8.get('command_fresh'))
        # Control runs here on the latest pose: within the lease the last plan is tracked normally; an older
        # plan (slow corner search) is still tracked while slowing down. A stalled planner latches a fault.
        if self.gate.state != 'RUNNING':
            self.core.controller.v = self.core.controller.w = 0.
        command = dict(v_left=0.,v_right=0.)
        if result:
            command = self.core.control_step(wall/1e9-self.epoch,pose['pose'] if pose_ok else None,
                                             pose['v'] if pose else 0.,result['plan'],plan_age,pose_ok)
            self.last_command = command
        if result and plan_age > self.plan_fault:
            self.gate.halt('planner_timeout')
            self.call_enable(False)
        before = self.gate.state
        left,right,action = self.gate.step(now,command['v_left'],command['v_right'],
            pose['v'] if pose else 0.,pose['w'] if pose else 0.,ready,fresh,
            self.c8.get('armed')=='true',self.c8.get('c8_auto_feedback')=='true',
            self.c8.get('drive_rpm_unsigned')=='0',
            recording_confirmed=not self.require_recording or self.recording.get('state') != 'recording_idle_tx')
        if late and self.gate.state == 'HOLD':
            self.gate.reason = 'waiting_for_late_plan'
        if before!='HOLD' and self.gate.state=='HOLD':
            self.hold_wall_ns = wall
        if action:
            self.call_enable(action=='enable')
        self.output = (left,right)
        if result:
            field = result.get('field',{})
            if field.get('blocked'):
                self.gate.halt(field.get('reason','field_mission_blocked'))
                self.output = (0.,0.)
                self.call_enable(False)
            elif self.whole_field and field.get('complete'):
                self.completed = True
                self.gate.state = 'COMPLETE'
                self.gate.reason = (field['reason'] if field.get('reason')=='reachable_work_complete_with_residual'
                                    else 'whole_field_complete')
                self.output = (0.,0.)
                self.finish_automatic()
        if not self.whole_field and result and pose:
            self.seen_corner |= result['state']=='CORNER'
            if self.initial_yaw is None:
                self.initial_yaw = pose['pose'][2]
            changed = abs(math.atan2(math.sin(pose['pose'][2]-self.initial_yaw),
                                     math.cos(pose['pose'][2]-self.initial_yaw))) > math.pi/3
            if self.seen_corner and changed and result['state']=='EDGE_HARVEST' and self.gate.state=='RUNNING':
                if self.edge_since is None:
                    self.edge_since = now
                elif now-self.edge_since > 3 and self.stop_at_corner:
                    self.completed = True
                    self.gate.state, self.gate.reason = 'COMPLETE','first_corner_milestone_complete'
                    self.output = (0.,0.)
                    self.finish_automatic()
            else:
                self.edge_since = None

    def tick(self):
        t = time.monotonic()
        gap = t-getattr(self,'last_tick',t)
        self.last_tick = t
        self.tick_gap_max = max(getattr(self,'tick_gap_max',0.),gap)
        if self.auto_start and self.recording_ready() and self.c8 and self.pose and self.result and self.result['ready']:
            self.auto_start = False
            self.start(None,Trigger.Response())
        self.output = (0.,0.)
        if not self.guard():
            self.execute()
        self.process_manual_release()
        self.publish_tracks()
        self.publish_status()

    def publish_tracks(self):
        if self.command_pub is None:
            return
        message = JointState()
        message.header.stamp = self.get_clock().now().to_msg()
        message.name = ['left_track_joint','right_track_joint']
        message.velocity = list(self.output)
        self.command_pub.publish(message)

    def publish_status(self):
        now = time.monotonic()
        diagnostic_key = (self.gate.state,self.gate.reason,self.error)
        if now-self.last_status > .2 or diagnostic_key != getattr(self,'last_diagnostic_key',None):
            self.last_diagnostic_key = diagnostic_key
            self.last_status = now
            result = self.result or {}
            wall_ns = self.get_clock().now().nanoseconds
            status = dict(
                gate=self.gate.state,reason=self.gate.reason,phase=result.get('state','WAIT_INPUTS'),
                planning_reason=result.get('reason',''),local_planner=result.get('local'),planner_native=result.get('native'),
                local_observation_ns=result.get('local_stamp',0),
                corridor_observation_ns=result.get('corridor_stamp',0),grid_shifts=result.get('grid_shifts',0),
                command=list(self.output),
                requested_command=[getattr(self,'last_command',{}).get('v_left',0.),
                                   getattr(self,'last_command',{}).get('v_right',0.)],
                command_lease=getattr(self,'last_command',{}).get('lease',''),manual_override=self.manual,
                last_unready=getattr(self,'unready',None),tick_gap_max_s=round(getattr(self,'tick_gap_max',0.),3),
                plan_age_s=now-result.get('started',now),milestone_complete=self.completed,
                manual_release=dict(self.manual_release),
                c8_reason=self.c8.get('reason',''),c8_command_fresh=self.c8.get('command_fresh',''),
                c8_feedback_fresh=self.c8.get('feedback_fresh',''),c8_status_age_s=now-self.c8_time,
                simulated_inputs=self.simulated,navigation=self.navigation_summary(wall_ns),
                recording=dict(required=self.require_recording,ready=self.recording_ready(),**self.recording),
                source_ages=dict(pose_s=round((wall_ns-self.pose['stamp'])/1e9,3) if self.pose else None,
                                 map_s=round((wall_ns-self.map_stamp)/1e9,3) if self.map_stamp else None),
                state_file=self.state_file, harvest_map_policy='surveyed_boundary' if self.surveyed_boundary else 'executed_passage',
                visual_harvested=self.visual_harvested,
                surveyed_boundary=result.get('surveyed_boundary'),mission=result.get('field',{}),error=self.error)
            status.update(plan_id=result.get('id'),plan_ms=result.get('plan_ms'),plan_timing=result.get('timing'),
                          diagnostics=self.diagnostics.health())
            self.status_pub.publish(String(data=json.dumps(status)))
            self.diagnostics.state(status,dict(frame=self.frame,epoch=self.epoch,map_epoch=self.map_epoch,
                pose=self.pose,map_stamp_ns=self.map_stamp,c8_stamp_ns=self.c8_stamp,
                source_ros_ns=wall_ns))
            problem = self.diagnostics.error
            if problem and problem != getattr(self,'last_diagnostic_error',''):
                self.last_diagnostic_error = problem
                self.get_logger().error('Fault recorder evidence incomplete: '+problem)

    def navigation_summary(self, now_ns):
        pose = self.pose or {}
        reason, remaining_s = pose_availability(pose, now_ns, self.source_pose_timeout)
        return dict(mode=pose.get('nav_mode',''), reason=reason or pose.get('nav_reason',''), valid=not reason,
                    last_pose_stamp_ns=pose.get('stamp'), valid_for_s=remaining_s,
                    chain_resets=getattr(self,'chain_resets',0),issue=getattr(self,'pose_issue',''))

    def publish_monitor(self):
        """RViz monitor (visual.py): display only; a failure there must never touch the walking loop."""
        try:
            result = self.result or {}
            now = self.get_clock().now()
            self.monitor.publish(now.to_msg(),self.frame,self.pose,result.get('plan'),
                                 dict(gate=self.gate.state,gate_reason=self.gate.reason,
                                      phase=result.get('state','WAIT_INPUTS'),reason=result.get('reason',''),
                                      navigation=self.navigation_summary(now.nanoseconds)),
                                 result.get('field') or {})
        except Exception as exc:
            if not getattr(self,'monitor_error',''):
                self.monitor_error = str(exc)
                self.get_logger().warning('RViz monitor message skipped: %s' % exc)
                self.capture_exception('monitor')

    def close(self):
        self.gate.halt('shutdown')
        self.done.set()
        self.worker.join(timeout=3.)
        if (self.state_file and self.result and self.result.get('history_ready') and not self.error
                and not self.restore_pending and not self.worker.is_alive()):
            self.save_history()
        self.planning.close()
        if self.context.ok():
            self.call_enable(False)
        self.diagnostics.close()


def main():
    rclpy.init()
    node = WalkingRuntime()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):
        pass
    except RuntimeError:
        # Humble can raise in take_message while SIGINT invalidates the context.
        if node.context.ok():
            node.capture_exception('runtime_callback')
            raise
    except Exception:
        node.capture_exception('runtime_callback')
        raise
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()
