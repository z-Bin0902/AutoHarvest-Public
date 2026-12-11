"""The production causal ESKF in its own ROS process; no cached trajectory."""
from bindings import *
import argparse
import queue
import threading
import time
import traceback
from collections import Counter,OrderedDict
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy
from sensor_msgs.msg import Imu
from std_msgs.msg import String, UInt64MultiArray
from autohar_data_capture_interfaces.msg import GnssNav
from navigation_v4 import NavigationMap
from pose_quality import quality_payload
from rigid_reference import contract, reference_state
from raw_messages import RawImu

class NavigationProvider(Node):
    def __init__(self,out,cfg):
        super().__init__('semantic_navigation');self.out=out;self.cfg=cfg
        self.core=NavigationMap(cfg['navigation'],'fused',out/'navigation',cfg['start_ns'])
        write(out/'pose_reference_contract.json',dict(**contract(cfg['navigation']['frame_id']),
            imu_to_left_antenna_m=cfg['navigation']['imu_to_left_antenna_m'],
            lidar_in_imu_m=cfg['navigation']['lidar_in_imu_m'],
            lever_coordinates='imu local; transformed by full fused attitude every time',
            vehicle_center_defined=bool(cfg['navigation'].get('vehicle_geometry')),
            vehicle_reference_frame=cfg['navigation'].get('vehicle_geometry',{}).get('frame_id'),
            imu_to_track_contact_midpoint_m=cfg['navigation'].get('imu_to_track_contact_midpoint_m'),
            vehicle_measurement_sha256=cfg.get('vehicle_measurement_sha256')))
        self.sources=OrderedDict(((r['kind'],r['stamp_ns']),r) for r in
            [json.loads(l) for l in Path(cfg['messages']).read_text().splitlines()] if r['kind'] in ['imu','gnss'])
        self.received=Counter();self.last_emitted=-1;self.queue=queue.Queue(10000);self.peak=0
        self.finish=threading.Event();self.failure=None
        self.timing=[];self.expected=None;self.drained=False
        self.performance=Counter()
        self.create_subscription(String,'/semantic_replay/eof',lambda m:setattr(self,'expected',json.loads(m.data)),10)
        self.last_publish_wall=0.;self.last_input_wall=time.monotonic()
        self.receipt_publisher=None
        if cfg.get('source_mode')=='original_bag_replay':
            self.receipt_publisher=self.create_publisher(UInt64MultiArray,'/semantic_navigation/receipt',
                QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
            # Receipt flow control must work before a pose exists and while the
            # worker is computing. Counters describe callbacks, not processed poses.
            self.create_timer(.02,self.publish_receipt)
        else:
            # One persistent wake-up keeps fault/exit checks bounded without
            # constructing a new rclpy timeout timer for every 500 Hz sample.
            self.create_timer(.05,lambda:None)
        self.publisher=self.create_publisher(String,'/semantic_navigation/poses',QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
        for k,typ,topic,depth in [('imu',Imu,'/imu/data',10000),('gnss',GnssNav,'/gnss/nav',1000)]:
            # The actual IMU driver publishes sensor-data BEST_EFFORT.
            # Preserve reliable replay measurement; live consumers must match the driver.
            reliability=(ReliabilityPolicy.BEST_EFFORT if
                cfg.get('source_mode')=='live_topics' and k=='imu' else ReliabilityPolicy.RELIABLE)
            callback=(lambda payload:self.receive('imu',RawImu(payload))) if k=='imu' else (
                lambda msg,k=k:self.receive(k,msg))
            self.create_subscription(typ,topic,callback,
                QoSProfile(depth=depth,reliability=reliability),raw=(k=='imu'))
        self.worker=threading.Thread(target=self.profiled_work if os.environ.get('AUTOHAR_PROFILE_NAVIGATION')=='1' else self.work)
        self.worker.start()

    def profiled_work(self):
        # Opt-in diagnosis only; ordinary runs incur no profiler overhead.
        import cProfile
        profiler=cProfile.Profile()
        try:profiler.runcall(self.work)
        finally:profiler.dump_stats(str(self.out/'navigation_worker.prof'))

    def publish_receipt(self):
        if self.receipt_publisher is not None and self.context.ok():
            self.receipt_publisher.publish(UInt64MultiArray(
                data=[self.received['imu'],self.received['gnss']]))

    def receive(self,kind,msg):
        if self.finish.is_set():return
        self.last_input_wall=time.monotonic()
        t=stamp(msg)
        if (kind,t) not in self.sources:self.failure='Navigation input outside frozen allowlist';return
        self.received[kind]+=1
        try:self.queue.put_nowait((kind,msg,self.sources[(kind,t)]['record_ns'],time.monotonic_ns()));self.peak=max(self.peak,self.queue.qsize())
        except queue.Full:self.failure='Navigation queue overflow';self.finish.set()

    def publish_new(self,force=False):
        if self.core.last_event_ns is None:return
        if not force and time.monotonic()-self.last_publish_wall<.1:return
        # Resend a real 1-second pose window at 10 Hz. Consumers deduplicate;
        # a slow display cannot backpressure 500 Hz IMU processing.
        began=time.monotonic_ns();cpu_began=time.thread_time_ns()
        window_start=self.core.last_event_ns-1_000_000_000
        rows=[[int(t),int(c),p.tolist(),q.tolist()] for t,c,p,q in self.core.poses if t>=window_start]
        references=reference_state(*rows[-1],self.cfg['navigation']) if rows else None
        status=self.core.stream_status()
        if time.monotonic()-self.last_input_wall>.75:status.update(map_eligible=False,reason='input_silent')
        # Receivers retain old pose/quality pairs together; retransmit only the
        # quality window corresponding to these poses. Gap intervals remain intact.
        quality=quality_payload(self.core,self.core.last_event_ns-10_000_000_000)
        quality['pose_quality']=[q for q in quality['pose_quality'] if q['stamp_ns']>=window_start]
        payload=json.dumps(dict(
            poses=rows,counts=self.core.counts,received_counts=dict(self.received),publish_mono_ns=time.monotonic_ns(),
            reference_points=references,navigation_status=status,geodetic_origin=self.core.cfg.get('geodetic_origin') if self.core.origin_ready else None,
            **contract(self.cfg['navigation']['frame_id']),
            **quality))
        encoded=time.monotonic_ns()
        if self.context.ok():self.publisher.publish(String(data=payload))
        finished=time.monotonic_ns()
        self.performance.update(pose_publications=1,pose_bytes=len(payload),
            pose_pack_wall_ns=encoded-began,pose_send_wall_ns=finished-encoded,
            pose_publish_cpu_ns=time.thread_time_ns()-cpu_began)
        if rows:self.last_emitted=rows[-1][0]
        self.last_publish_wall=time.monotonic()

    def work(self):
        try:
            while not self.finish.is_set() or not self.queue.empty():
                try:k,msg,receipt,received=self.queue.get(timeout=.05)
                except queue.Empty:
                    self.publish_new()
                    if self.expected and not self.drained and all(self.received[k]==self.expected.get(k,-1) for k in ['imu','gnss']):
                        self.core.finish();self.publish_new(force=True);self.drained=True
                        write(self.out/'navigation_drained.json',dict(received=dict(self.received),counts=self.core.counts,all_expected_received=True))
                    continue
                began=time.monotonic_ns();cpu_began=time.thread_time_ns()
                self.core.push(k,msg,receipt)
                self.performance.update(core_push_count=1,core_push_wall_ns=time.monotonic_ns()-began,
                    core_push_cpu_ns=time.thread_time_ns()-cpu_began)
                self.publish_new();self.queue.task_done()
                if k=='gnss':self.timing.append(dict(stamp_ns=stamp(msg),record_ns=receipt,received_mono_ns=received,
                    processed_mono_ns=time.monotonic_ns(),pose_front_ns=self.core.last_output,queue_size=self.queue.qsize()))
            self.core.finish();self.publish_new(force=True)
        except Exception:self.failure=traceback.format_exc();self.finish.set()

    def close(self):
        self.finish.set();self.worker.join(timeout=20)
        if self.worker.is_alive():raise RuntimeError('Navigation did not drain')
        self.core.save(dict(online_stream=True,source_receipt_replay=True));self.core.close()
        write(self.out/'navigation_timing.json',self.timing)
        write(self.out/'navigation_summary.json',dict(received=dict(self.received),counts=self.core.counts,
            queue_peak=self.peak,failure=self.failure,poses_published_through_ns=self.last_emitted,
            performance=dict(self.performance)))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);args=parser.parse_args()
    out=Path(args.output);rclpy.init();node=NavigationProvider(out,read(ROOT/'config/run.json'))
    write(out/'navigation_ready.json',dict(ready=True))
    try:
        while rclpy.ok() and not node.failure:rclpy.spin_once(node,timeout_sec=.05)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:node.close();node.destroy_node();rclpy.try_shutdown()
    if node.failure:raise RuntimeError(node.failure)

if __name__=='__main__':main()
