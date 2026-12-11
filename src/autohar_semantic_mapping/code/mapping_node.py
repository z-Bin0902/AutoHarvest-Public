"""Raw ROS sensor stream + neural probabilities -> shared persistent map core.

Navigation, per-point world transforms, camera pairing, visibility, body filtering,
RGB geometry and semantic accumulation are imported from the existing project.
Separate bounded workers prevent image inference from blocking IMU integration.
"""
from bindings import *
from collections import OrderedDict,Counter,deque
from array import array
from types import SimpleNamespace,MethodType
import argparse
import queue
import threading
import time
import traceback
import resource
import cProfile
import pstats
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from rclpy.qos import QoSProfile,ReliabilityPolicy
from sensor_msgs.msg import Image,Imu,PointCloud2,PointField
from std_msgs.msg import String
from autohar_data_capture_interfaces.msg import GnssNav
from pkg_harvester_localization.navigation_stream import NavigationMap
from pkg_harvester_localization.camera_color import CameraColorizer
from pkg_harvester_localization.harvest_geometry import PoseSupportError
from pkg_harvester_localization.harvest_map import HarvestMap,CameraColorMap
from autohar_segformer.images import decode_rgb
from semantic_core import PersistentSemanticMap,FusionConfig,Observation
from cache_adapter import export_arrays,counts
from probability_contract import sampled_probabilities
from raw_messages import LazyMessage
from pose_quality import require_mapping_support

def finite_counts(arrays):
    # Empty input is a valid early stop (e.g. before the first bag image).
    # Fractions then have no denominator; preserve that as null in JSON.
    import warnings
    with warnings.catch_warnings():
        if len(arrays['semantic'])==0:warnings.simplefilter('ignore',RuntimeWarning)
        result=counts(arrays)
    return {k:(None if isinstance(v,float) and not np.isfinite(v) else v) for k,v in result.items()}

def point_message(xyz,labels,confidence,rgb,stamp_ns,frame_id):
    dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('semantic','<u2'),
                    ('confidence','<f4'),('rgb','<u4')])
    a=np.zeros(len(xyz),dtype)
    for i,k in enumerate(['x','y','z']):a[k]=xyz[:,i]
    a['semantic']=labels;a['confidence']=confidence
    c=rgb.astype(np.uint32);a['rgb']=(c[:,0]<<16)|(c[:,1]<<8)|c[:,2]
    msg=PointCloud2();msg.header.frame_id=frame_id
    msg.header.stamp.sec=stamp_ns//10**9;msg.header.stamp.nanosec=stamp_ns%10**9
    msg.height=1;msg.width=len(a);msg.point_step=dtype.itemsize;msg.row_step=len(a)*dtype.itemsize
    msg.is_dense=True;msg.is_bigendian=False
    for k,typ in [('x',7),('y',7),('z',7),('semantic',4),('confidence',7),('rgb',6)]:
        msg.fields.append(PointField(name=k,offset=dtype.fields[k][1],datatype=typ,count=1))
    msg.data=array('B',a.tobytes());return msg

class LiveMap(Node):
    def __init__(self,out,cfg):
        super().__init__('semantic_mapping')
        self.out=out;self.cfg=cfg;self.navcfg=cfg['navigation'];self.failure=None
        self.rows=[];self.changes=[];self.snapshots=[];self.examples={}
        self.finish=threading.Event();self.nav_lock=threading.Lock();self.cache_lock=threading.Lock()
        self.condition=threading.Condition();self.pending=None;self.replaced=0;self.prob_received=0
        self.received=Counter();self.navqueue=queue.Queue(10000);self.queue_peak=0
        self.clouds=OrderedDict();self.cloud_peak=0
        self.camera=CameraColorizer(self.navcfg,projection=cfg['projection'])
        self.nav=SimpleNamespace(poses=deque(),counts={})
        self.geometry=HarvestMap(self.navcfg);self.rgbmap=CameraColorMap(self.navcfg)
        self.semantic=PersistentSemanticMap(FusionConfig(),model_id=cfg['model_id'],
            frame_id=self.navcfg['frame_id'],origin=self.navcfg['geodetic_origin'],session=cfg['session'])
        rows=[json.loads(l) for l in Path(cfg['messages']).read_text().splitlines()]
        self.sources={(r['kind'],r['stamp_ns']):r for r in rows}
        self.pose_path=[]
        self.last_rgb_cleared=set()
        for kind,typ,topic,depth in [('cloud',PointCloud2,'/iv_points',32),('image',Image,'/camera/image_raw',32)]:
            if kind in ('image','cloud'):
                self.create_subscription(typ,topic,lambda raw,k=kind,c=typ:self.receive(k,LazyMessage(raw,c,image=k=='image')),
                    QoSProfile(depth=depth,reliability=ReliabilityPolicy.RELIABLE),raw=True)
            else:
                self.create_subscription(typ,topic,lambda msg,k=kind:self.receive(k,msg),
                    QoSProfile(depth=depth,reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(Image,'/segformer/boxed_logits',self.receive_probability,
            QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(String,'/semantic_navigation/poses',self.receive_poses,100)
        self.cloud_pub=self.create_publisher(PointCloud2,'~/observations',10)
        self.map_pub=self.create_publisher(PointCloud2,'~/map',1)
        self.status_pub=self.create_publisher(String,'~/status',10)
        self.map_thread=threading.Thread(target=self.mapping_work,name='semantic-map')
        self.map_thread.start()

    def receive_poses(self,msg):
        data=json.loads(msg.data)
        with self.nav_lock:
            for t,c,p,q in data['poses']:
                if self.nav.poses and t<=self.nav.poses[-1][0]:raise ValueError('Out-of-order live pose')
                self.nav.poses.append((int(t),int(c),np.asarray(p),np.asarray(q)))
            self.nav.counts=data['counts']
            cutoff=self.nav.poses[-1][0]-10_000_000_000
            while len(self.nav.poses)>2 and self.nav.poses[1][0]<cutoff:self.nav.poses.popleft()

    def receive(self,kind,msg):
        if self.finish.is_set():return
        t=stamp(msg)
        if (kind,t) not in self.sources:
            self.failure='Input outside frozen source allowlist';return
        self.received[kind]+=1
        if kind=='image':self.camera.add_image(msg)
        elif kind=='cloud':
            with self.cache_lock:
                self.clouds[t]=msg
                while len(self.clouds)>self.cfg['cloud_buffer']:self.clouds.popitem(last=False)
                self.cloud_peak=max(self.cloud_peak,len(self.clouds))
        else:
            try:
                self.navqueue.put_nowait((kind,msg,self.sources[(kind,t)]['record_ns']))
                self.queue_peak=max(self.queue_peak,self.navqueue.qsize())
            except queue.Full:self.failure='Navigation input queue overflow';self.finish.set()

    def receive_probability(self,msg):
        if self.finish.is_set():return
        if msg.encoding!='32FC4' or msg.is_bigendian or msg.width!=512 or msg.height!=512 or msg.step!=512*16:
            self.failure='Invalid original-size-restoration logits message';return
        with self.condition:
            self.prob_received+=1
            if self.pending is not None:self.replaced+=1
            self.pending=(msg,time.monotonic_ns());self.condition.notify()

    def navigation_work(self):
        try:
            while not self.finish.is_set() or not self.navqueue.empty():
                try:kind,msg,receipt=self.navqueue.get(timeout=.05)
                except queue.Empty:continue
                with self.nav_lock:self.nav.push(kind,msg,receipt)
                self.navqueue.task_done()
            with self.nav_lock:self.nav.finish()
        except Exception:self.failure=traceback.format_exc();self.finish.set()

    def geometry_for(self,t):
        with self.cache_lock:
            if not self.clouds or max(self.clouds)<t:raise PoseSupportError('Waiting for LiDAR timestamp bracket')
            ct=min(self.clouds,key=lambda s:abs(s-t));cloud=self.clouds[ct]
        if abs(ct-t)>60_000_000:raise PoseSupportError('Camera/LiDAR pair exceeds 60 ms')
        image_stamp,_,image=self.camera.pair(ct)
        if image_stamp!=t:raise PoseSupportError('Processed image is not the nearest raw camera for this cloud')
        pts,times,removed=self.camera.select_scan(cloud)
        try:
            if len(pts)==0:raise PoseSupportError('No environment points')
            with self.nav_lock:
                poses=list(self.nav.poses)
                pose_quality=dict(getattr(self.nav,'pose_quality',{}))
                unsupported_intervals=[dict(g) for g in getattr(self.nav,'unsupported_intervals',[])]
            nav=SimpleNamespace(cfg=self.navcfg,poses=poses)
            nav.fused_lidar_poses=MethodType(NavigationMap.fused_lidar_poses,nav)
            ts=np.array([int(min(times.min(),t)),int(max(times.max(),t))],np.int64)
            quality=(require_mapping_support(poses,pose_quality,unsupported_intervals,ts[0],ts[1])
                if self.navcfg.get('quality_gate_enabled',True) else dict(schema='legacy_baseline_no_quality_gate',accepted=True))
            nav.fused_lidar_poses(ts)
            used=[r for r in poses if ts[0]-110_000_000<=r[0]<=ts[1]+110_000_000]
            chain_ids={r[1] for r in used}
            if len(chain_ids)!=1:raise PoseSupportError('Pose chain changed across the observation')
            world,origins=NavigationMap.fused_transform(nav,pts,times)
            def camera_pose(s):
                oo,rr=nav.fused_lidar_poses(np.array([s],np.int64));return oo[0],rr[0].as_matrix()
            visible,vo,rgb,sources=self.camera.colorize(ct,world,origins,times,camera_pose)
            gi=np.linspace(0,len(world)-1,min(len(world),4096),dtype=int)
            origin,rot=camera_pose(t)
            return dict(geometry_query_ns=(int(ts[0]),int(ts[1])),cloud_stamp=ct,world=visible,origins=vo,rgb=rgb,sources=sources,
                geometry_world=world[gi],geometry_origins=origins[gi],removed=removed,
                raw_selected=len(pts),chain=next(iter(chain_ids)),image=image,camera_origin=origin,pose_quality=quality)
        finally:self.camera.discard(ct)

    def mapping_work(self):
        last_snapshot=-1;last_map_pub=0.
        try:
            while True:
                with self.condition:
                    while self.pending is None and not self.finish.is_set():self.condition.wait(.1)
                    if self.pending is None and self.finish.is_set():break
                    msg,received_ns=self.pending;self.pending=None
                started=time.monotonic_ns();cpu_started=time.thread_time_ns();t=stamp(msg);g=None;reason=None
                profile=cProfile.Profile() if not self.rows and os.environ.get('AUTOHAR_PROFILE_MAP')=='1' else None
                if profile:profile.enable()
                while True:
                    try:g=self.geometry_for(t);break
                    except PoseSupportError as exc:
                        reason=str(exc)
                        if self.finish.is_set() or (time.monotonic_ns()-started)/1e9>self.cfg['pose_wait_wall_s']:break
                        time.sleep(.01)
                if g is None:
                    self.semantic.support_epoch+=1
                    self.rows.append(dict(source_stamp_ns=t,accepted=False,reason=reason,
                        complete_mono_ns=time.monotonic_ns(),wait_ms=(time.monotonic_ns()-started)/1e6))
                    continue
                projected=time.monotonic_ns()
                p=np.frombuffer(msg.data,dtype='<f4').reshape(512,512,4)
                sources=g['sources'];uv=np.column_stack([sources['u'],sources['v']])
                probability=sampled_probabilities(p,uv)
                source=dict(camera_stamp_ns=t,lidar_stamp_ns=g['cloud_stamp'],roi_bottom=self.cfg['roi_bottom'],
                    image_source=self.sources[('image',t)],cloud_source=self.sources[('cloud',g['cloud_stamp'])],
                    source_time_domain='original source header / absolute point timestamp')
                obs=Observation(packet_id=f"{self.cfg['session']}/{t}/{g['cloud_stamp']}",timestamp_ns=t,
                    session=self.cfg['session'],model_id=self.cfg['model_id'],frame_id=self.navcfg['frame_id'],
                    origin=tuple(self.navcfg['geodetic_origin']),pose_chain=g['chain'],xyz=g['world'][:,:3],
                    probability=probability,pixels=uv,valid=np.ones(len(uv),bool),
                    point_index=sources['point_index'],point_time_ns=sources['point_time_ns'],source=source)
                update=self.semantic.observe(obs);fused=time.monotonic_ns()
                time_s=(t-self.cfg['start_ns'])/1e9
                self.geometry.observe(g['geometry_world'],g['geometry_origins'],time_s)
                self.rgbmap.observe(g['world'],g['origins'],time_s,g['rgb'],sources)
                cleared=set(self.rgbmap.cleared)
                self.semantic.note_geometry_clear(cleared-self.last_rgb_cleared)
                self.last_rgb_cleared=cleared
                keys=np.floor(g['world'][:,:3]/.25).astype(np.int64)
                rr=[self.semantic.records[tuple(k)] for k in keys]
                labels=np.asarray([r['semantic'] for r in rr],np.uint16)
                confidence=np.asarray([r['confidence'] for r in rr],np.float32)
                if self.context.ok():self.cloud_pub.publish(point_message(g['world'][:,:3],labels,confidence,g['rgb'],t,self.navcfg['frame_id']))
                done=time.monotonic_ns()
                if profile:
                    profile.disable()
                    with (self.out/'mapping_profile.txt').open('w') as f:pstats.Stats(profile,stream=f).sort_stats('cumulative').print_stats(35)
                row=dict(source_stamp_ns=t,lidar_stamp_ns=g['cloud_stamp'],accepted=update['accepted'],reason=update['reason'],
                    pair_delta_ms=(t-g['cloud_stamp'])/1e6,visible_points=len(uv),environment_points=g['raw_selected'],
                    self_removed=g['removed'],class_points=[int((probability.argmax(1)==i).sum()) for i in range(4)],
                    geometry_and_pose_ms=(projected-started)/1e6,semantic_fusion_ms=(fused-projected)/1e6,
                    geometry_insert_publish_ms=(done-fused)/1e6,map_worker_ms=(done-started)/1e6,
                    probability_receive_to_map_ms=(done-received_ns)/1e6,complete_mono_ns=done,
                    map_thread_cpu_ms=(time.thread_time_ns()-cpu_started)/1e6,
                    pending_replaced=self.replaced,pose_chain=g['chain'],world_transform_count=1,
                    source_space='raw_lidar_at_each_point_time')
                self.rows.append(row);self.changes.extend(update['changes']);self.pose_path.append([t,*g['camera_origin']])
                if self.context.ok():self.status_pub.publish(String(data=json.dumps(row)))
                bucket=int(time_s//20)
                if bucket not in self.examples:
                    self.examples[bucket]=dict(stamp_ns=t,rgb=decode_rgb(g['image']).copy(),boxed_logits=p.copy(),pixels=uv.copy(),
                        labels=probability.argmax(1).astype(np.uint16),confidence=probability.max(1),world=g['world'].copy())
                if int(time_s//10)>last_snapshot:
                    last_snapshot=int(time_s//10)
                    self.snapshots.append((t,self.display_snapshot(t)))
                if self.context.ok() and time.monotonic()-last_map_pub>2.:
                    last_map_pub=time.monotonic()
                    kk=list(self.semantic.records)
                    rec=[self.semantic.records[k] for k in kk]
                    xyz=(np.asarray(kk,float)+.5)*.25
                    lab=np.asarray([r['semantic'] for r in rec],np.uint16)
                    conf=np.asarray([r['confidence'] for r in rec],np.float32)
                    colors=np.asarray(COLORS,np.uint8)[np.where(lab==65535,4,lab)]
                    self.map_pub.publish(point_message(xyz,lab,conf,colors,t,self.navcfg['frame_id']))
        except Exception:self.failure=traceback.format_exc();self.finish.set();self.get_logger().fatal(self.failure)

    def arrays(self,t):
        keys=sorted(set(self.geometry.history)|set(self.rgbmap.history))
        xyzi=[];rgb=[];valid=[]
        for k in keys:
            rec=self.rgbmap.history.get(k,self.geometry.history.get(k));xyzi.append(rec[0])
            c=self.rgbmap.color_records['history'].get(k)
            rgb.append(c[0] if c else [115,125,139]);valid.append(c is not None)
        template=dict(voxel_key=np.asarray(keys,np.int64).reshape(-1,3),xyzi=np.asarray(xyzi,np.float32).reshape(-1,4),
            rgb=np.asarray(rgb,np.uint8).reshape(-1,3),rgb_valid=np.asarray(valid,bool),
            flags=np.asarray([8 if k in self.rgbmap.cleared else 0 for k in keys],np.uint16))
        return export_arrays(self.semantic,template,t,self.cfg['start_ns'])

    def display_snapshot(self,t):
        # Numeric display fields only. Deep provenance/checkpoint export runs
        # after stopping, never on the live mapping worker's critical path.
        keys=sorted(set(self.geometry.history)|set(self.rgbmap.history))
        xyz=[];colors=[];rgb_valid=[];labels=[];confidence=[];flags=[]
        for k in keys:
            xyz.append(self.rgbmap.history.get(k,self.geometry.history.get(k))[0])
            c=self.rgbmap.color_records['history'].get(k)
            colors.append(c[0] if c else [115,125,139]);rgb_valid.append(c is not None)
            r=self.semantic.records.get(k)
            labels.append(r['semantic'] if r else 65535);confidence.append(r['confidence'] if r else 0.)
            flags.append((r['flags'] | (16 if t-r['last_ns']>30e9 else 0) | (32 if t-r['last_ns']>15e9 else 0)) if r else 1)
        return dict(xyzi=np.asarray(xyz,np.float32),rgb=np.asarray(colors,np.uint8),rgb_valid=np.asarray(rgb_valid,bool),
            semantic=np.asarray(labels,np.uint16),confidence=np.asarray(confidence,np.float32),flags=np.asarray(flags,np.uint16))

    def close(self):
        self.finish.set()
        with self.condition:self.condition.notify_all()
        self.map_thread.join(timeout=20)
        if self.map_thread.is_alive():raise RuntimeError('Worker failed to drain')
        (self.out/'mapping.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in self.rows))
        t=max(self.semantic.last_timestamp_ns,self.cfg['start_ns'])
        a=self.arrays(t);np.savez_compressed(self.out/'semantic_map.npz',**a)
        self.semantic.save(self.out/'semantic_checkpoint.json')
        for i,(ts,arrays) in enumerate(self.snapshots):
            np.savez_compressed(self.out/f'snapshot_{i:03d}.npz',stamp_ns=ts,**arrays)
        for i,d in self.examples.items():np.savez_compressed(self.out/f'projection_{i}.npz',**d)
        np.save(self.out/'camera_trajectory.npy',np.asarray(self.pose_path))
        write(self.out/'class_changes.json',self.changes)
        write(self.out/'mapping_summary.json',dict(received=dict(self.received),probabilities_received=self.prob_received,
            pending_replaced=self.replaced,map_packets=len(self.rows),accepted=sum(r['accepted'] for r in self.rows),
            rejected_reasons=dict(Counter(r['reason'] for r in self.rows if not r['accepted'])),failure=self.failure,
            navigation_counts=self.nav.counts,semantic_stats=self.semantic.stats,counts=finite_counts(a),
            queue_peak=self.queue_peak,cloud_cache_peak=self.cloud_peak,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            origin=self.navcfg['geodetic_origin'],frame_id=self.navcfg['frame_id'],geometry_reused=True,
            full_geometry=self.geometry.stats,rgb_geometry=self.rgbmap.stats,live_global_map_publish_period_s=2.))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    args=parser.parse_args(remove_ros_args(sys.argv)[1:]);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rclpy.init();node=LiveMap(out,read(ROOT/'config/run.json'))
    write(out/'mapping_ready.json',dict(ready=True))
    try:
        while rclpy.ok() and not node.failure:rclpy.spin_once(node,timeout_sec=.05)
    except (KeyboardInterrupt,rclpy.executors.ExternalShutdownException):pass
    finally:
        node.close();node.destroy_node();rclpy.try_shutdown()
    if node.failure:raise RuntimeError(node.failure)

if __name__=='__main__':main()
