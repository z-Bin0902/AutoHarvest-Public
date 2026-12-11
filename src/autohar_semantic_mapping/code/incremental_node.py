"""Delta-only semantic updates; display and persistence are separate consumers."""
from bindings import *
from collections import OrderedDict,Counter,deque
from types import SimpleNamespace
import threading,time,traceback,resource
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy
from sensor_msgs.msg import Image,PointCloud2
from std_msgs.msg import String
from pkg_harvester_localization.camera_color import CameraColorizer
from pkg_harvester_localization.harvest_geometry import PoseSupportError
from raw_messages import LazyMessage
from semantic_core import Observation
from semantic_v3 import UpdateConfig,UNKNOWN,UNKNOWN_FLAG,CONFLICT,PENDING,UNCERTAIN,CLEARED
from semantic_fast import SemanticMap
from incremental_geometry import IncrementalGeometry
from probability_contract import sampled_probabilities
from delta_contract import message as delta_message
from mapping_node import LiveMap as OriginalMap
from fast_transform import bind_geometry
from perception_native import kernels as perception_kernels

class LiveMap(Node):
    # Exact original geometry/projection/time compensation implementation.
    geometry_for=bind_geometry(OriginalMap.geometry_for)
    receive_poses=OriginalMap.receive_poses

    def __init__(self,out,cfg):
        super().__init__('semantic_mapping');self.out=out;self.cfg=cfg;self.navcfg=cfg['navigation'];self.failure=None
        self.finish=threading.Event();self.condition=threading.Condition();self.nav_lock=threading.Lock();self.cache_lock=threading.Lock()
        self.nav=SimpleNamespace(poses=deque(),counts={});self.pending=deque();self.prob_received=0;self.replaced=0
        self.received=Counter();self.rows=[];self.pose_path=[];self.examples={}
        self.sources={};self.clouds=OrderedDict();self.cloud_peak=0;self.queue_peak=0
        self.camera=CameraColorizer(self.navcfg,projection=cfg['projection'],kernels=perception_kernels)
        self.geometry=IncrementalGeometry(self.navcfg);self.rgb={}
        binding=dict(model_id=cfg['model_id'],frame_id=self.navcfg['frame_id'],origin=self.navcfg['geodetic_origin'],session=cfg['session'])
        update=UpdateConfig(**cfg.get('semantic_update',{}));self.semantic=SemanticMap(update,**binding)
        self.planar=SemanticMap(update,planar=True,**binding)
        self.change_file=(out/'class_changes.jsonl').open('w');self.frame_file=(out/'mapping.jsonl').open('w')
        for kind,typ,topic in [('image',Image,'/camera/image_raw'),('cloud',PointCloud2,'/iv_points')]:
            self.create_subscription(typ,topic,lambda raw,k=kind,c=typ:self.receive(k,LazyMessage(raw,c,image=k=='image')),
                QoSProfile(depth=32,reliability=ReliabilityPolicy.RELIABLE),raw=True)
        self.create_subscription(Image,'/segformer/boxed_logits',self.receive_probability,QoSProfile(depth=4,reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(String,'/semantic_navigation/poses',self.receive_poses,QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
        self.delta_pub=self.create_publisher(PointCloud2,'~/delta',10);self.status_pub=self.create_publisher(String,'~/status',10)
        self.worker=threading.Thread(target=self.mapping_work,name='incremental-map');self.worker.start()

    def receive(self,kind,msg):
        if self.finish.is_set():return
        t=stamp(msg)
        if (kind,t) not in self.sources:self.failure='Input outside source manifest';return
        self.received[kind]+=1
        if kind=='image':self.camera.add_image(msg)
        else:
            with self.cache_lock:
                self.clouds[t]=msg
                while len(self.clouds)>self.cfg['cloud_buffer']:self.clouds.popitem(last=False)
                self.cloud_peak=max(self.cloud_peak,len(self.clouds))
        with self.condition:self.inputs_changed()

    def inputs_changed(self):
        self.condition.notify_all()

    def receive_probability(self,msg):
        if self.finish.is_set():return
        if msg.encoding!='32FC4' or msg.width!=512 or msg.height!=512 or msg.step!=8192:
            self.failure='Invalid frozen-logit contract';return
        with self.condition:
            self.prob_received+=1;self.pending.append((msg,time.monotonic_ns()))
            while len(self.pending)>self.cfg.get('prediction_buffer',48):self.pending.popleft();self.replaced+=1
            self.queue_peak=max(self.queue_peak,len(self.pending));self.inputs_changed()

    def choose_ready(self):
        with self.nav_lock:front=self.nav.poses[-1][0] if self.nav.poses else -1
        eligible=[i for i,(m,_) in enumerate(self.pending) if stamp(m)+150_000_000<=front]
        if not eligible:return None
        i=eligible[-1]
        for _ in range(i):self.pending.popleft();self.replaced+=1
        return self.pending.popleft()

    def delta_rows(self,keys,planar_keys,t):
        rows=[]
        for layer,core,selected in [(0,self.semantic,keys),(1,self.planar,planar_keys)]:
            for k in selected:
                r=core.records.get(k);active=(k in self.geometry.current) if layer==0 else (r is not None and r['active'])
                if layer==0:
                    rec=self.geometry.current.get(k,self.geometry.history.get(k));xyz=rec[0][:3] if rec else (np.asarray(k)+.5)*.25
                else:xyz=[(k[0]+.5)*.25,(k[1]+.5)*.25,r['latest_point'][2] if r else 0.]
                lab=r['semantic'] if r else UNKNOWN;conf=r['confidence'] if r else 0.;flags=r['flags'] if r else UNKNOWN_FLAG
                if not active:flags|=CLEARED
                col=self.rgb.get(k,[115,125,139]) if layer==0 else COLORS[lab if lab!=UNKNOWN else 4]
                packed=int(col[0])<<16|int(col[1])<<8|int(col[2])
                observed=(r['last_ns']-self.cfg['start_ns'])/1e9 if r else (t-self.cfg['start_ns'])/1e9
                rows.append((*xyz,lab,conf,flags,int(active),layer,*map(int,k),packed,observed))
        return rows

    def mapping_work(self):
        next_due=0.
        try:
            while True:
                with self.condition:
                    item=None
                    while item is None:
                        if self.failure:return
                        if self.finish.is_set() and not self.pending:return
                        delay=next_due-time.monotonic()
                        if delay<=0 or self.finish.is_set():item=self.choose_ready()
                        if item is not None:break
                        if self.finish.is_set():self.replaced+=len(self.pending);self.pending.clear();return
                        self.condition.wait(timeout=max(.005,min(.05,delay)) if delay>0 else .025)
                msg,received=item;t=stamp(msg);started=time.monotonic_ns();next_due=time.monotonic()+1/self.cfg['map_rate_hz']
                try:g=self.geometry_for(t)
                except PoseSupportError as exc:
                    row=dict(source_stamp_ns=t,accepted=False,reason=str(exc),complete_mono_ns=time.monotonic_ns())
                    self.rows.append(row);self.frame_file.write(json.dumps(row)+'\n');continue
                projected=time.monotonic_ns();boxed=np.frombuffer(msg.data,dtype='<f4').reshape(512,512,4)
                s=g['sources'];uv=np.column_stack([s['u'],s['v']]);prob=sampled_probabilities(boxed,uv)
                source=dict(camera_stamp_ns=t,lidar_stamp_ns=g['cloud_stamp'],roi_bottom=self.cfg['roi_bottom'],
                    image_source=self.sources[('image',t)],cloud_source=self.sources[('cloud',g['cloud_stamp'])],
                    source_time_domain='original source header and per-point timestamps')
                obs=Observation(packet_id=f'{self.cfg["session"]}/{t}/{g["cloud_stamp"]}',timestamp_ns=t,
                    session=self.cfg['session'],model_id=self.cfg['model_id'],frame_id=self.navcfg['frame_id'],
                    origin=tuple(self.navcfg['geodetic_origin']),pose_chain=g['chain'],xyz=g['world'][:,:3],
                    probability=prob,pixels=uv,valid=np.ones(len(uv),bool),point_index=s['point_index'],
                    point_time_ns=s['point_time_ns'],source=source)
                update=self.semantic.observe(obs)
                if not update['accepted']:
                    row=dict(source_stamp_ns=t,accepted=False,reason=update['reason'],complete_mono_ns=time.monotonic_ns())
                    self.rows.append(row);self.frame_file.write(json.dumps(row)+'\n');continue
                xyupdate=self.planar.observe(obs);fused=time.monotonic_ns()
                # One shared geometry update. Include visible hits so ray clearing
                # cannot remove a semantic point actually measured in this scan.
                xyzi=np.concatenate([g['geometry_world'],g['world']]);origins=np.concatenate([g['geometry_origins'],g['origins']])
                self.geometry.observe(xyzi,origins,(t-self.cfg['start_ns'])/1e9)
                self.semantic.clear(self.geometry.removals,t)
                touched_xy=set(xyupdate['updates']);xy_removed=[]
                for k in self.geometry.removals:
                    xy=(k[0],k[1],0);r=self.planar.records.get(xy)
                    if xy not in touched_xy and r and tuple(np.floor(np.asarray(r['latest_point'])/.25).astype(int))==k:xy_removed.append(xy)
                self.planar.clear(xy_removed,t)
                for k,c in zip(map(tuple,np.floor(g['world'][:,:3]/.25).astype(np.int64).tolist()),g['rgb']):self.rgb[k]=c
                touched=set(self.geometry.updates)|set(self.geometry.removals)|set(update['updates'])
                delta=self.delta_rows(touched,touched_xy|set(xy_removed),t)
                if self.context.ok():self.delta_pub.publish(delta_message(delta,t,self.navcfg['frame_id']))
                done=time.monotonic_ns()
                self.change_file.write(json.dumps(dict(source=source,changes=update['changes']),separators=(',',':'))+'\n')
                self.pose_path.append([t,*g['camera_origin']])
                row=dict(source_stamp_ns=t,lidar_stamp_ns=g['cloud_stamp'],accepted=True,reason=None,
                    pair_delta_ms=(t-g['cloud_stamp'])/1e6,visible_points=len(uv),environment_points=g['raw_selected'],self_removed=g['removed'],
                    geometry_and_pose_ms=(projected-started)/1e6,semantic_fusion_ms=(fused-projected)/1e6,
                    geometry_insert_publish_ms=(done-fused)/1e6,map_worker_ms=(done-started)/1e6,
                    probability_receive_to_map_ms=(done-received)/1e6,complete_mono_ns=done,
                    updates=len(touched),removals=len(self.geometry.removals),pending_replaced=self.replaced,
                    pose_chain=g['chain'],world_transform_count=1,source_space='raw_lidar_at_each_point_time',
                    active_voxels=len(self.geometry.current),history_voxels=len(self.geometry.history))
                self.rows.append(row);self.frame_file.write(json.dumps(row)+'\n')
                if self.context.ok():self.status_pub.publish(String(data=json.dumps(row)))
        except Exception:self.failure=traceback.format_exc();self.finish.set();self.get_logger().fatal(self.failure)

    def export(self,core,planar=False):
        keys=list(core.records) if planar else list(self.geometry.history);n=len(keys)
        out=dict(voxel_key=np.asarray(keys,np.int64).reshape(-1,3),xyzi=np.zeros((n,4),np.float32),rgb=np.full((n,3),115,np.uint8),
            semantic=np.full(n,UNKNOWN,np.uint16),confidence=np.zeros(n,np.float32),probability=np.zeros((n,4),np.float32),
            flags=np.ones(n,np.uint16),active=np.zeros(n,bool),observation_count=np.zeros(n,np.uint32),
            first_ns=np.full(n,-1,np.int64),last_ns=np.full(n,-1,np.int64),last_valid_ns=np.full(n,-1,np.int64),
            stable_semantic=np.full(n,UNKNOWN,np.uint16),harvest_confirmed=np.zeros(n,bool))
        fields=['camera_stamp_ns','lidar_stamp_ns','point_index','point_time_ns','u','v']
        for field in fields:out['source_'+field]=np.full(n,-1,np.int64)
        t=max(core.last_timestamp_ns,self.cfg['start_ns'])
        for i,k in enumerate(keys):
            r=core.state(k,t)
            if planar:
                out['xyzi'][i,:3]=[(k[0]+.5)*.25,(k[1]+.5)*.25,r['latest_point'][2]];out['active'][i]=r['active']
            else:
                out['xyzi'][i]=self.geometry.current.get(k,self.geometry.history[k])[0];out['active'][i]=k in self.geometry.current
                out['rgb'][i]=self.rgb.get(k,[115,125,139])
            if r:
                for field in ['semantic','confidence','probability','flags','first_ns','last_ns','last_valid_ns','stable_semantic']:out[field][i]=r[field]
                out['observation_count'][i]=r['total']
                for field in fields:out['source_'+field][i]=r['latest_source'].get(field,-1)
            if not out['active'][i]:out['flags'][i]|=CLEARED
        return out

    def close(self):
        self.finish.set()
        with self.condition:self.condition.notify_all()
        self.worker.join(timeout=30)
        if self.worker.is_alive():raise RuntimeError('Map worker failed to drain')
        self.change_file.close();self.frame_file.close();a=self.export(self.semantic);xy=self.export(self.planar,True)
        np.savez_compressed(self.out/'semantic_map.npz',**a);np.savez_compressed(self.out/'semantic_xy.npz',**xy)
        self.semantic.save(self.out/'semantic_evidence.jsonl');self.planar.save(self.out/'semantic_xy_evidence.jsonl')
        np.save(self.out/'camera_trajectory.npy',np.asarray(self.pose_path))
        counts=dict(history_voxels=len(a['semantic']),active_voxels=int(a['active'].sum()),
            active_class_voxels=[int(((a['semantic']==i)&a['active']).sum()) for i in range(4)],
            active_unknown_voxels=int(((a['semantic']==UNKNOWN)&a['active']).sum()),
            active_conflicts=int((((a['flags']&CONFLICT)!=0)&a['active']).sum()),
            cleared_voxels=int((~a['active']).sum()),xy_cells=len(xy['semantic']),harvest_confirmed=0)
        write(self.out/'mapping_summary.json',dict(received=dict(self.received),probabilities_received=self.prob_received,
            pending_replaced=self.replaced,map_packets=len(self.rows),accepted=sum(r['accepted'] for r in self.rows),
            rejected_reasons=dict(Counter(r['reason'] for r in self.rows if not r['accepted'])),failure=self.failure,
            navigation_counts=self.nav.counts,semantic_stats=self.semantic.stats,counts=counts,
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            source_frame=self.navcfg['frame_id'],origin=self.navcfg['geodetic_origin'],geometry=self.geometry.stats,
            map_rate_limit_hz=self.cfg['map_rate_hz'],delta_only=True))
