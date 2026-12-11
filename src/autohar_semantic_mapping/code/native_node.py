"""C++ incremental map with Python original projection and observable scheduling."""
from incremental_node import *
from incremental_node import LiveMap as Parent
from native_map import NativeMap
from prepared_geometry import prepare_geometry,reuse_geometry
from delta_contract import message
from rigid_reference import validate_contract
from pose_quality import receive_quality
from dual_fusion import settings, semantic_model_id, RefinementBuffer

def candidates(node, track=False):
    with node.nav_lock:
        front=node.nav.poses[-1][0] if node.nav.poses else -1
    with node.cache_lock:
        clouds=dict(node.clouds)
    cloudfront=max(clouds,default=-1)
    with node.camera.lock:
        image_times=[row[0] for row in node.camera.images]
    imagefront=image_times[-1] if image_times else -1
    eligible,rejected,paired,blocked={},{},{},Counter()
    for i,(msg,_) in enumerate(node.pending):
        t=stamp(msg)
        if t<=node.selected_stamp:
            continue
        if t>cloudfront:
            blocked['cloud']+=1
            if t+150_000_000>front:blocked['pose']+=1
            continue
        ct=min(clouds,key=lambda key:abs(t-key))
        if (imagefront>=ct and abs(ct-t)<=min(60_000_000,node.camera.max_delta)
                and min(image_times,key=lambda s:abs(s-ct))==t):
            paired[t]=ct
        if t+150_000_000>front:
            blocked['pose']+=1
        elif imagefront<ct:
            blocked['image']+=1
        elif t in paired:
            eligible[t]=(i,ct)
        else:
            rejected[t]=(i,ct)
    if track:
        now=time.monotonic_ns()
        # A different nearest cloud invalidates the earlier eligibility timestamp.
        node.ready_since={t:node.ready_since[t] if t in node.ready_since and node.ready_since[t][0]==ct
                          else (ct,now) for t,(_,ct) in eligible.items()}
        # Prepare a single candidate using spare worker time. Pairing, quality and
        # the raw cloud object's identity are checked again on the committed path.
        node.prefetch_stamp=max(eligible,default=None)
        preferred=max(eligible) if eligible else min(paired,default=None)
        node.prefetch_cloud=clouds[paired[preferred]] if preferred in paired else None
    return eligible,rejected,clouds,front,imagefront,blocked


class LiveMap(Parent):
    def __init__(self,out,cfg):
        self.ready_since = {}
        self.selected_ready_ns = self.prefetch_cloud = None
        self.prefetch_count = 0
        self.prefetch_stamp = None
        self.geometry_preparations = self.geometry_reuses = 0
        self.native=NativeMap(cfg);self.wait_rows=[];self.last_wait=0.;self.last_pose_receive=0;self.last_pose_latency=0.
        self.dual=settings(cfg);self.refinements=RefinementBuffer(self.dual['max_age_s'])
        self.selected_stamp=-1;self.selected_branch='segformer'
        super().__init__(out,cfg)
        if self.dual['enabled']:
            self.create_subscription(Image,'/segformer/refined_logits',self.receive_refinement,
                QoSProfile(depth=2,reliability=ReliabilityPolicy.RELIABLE))

    def receive_refinement(self,msg):
        if msg.encoding!='32FC4' or (msg.height,msg.width,msg.step)!=(512,512,8192) or msg.is_bigendian or len(msg.data)!=512*8192:
            self.get_logger().error('Rejected malformed refinement')
            return
        with self.condition:
            self.refinements.add(stamp(msg),msg,time.monotonic_ns(),self.selected_stamp)
            self.condition.notify_all()

    def receive_poses(self,msg):
        data=json.loads(msg.data);self.last_pose_receive=time.monotonic_ns()
        validate_contract(data,self.navcfg['frame_id'])
        with self.nav_lock:
            for t,c,p,q in data['poses']:
                if self.nav.poses and t<=self.nav.poses[-1][0]:continue
                self.nav.poses.append((int(t),int(c),np.asarray(p),np.asarray(q)))
            self.nav.counts=data['counts']
            receive_quality(self.nav,data)
            if self.nav.poses:
                cutoff=self.nav.poses[-1][0]-10_000_000_000
                while len(self.nav.poses)>2 and self.nav.poses[1][0]<cutoff:self.nav.poses.popleft()
        self.last_pose_latency=(self.last_pose_receive-data.get('publish_mono_ns',self.last_pose_receive))/1e6
        with self.condition:self.inputs_changed()

    def inputs_changed(self):
        # Observe the actual eligibility edge even while the worker is busy or rate-limited.
        while self.pending and stamp(self.pending[-1][0])<=self.selected_stamp:
            self.pending.pop();self.replaced+=1
        if self.pending:
            candidates(self, track=True)
        self.condition.notify_all()

    def choose_ready(self):
        eligible, rejected, cloud_times, front, imagefront, blocked = candidates(self)
        self.wait_blocked_counts=dict(blocked)
        self.wait_reason='+'.join(sorted(blocked)) if blocked else 'prediction'

        if not eligible and not rejected:
            if self.pending and time.monotonic()-self.last_wait>1:
                self.last_wait=time.monotonic();self.wait_rows.append(dict(wall_mono_ns=time.monotonic_ns(),
                    oldest=stamp(self.pending[0][0]),latest=stamp(self.pending[-1][0]),pose_front=front,cloud_front=max(cloud_times,default=-1),image_front=imagefront,
                    pending=len(self.pending),blocked_counts=dict(blocked),wait_reason=self.wait_reason,pose_delivery_ms=self.last_pose_latency,
                    since_pose_receive_ms=(time.monotonic_ns()-self.last_pose_receive)/1e6))
            return None
        # Keep the normal per-frame rejection audit when only mismatched inputs exist.
        available=eligible or rejected
        eligible_stamps={t:i for t,(i,_) in available.items()}
        chosen=self.refinements.choose(eligible,self.selected_stamp,
            max(stamp(m) for m,_ in self.pending),time.monotonic_ns())
        if chosen is not None:
            t,item=chosen
            i=eligible_stamps[t]
            self.selected_branch='segformer_unet'
        else:
            t=max(eligible_stamps);i=eligible_stamps[t];item=self.pending[i]
            self.selected_branch='segformer'
        recorded=self.ready_since.get(t)
        self.selected_ready_ns=(max(recorded[1],item[1]) if t in eligible and recorded and recorded[0]==eligible[t][1] else None)
        old_count=len(self.pending)
        self.pending=deque(entry for entry in self.pending if stamp(entry[0])>t)
        self.replaced+=old_count-len(self.pending)-1
        self.ready_since={key:value for key,value in self.ready_since.items() if key>t}
        self.prefetch_cloud=self.prefetch_stamp=None
        self.selected_stamp=t
        return item

    def mapping_work(self):
        next_due=0.
        prepared=None
        geometry_budget=None
        try:
            while True:
                wait_window_start=time.monotonic_ns();idle_wait=Counter()
                item=None
                geometry_attempted=False
                while item is None:
                    with self.condition:
                        if self.failure:return
                        if self.finish.is_set() and not self.pending:return
                        delay=next_due-time.monotonic()
                        if delay<=0:item=self.choose_ready()
                        if item is not None:break
                        if self.finish.is_set() and delay<=0:self.replaced+=len(self.pending);self.pending.clear();return
                        cloud=self.prefetch_cloud
                        prepare=(cloud is not None and cloud is not self.camera.prepared_cloud and
                                 (delay<=0 or delay>=.025))
                        stamp_to_prepare=self.prefetch_stamp
                        prepare_geo=(geometry_budget is not None and delay>geometry_budget and stamp_to_prepare is not None
                                     and not geometry_attempted and self.navcfg.get('quality_gate_enabled',True))
                        if not prepare and not prepare_geo:
                            wait_reason='rate_limit' if delay>0 else self.wait_reason
                            wait_start=time.monotonic_ns()
                            # Recheck all readiness gates at the actual rate deadline.
                            self.condition.wait(timeout=min(.05,delay) if delay>0 else .025)
                            idle_wait[wait_reason]+=time.monotonic_ns()-wait_start
                    if prepare:
                        self.prefetch_count+=1
                        self.camera.prefetch_scan(cloud)
                    elif prepare_geo:
                        geometry_attempted=True
                        self.geometry_preparations+=1
                        begin=time.monotonic()
                        try:
                            prepared=prepare_geometry(self,stamp_to_prepare,Parent.geometry_for)
                        except Exception:
                            # Do not reject a candidate on speculative work. Normal selection retries it.
                            prepared=None
                        else:
                            geometry_budget=time.monotonic()-begin
                msg,received=item;t=stamp(msg);started=time.monotonic_ns();next_due=time.monotonic()+1/self.cfg['map_rate_hz']
                # Worker idle windows and the selected frame's queue age are distinct measurements.
                ready=self.selected_ready_ns
                waits=dict(inputs_ready_mono_ns=ready,ready_to_start_ms=None if ready is None else (started-ready)/1e6,
                    pending_to_start_ms=(started-received)/1e6,wait_window_start_mono_ns=wait_window_start,
                    worker_idle_ms_by_reason={k:v/1e6 for k,v in idle_wait.items()},
                    worker_idle_total_ms=sum(idle_wait.values())/1e6)
                try:
                    g=reuse_geometry(self,t,prepared)
                    waits['prepared_geometry_reused']=g is not None
                    prepared=None
                    if g is None:
                        g=self.geometry_for(t)
                        geometry_budget=(time.monotonic_ns()-started)/1e9
                    else:
                        self.geometry_reuses+=1
                except PoseSupportError as exc:
                    row=dict(source_stamp_ns=t,accepted=False,reason=str(exc),complete_mono_ns=time.monotonic_ns(),**waits)
                    self.rows.append(row);self.frame_file.write(json.dumps(row)+'\n');self.frame_file.flush()
                    if self.context.ok():self.status_pub.publish(String(data=json.dumps(row)))
                    continue
                projected=time.monotonic_ns();boxed=np.frombuffer(msg.data,dtype='<f4').reshape(512,512,4)
                s=g['sources'];uv=np.column_stack([s['u'],s['v']]);prob=sampled_probabilities(boxed,uv)
                source=dict(camera_stamp_ns=t,lidar_stamp_ns=g['cloud_stamp'],roi_bottom=self.cfg['roi_bottom'],
                    image_source=self.sources[('image',t)],cloud_source=self.sources[('cloud',g['cloud_stamp'])],
                    source_time_domain='original source header and per-point timestamps',pose_quality=g['pose_quality'],
                    segmentation_branch=self.selected_branch,semantic_model_id=semantic_model_id(self.cfg))
                obs=Observation(packet_id=f'{self.cfg["session"]}/{t}/{g["cloud_stamp"]}',timestamp_ns=t,
                    session=self.cfg['session'],model_id=semantic_model_id(self.cfg),frame_id=self.navcfg['frame_id'],
                    origin=tuple(self.navcfg['geodetic_origin']),pose_chain=g['chain'],xyz=g['world'][:,:3],
                    probability=prob,pixels=uv,valid=np.ones(len(uv),bool),point_index=s['point_index'],
                    point_time_ns=s['point_time_ns'],source=source)
                xyzi=np.concatenate([g['geometry_world'],g['world']]);origins=np.concatenate([g['geometry_origins'],g['origins']])
                delta,reason=self.native.observe(obs,xyzi,origins,g['rgb']);fused=time.monotonic_ns()
                if reason:
                    row=dict(source_stamp_ns=t,accepted=False,reason=reason,complete_mono_ns=fused,**waits)
                    self.rows.append(row);self.frame_file.write(json.dumps(row)+'\n');self.frame_file.flush()
                    if self.context.ok():self.status_pub.publish(String(data=json.dumps(row)))
                    continue
                if self.context.ok():self.delta_pub.publish(message(delta,t,self.navcfg['frame_id']))
                done=time.monotonic_ns();self.pose_path.append([t,*g['camera_origin']]);stats=self.native.stats()
                row=dict(source_stamp_ns=t,lidar_stamp_ns=g['cloud_stamp'],accepted=True,reason=None,
                    segmentation_branch=self.selected_branch,
                    pair_delta_ms=(t-g['cloud_stamp'])/1e6,visible_points=len(uv),environment_points=g['raw_selected'],self_removed=g['removed'],
                    class_points=[int((prob.argmax(1)==i).sum()) for i in range(4)],
                    geometry_and_pose_ms=(projected-started)/1e6,semantic_geometry_fusion_ms=(fused-projected)/1e6,
                    delta_publish_ms=(done-fused)/1e6,map_worker_ms=(done-started)/1e6,
                    probability_receive_to_map_ms=(done-received)/1e6,complete_mono_ns=done,
                    updates=len(delta),removals=int((delta['active']==0).sum()),pending_replaced=self.replaced,
                    pose_chain=g['chain'],world_transform_count=1,source_space='raw_lidar_at_each_point_time',
                    history_voxels=stats['geometry_records'],xy_cells=stats['xy_records'],pose_delivery_ms=self.last_pose_latency,
                    pose_quality=g['pose_quality'],**waits)
                self.rows.append(row);self.frame_file.write(json.dumps(row)+'\n');self.frame_file.flush()
                if self.context.ok():self.status_pub.publish(String(data=json.dumps(row)))
        except Exception:self.failure=traceback.format_exc();self.finish.set();self.get_logger().fatal(self.failure)

    def close(self):
        self.finish.set()
        with self.condition:self.condition.notify_all()
        self.worker.join(timeout=30)
        if self.worker.is_alive():raise RuntimeError('Map worker failed to drain')
        self.change_file.close();self.frame_file.close();records=self.native.export()
        np.savez_compressed(self.out/'map_evidence.npz',records=records)
        a=self.native.friendly(records[records['layer']==0]);xy=self.native.friendly(records[records['layer']==1])
        np.savez_compressed(self.out/'semantic_map.npz',**a);np.savez_compressed(self.out/'semantic_xy.npz',**xy)
        with (self.out/'source_frames.jsonl').open('w') as f:
            for r in self.native.frames:f.write(json.dumps(r,separators=(',',':'))+'\n')
        write(self.out/'readiness_waits.json',self.wait_rows)
        np.save(self.out/'camera_trajectory.npy',np.asarray(self.pose_path))
        counts=dict(history_voxels=len(a['semantic']),active_voxels=int(a['active'].sum()),
            active_class_voxels=[int(((a['semantic']==i)&a['active']).sum()) for i in range(4)],
            active_unknown_voxels=int(((a['semantic']==UNKNOWN)&a['active']).sum()),
            active_conflicts=int((((a['flags']&CONFLICT)!=0)&a['active']).sum()),cleared_voxels=int((~a['active']).sum()),
            xy_cells=len(xy['semantic']),active_xy_cells=int(xy['active'].sum()),harvest_confirmed=0)
        write(self.out/'mapping_summary.json',dict(received=dict(self.received),probabilities_received=self.prob_received,
            pending_replaced=self.replaced,map_packets=len(self.rows),accepted=sum(r['accepted'] for r in self.rows),
            rejected_reasons=dict(Counter(r['reason'] for r in self.rows if not r['accepted'])),failure=self.failure,
            navigation_counts=self.nav.counts,semantic_stats=self.native.stats(),counts=counts,
            refinement_counts=dict(self.refinements.counts),semantic_model_id=semantic_model_id(self.cfg),
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
            source_frame=self.navcfg['frame_id'],origin=self.navcfg['geodetic_origin'],
            geometry_preparations=self.geometry_preparations,geometry_reuses=self.geometry_reuses,
            scan_prefetch_attempts=self.prefetch_count,scan_prefetch_used=self.camera.prefetch_used,
            map_rate_limit_hz=self.cfg['map_rate_hz'],delta_only=True,native_cpu=True))
        self.native.close()
