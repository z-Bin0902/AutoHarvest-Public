"""Bounded causal navigation and map updates from new raw sensor messages."""
from collections import deque
from pathlib import Path
import copy,csv,heapq,json
import numpy as np
from scipy.signal import sosfilt,sosfilt_zi
from scipy.spatial.transform import Rotation
from .inertial_filter import ESKF,initialized
from .harvest_geometry import PoseTimeline,PoseSupportError,enu_positions,select_points
from .harvest_map import HarvestMap,CameraColorMap,mount_rotation

def stamp(msg):return int(msg.header.stamp.sec)*10**9+int(msg.header.stamp.nanosec)
def vec(v):return [v.x,v.y,v.z]

class NavigationMap:
    def __init__(self,config,method,output,session_start_ns=None,camera=None):
        if method not in ('direct','fused'):raise ValueError('method must be direct or fused')
        self.cfg=copy.deepcopy(config);self.method=method;self.out=Path(output);self.out.mkdir(parents=True,exist_ok=False);(self.out/'COLCON_IGNORE').touch()
        self.camera=camera;self.map_type=CameraColorMap if camera is not None else HarvestMap
        if camera is not None:self.cfg.update(camera_fov_only=True,camera_projection=camera.projection,camera_roi_bottom=camera.roi_bottom)
        self.origin_ready=self.cfg.get('origin_mode','configured')=='configured'
        if self.cfg.get('origin_mode','configured') not in ['first_fix','configured']:raise ValueError('Invalid origin_mode')
        if not self.origin_ready and (self.cfg.get('baseline_seed') or self.cfg.get('annotations')):raise ValueError('Annotations/previous baseline require a configured shared geodetic origin')
        self.mapper=self.map_type(self.cfg) if self.origin_ready else None
        self.p=copy.deepcopy(self.cfg['fusion']);self.p['lever_arm_imu_to_left_antenna_m']=self.cfg['imu_to_left_antenna_m'];self.p['vehicle_forward_in_imu']=mount_rotation(self.cfg).T@np.array([1.,0.,0.])
        self.sos=np.asarray(self.p['imu_filter']['sos']);self.hold=round(self.cfg.get('reorder_buffer_s',.2)*1e9);self.gap=round(self.p['max_imu_gap_s']*1e9)
        if self.hold<=0:raise ValueError('reorder_buffer_s must be positive')
        self.now=-1;self.committed=-1;self.imu_frontier=-1;self.gnss_frontier=-1;self.heap=[];self.sequence=0;self.pending=deque();self.imu=deque();self.nav=deque();self.poses=deque();self.chain=0
        self.ek=None;self.zi=None;self.filtered=None;self.latest=None;self.last_imu=None;self.first_imu=None;self.state_time=None;self.last_output=None
        self.anchor=session_start_ns;self.first_cloud=None;self.last_slot=-1;self.last_cloud=-1;self.max_dependency=-1;self.finished=False
        self.counts={'imu_processed':0,'gnss_processed':0,'invalid_imu':0,'invalid_gnss':0,'late_gnss':0,'late_imu':0,'imu_gaps':0,'initializations':0,'updates_used':0,'updates_rejected':0,'selected_scans':0,'accepted_scans':0,'rejected_scans':0,'pose_outputs':0}
        self.tf=(self.out/'trajectory.csv').open('w',newline='');self.tw=csv.writer(self.tf);self.tw.writerow(['stamp_ns','chain_id','emit_receipt_ns','max_used_arrival_ns','imu_e_m','imu_n_m','imu_u_m','ve_mps','vn_mps','vu_mps','qx','qy','qz','qw','bax','bay','baz','bgx','bgy','bgz'])
        self.af=(self.out/'scans.jsonl').open('w');self.ef=(self.out/'navigation_events.jsonl').open('w')
        self.latest_pose=None
    def log(self,kind,**values):self.ef.write(json.dumps({'event':kind,**values})+'\n')
    def push(self,topic,msg,receipt_ns):
        if self.finished:raise RuntimeError('Stream already finished')
        # ROS callback receipt clock may repeat while playback is paused.
        self.now=max(self.now,int(receipt_ns));t=stamp(msg)
        if topic=='cloud':self.cloud(msg,t);self.advance(self.now);return
        if topic=='imu':
            t+=round(self.cfg['imu_clock_shift_s']*1e9);q=[msg.orientation.x,msg.orientation.y,msg.orientation.z,msg.orientation.w];x=vec(msg.angular_velocity)+vec(msg.linear_acceleration)
            if not np.isfinite(q+x).all() or np.linalg.norm(q)<.5 or msg.orientation_covariance[0]==-1:
                self.counts['invalid_imu']+=1;return
            event={'t':t,'kind':0,'arrival':self.now,'q':q,'x':x,'raw_stamp':stamp(msg)}
        else:
            names=['source_time_valid','position_type','heading_flag_raw','satellites_used','heading_deg','latitude_deg','longitude_deg','ellipsoid_height_m']
            n={k:getattr(msg,k) for k in names};n['heading_deg']=(n['heading_deg']-self.cfg.get('gnss_heading_offset_deg',0.))%360.;n['stamp_ns']=t;n['velocity_enu_mps']=[msg.velocity_east_mps,msg.velocity_north_mps,msg.velocity_up_mps]
            n['velocity_std_mps']=[msg.velocity_east_std_mps,msg.velocity_north_std_mps,msg.velocity_up_std_mps]
            event={'t':t,'kind':1,'arrival':self.now,'nav':n}
        if t<=self.committed:
            key='late_imu' if event['kind']==0 else 'late_gnss';self.counts[key]+=1;self.log(key,stamp_ns=t,committed_ns=self.committed)
            if event['kind']==0:raise ValueError('IMU arrived beyond reorder buffer; stop instead of hiding a missing input')
            return
        if event['kind']==0:self.imu_frontier=max(self.imu_frontier,t)
        else:self.gnss_frontier=max(self.gnss_frontier,t)
        heapq.heappush(self.heap,(t,event['kind'],self.sequence,event));self.sequence+=1
        if len(self.heap)>20000:raise RuntimeError('Navigation reorder buffer exceeded limit; check source/ROS clock')
        self.advance(self.now)
    def advance(self,now,final=False):
        self.now=max(self.now,int(now))
        # ROS /clock can run ahead of callbacks on another topic. Do not commit
        # beyond either received sensor frontier. Missing GNSS messages wait;
        # bounded buffers fail visibly instead of guessing a future observation.
        watermark=self.now-self.hold if final else min(self.now,self.imu_frontier,self.gnss_frontier)-self.hold
        while self.heap and self.heap[0][0]<=watermark:
            t=self.heap[0][0];group=[]
            while self.heap and self.heap[0][0]==t:group.append(heapq.heappop(self.heap)[3])
            self.process(t,group);self.committed=t
            self.map_pending(False)
        self.map_pending(final)
        cutoff=self.committed-10_000_000_000
        for values in [self.imu,self.nav,self.poses]:
            while len(values)>2 and values[1][0]<cutoff:values.popleft()
    def reset_gap(self,t):
        if self.ek is not None and self.last_output!=self.state_time:self.emit()
        self.counts['imu_gaps']+=1;self.log('imu_gap',previous_ns=self.last_imu,next_ns=t,chain=self.chain)
        self.chain+=1;self.ek=None;self.zi=None;self.filtered=None;self.latest=None;self.last_imu=None;self.first_imu=None;self.state_time=None;self.last_output=None
    def process(self,t,events):
        self.max_dependency=max(self.max_dependency,max(e['arrival'] for e in events))
        if self.method=='fused' and self.last_imu is not None and t-self.last_imu>self.gap:self.reset_gap(t)
        if self.method=='fused' and self.ek is not None:
            self.ek.predict(self.filtered[3:],self.filtered[:3],(t-self.state_time)*1e-9);self.state_time=t
        observed=False
        for e in events:
            if e['kind']==0:
                self.counts['imu_processed']+=1;self.imu.append((e['raw_stamp'],e['q']))
                if self.method=='fused':
                    if self.last_imu is None:self.first_imu=t
                    x=np.asarray(e['x']);
                    if self.zi is None:self.zi=sosfilt_zi(self.sos)[:,:,None]*x
                    y,self.zi=sosfilt(self.sos,x[None,:],axis=0,zi=self.zi);self.filtered=y[0];self.latest=e;self.last_imu=t
            else:
                self.counts['gnss_processed']+=1;n=e['nav'];geo=[n['latitude_deg'],n['longitude_deg'],n['ellipsoid_height_m']]
                good=bool(n['source_time_valid'] and n['position_type']==4 and n['satellites_used']>0 and np.isfinite(geo).all())
                if not good:self.counts['invalid_gnss']+=1;continue
                if not self.origin_ready:
                    self.cfg['geodetic_origin']=geo;self.origin_ready=True;self.mapper=self.map_type(self.cfg)
                n['position_enu_m']=enu_positions([n],self.cfg['geodetic_origin'])[0].tolist()
                vel=np.asarray(n['velocity_enu_mps']);std=np.asarray(n['velocity_std_mps']);n['accepted_input']=bool(np.isfinite(np.r_[vel,std]).all() and np.min(std)>=0 and np.max(std)<=.5)
                heading_good=n['heading_flag_raw']==4 and np.isfinite(n['heading_deg'])
                if heading_good:self.nav.append((t,n))
                if self.method=='fused':
                    if self.ek is None:
                        eligible=self.first_imu is not None and t-self.first_imu>=500000000 and n['accepted_input'] and heading_good
                        if eligible:
                            z={'stamp_ns':np.array([self.last_imu]),'quat':np.array([self.latest['q']]),'gyro':np.array([self.latest['x'][:3]])}
                            pos,vel,rot,_=initialized(z,[n],self.p);self.ek=ESKF(pos,vel,rot,self.p);self.state_time=t;self.last_output=t-100000000;self.counts['initializations']+=1;observed=True
                    elif np.isfinite(n['position_enu_m']+n['velocity_enu_mps']).all():
                        _,nis,used=self.ek.update(np.array(n['position_enu_m']+n['velocity_enu_mps']),self.filtered[:3],n['accepted_input']);observed=True
                        self.counts['updates_used']+=int(used);self.counts['updates_rejected']+=int(not used)
                        if not used:self.log('gnss_update_rejected',stamp_ns=t,nis=float(nis),quality_eligible=n['accepted_input'])
                        if np.linalg.eigvalsh(self.ek.P)[0]<-1e-8:raise ValueError('Invalid navigation covariance')
        if self.method=='fused' and self.ek is not None and (t-self.last_output>=100000000 or observed):self.emit()
    def emit(self):
        q=Rotation.from_matrix(self.ek.r).as_quat();values=[*self.ek.p,*self.ek.v,*q,*self.ek.ba,*self.ek.bg]
        if not np.isfinite(values).all():raise ValueError('Nonfinite fused state')
        self.poses.append((self.state_time,self.chain,self.ek.p.copy(),q));self.last_output=self.state_time
        self.tw.writerow([self.state_time,self.chain,self.now,self.max_dependency,*values]);self.counts['pose_outputs']+=1
        self.latest_pose=(self.state_time,self.ek.p.copy(),q,self.ek.v.copy())
    def fused_lidar_poses(self,times):
        if len(self.poses)<2:raise PoseSupportError('Waiting for initialized fused poses')
        rows=list(self.poses);ts=np.array([x[0] for x in rows],dtype=np.int64)
        if times.min()<ts[0] or times.max()>ts[-1]:raise PoseSupportError('Outside currently available fused support')
        right=np.minimum(np.searchsorted(ts,times,side='left'),len(ts)-1);left=np.where(ts[right]==times,right,np.maximum(0,right-1));dt=ts[right]-ts[left]
        ids=np.array([x[1] for x in rows]);
        if np.any(ids[left]!=ids[right]) or np.any(dt>110000000):raise PoseSupportError('Real gap/reinitialization in fused support')
        w=np.divide(times-ts[left],dt,out=np.zeros(len(times)),where=dt>0);positions=np.array([x[2] for x in rows]);quats=np.array([x[3] for x in rows]);q0=quats[left];q1=quats[right]*np.where(np.sum(q0*quats[right],axis=1)>=0,1.,-1.)[:,None]
        q=(1-w[:,None])*q0+w[:,None]*q1;q/=np.linalg.norm(q,axis=1)[:,None];rot=Rotation.from_quat(q);pos=(1-w[:,None])*positions[left]+w[:,None]*positions[right]
        origins=pos+rot.apply(np.tile(self.cfg['lidar_in_imu_m'],(len(pos),1)));ril=Rotation.from_matrix(np.asarray(self.cfg['lidar_to_imu_rotation']).reshape(3,3))
        return origins,rot*ril
    def fused_transform(self,points,times):
        origins,rotation=self.fused_lidar_poses(times);world=origins+rotation.apply(points[:,:3])
        return np.column_stack([world,points[:,3]]).astype(np.float32),origins
    def cloud(self,msg,t):
        if self.anchor is None:self.anchor=t
        if self.first_cloud is None:self.first_cloud=t
        slot=(t-self.first_cloud)//round(self.cfg['sample_period_s']*1e9)
        if slot<=self.last_slot:return
        self.last_slot=slot;points,times,removed=(self.camera.select_scan(msg) if self.camera is not None else select_points(msg,self.cfg));self.counts['selected_scans']+=1
        if len(self.pending)>=self.cfg.get('max_pending_scans',16):raise RuntimeError('Pending map scan limit exceeded')
        self.pending.append((t,points,times,removed))
    def map_pending(self,final):
        while self.pending:
            t,pts,times,removed=self.pending[0];reason=None
            try:
                if not len(pts):raise PoseSupportError('No selected environment points')
                if self.mapper is None:raise PoseSupportError('Waiting for valid GNSS origin')
                if self.camera is not None:self.camera.pair(t)
                if self.method=='direct':
                    if not self.imu or not self.nav or min(self.imu[-1][0]+round(self.cfg['imu_clock_shift_s']*1e9),self.nav[-1][0])<times.max():raise PoseSupportError('Waiting for bracketing direct poses')
                    pose=PoseTimeline([x[0] for x in self.imu],[x[1] for x in self.imu],[x[1] for x in self.nav],self.cfg);world,origins=pose.transform(pts,times)
                    ant,rot=pose.poses(times[:1]);pos=ant[0]-rot.apply(self.cfg['imu_to_left_antenna_m'])[0];self.latest_pose=(int(times[0]),pos,rot.as_quat()[0],np.zeros(3))
                    self.tw.writerow([int(times[0]),0,self.now,self.max_dependency,*pos,0.,0.,0.,*rot.as_quat()[0],0.,0.,0.,0.,0.,0.]);self.counts['pose_outputs']+=1
                else:
                    if not self.poses or self.poses[-1][0]<times.max():raise PoseSupportError('Waiting for bracketing fused poses')
                    world,origins=self.fused_transform(pts,times)
                if self.camera is not None:
                    def camera_pose(camera_stamp):
                        ts=np.array([camera_stamp],dtype=np.int64)
                        if self.method=='direct':
                            antenna,rotation=pose.poses(ts);rr=rotation[0]
                            return antenna[0]+rr.apply(pose.pIL-pose.pIA),(rr*pose.RIL).as_matrix()
                        oo,rr=self.fused_lidar_poses(ts);return oo[0],rr[0].as_matrix()
                    world,origins,rgb,sources=self.camera.colorize(t,world,origins,times,camera_pose)
            except PoseSupportError as e:
                reason=str(e)
                if not final and self.committed-t<round(self.cfg.get('pose_wait_s',1.)*1e9):break
            if reason is None:
                color_args=(rgb,sources) if self.camera is not None else ()
                self.mapper.observe(world,origins,(t-self.anchor)/1e9,*color_args);self.mapper.stats['self_removed_points']+=removed;self.counts['accepted_scans']+=1
            else:self.counts['rejected_scans']+=1
            self.af.write(json.dumps({'stamp_ns':t,'source_time_s':(t-self.anchor)/1e9,'points':len(pts),'self_removed':removed,'accepted':reason is None,'reason':reason,'camera':self.camera.last_report if self.camera is not None and reason is None else None})+'\n');self.last_cloud=t;self.pending.popleft()
            if self.camera is not None:self.camera.discard(t)
    def finish(self):
        if self.finished:return
        if self.heap:self.advance(max(x[0] for x in self.heap)+self.hold,True)
        else:self.map_pending(True)
        if self.ek is not None and self.last_output!=self.state_time:self.emit()
        self.finished=True
    def save(self,extra=None):
        report=self.mapper.save(self.out) if self.mapper is not None and self.mapper.stats['scans'] else {'scans':0}
        report.update(method=self.method,counts=self.counts,session_start_ns=self.anchor,origin=self.cfg['geodetic_origin'] if self.origin_ready else None,origin_mode=self.cfg.get('origin_mode','configured'),feature_matching=False,saved_trajectory_loaded=False,saved_map_loaded=bool(self.cfg.get('baseline_seed')),finished=self.finished,**(extra or {}))
        (self.out/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        for f in [self.tf,self.af,self.ef]:f.flush()
        return report
    def close(self):
        for f in [self.tf,self.af,self.ef]:f.close()
