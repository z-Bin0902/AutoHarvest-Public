"""Same raw IMU/GNSS, three poses: v3, v4, and existing direct GNSS baseline."""
from bindings import *
import argparse,copy,csv,sqlite3,time
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu
from autohar_data_capture_interfaces.msg import GnssNav
from navigation_v3 import NavigationMap as Old
from navigation_v4 import NavigationMap as New
from pose_quality import require_mapping_support
from pkg_harvester_localization.harvest_geometry import PoseTimeline,PoseSupportError
from pkg_harvester_localization.harvest_map import mount_rotation

def metric(x):
    a=np.asarray(x,dtype=float)
    return dict(count=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(a.max())) if len(a) else dict(count=0)

def load(cfg,offset,duration):
    start=cfg['start_ns']+round(offset*1e9);end=start+round(duration*1e9);rows=[]
    with np.load(cfg['timestamp_index'],allow_pickle=False) as z:
        for kind,prefix in [('imu','imu_data'),('gnss','gnss_nav')]:
            r=z[prefix+'_recorder'];headers=z[prefix+'_header'];files=z[prefix+'_file'];message_ids=z[prefix+'_id']
            ids=np.flatnonzero((r>=start-3_000_000_000)&(r<=end+1_000_000_000))
            rows.extend(dict(kind=kind,record_ns=int(r[i]),stamp_ns=int(headers[i]),file=int(files[i]),id=int(message_ids[i])) for i in ids)
    messages=[]
    for number in sorted({r['file'] for r in rows}):
        con=sqlite3.connect((Path(cfg['bag'])/f'rosbag2_{number}.db3').as_uri()+'?mode=ro&immutable=1',uri=True)
        con.execute('PRAGMA query_only=ON');selected=[r for r in rows if r['file']==number]
        for i in range(0,len(selected),512):
            batch=selected[i:i+512];ids=[r['id'] for r in batch]
            data=dict(con.execute('SELECT id,data FROM messages WHERE id IN ('+','.join('?' for _ in ids)+')',ids))
            for r in batch:
                payload=data[r['id']];msg=deserialize_message(payload,Imu if r['kind']=='imu' else GnssNav)
                assert stamp(msg)==r['stamp_ns'];r['cdr_sha256']=hashlib.sha256(payload).hexdigest();messages.append((r,msg))
        con.close()
    messages.sort(key=lambda v:(v[0]['record_ns'],v[0]['file'],v[0]['id']))
    return messages,start,end

def analyze(folder,cfg,start,end,wall):
    data=list(csv.DictReader((folder/'trajectory.csv').open()))
    ts=np.array([int(r['stamp_ns']) for r in data],np.int64)
    chain=np.array([int(r['chain_id']) for r in data])
    p=np.array([[float(r[k]) for k in ['imu_e_m','imu_n_m','imu_u_m']] for r in data])
    v=np.array([[float(r[k]) for k in ['ve_mps','vn_mps','vu_mps']] for r in data])
    q=np.array([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in data])
    rotation=Rotation.from_quat(q);antenna=p+rotation.apply(cfg['navigation']['imu_to_left_antenna_m'])
    events=[json.loads(l) for l in (folder/'navigation_events.jsonl').read_text().splitlines()]
    gnss=[e for e in events if e['event']=='gnss_position_velocity' and e['used'] and start<=e['stamp_ns']<=end]
    residual=[]
    for e in gnss:
        i=np.searchsorted(ts,e['stamp_ns']);assert ts[i]==e['stamp_ns']
        residual.append(float(np.linalg.norm(antenna[i,:2]-e['measurement'][:2])))
    dt=np.diff(ts)*1e-9;selection=(chain[1:]==chain[:-1])&(ts[1:]>=start)&(ts[1:]<=end)
    step=np.linalg.norm((np.diff(p,axis=0)-.5*(v[1:]+v[:-1])*dt[:,None])[:,:2],axis=1)
    boundaries=[dict(before_s=(int(ts[i-1])-cfg['bag_start_ns'])*1e-9,after_s=(int(ts[i])-cfg['bag_start_ns'])*1e-9,
        no_pose_s=float(dt[i-1])) for i in np.flatnonzero(chain[1:]!=chain[:-1])+1 if ts[i]>=start and ts[i]<=end]
    qualpath=folder/'pose_quality.jsonl'
    qualities={int(r['stamp_ns']):r for r in map(json.loads,qualpath.read_text().splitlines())} if qualpath.exists() else {}
    pose_rows=[(int(t),int(c),xyz,quat) for t,c,xyz,quat in zip(ts,chain,p,q)]
    intervals=[dict(start_ns=e['start_ns'],end_ns=e['end_ns']) for e in events if e['event']=='imu_loss_interval']
    reasons=Counter();support=0;attempts=0
    # Independent admission probe on camera source stamps, including the next
    # 150 ms of potential raw LiDAR support. No camera/LiDAR payload is loaded.
    with np.load(cfg['timestamp_index'],allow_pickle=False) as z:
        all_times=z['camera_image_raw_header'];times=all_times[(all_times>=start)&(all_times<=end)][::2]
    from pkg_harvester_localization.navigation_stream import NavigationMap as Original
    from types import SimpleNamespace
    for t in times:
        attempts+=1
        try:
            Original.fused_lidar_poses(SimpleNamespace(poses=pose_rows,cfg=cfg['navigation']),np.array([t,t+150_000_000],np.int64))
            if qualpath.exists():require_mapping_support(pose_rows,qualities,intervals,t,t+150_000_000)
            support+=1
        except PoseSupportError as exc:reasons[str(exc)]+=1
    result=dict(**read(folder/'result.json'),wall_s=wall,main_window_pose_boundaries=boundaries,
        gnss_input_consistency_horizontal_m=metric(residual),within_chain_motion_residual_m=metric(step[selection]),
        support_probe=dict(attempts=attempts,accepted=support,reasons=dict(reasons),is_actual_map=False),
        quality_states=dict(Counter(q['reason'] for t,q in qualities.items() if start<=t<=end)),
        rejoin_events=[e for e in events if e['event']=='map_rejoin_check'])
    write(folder/'analysis.json',result);return result

def run(cfg,offset,duration,out):
    out.mkdir(parents=True,exist_ok=False);messages,start,end=load(cfg,offset,duration)
    write(out/'config.json',cfg)
    write(out/'raw_navigation_manifest.json',[r for r,_ in messages])
    results={}
    for label,cls in [('v3',Old),('v4',New)]:
        t0=time.monotonic();nav=cls(cfg['navigation'],'fused',out/label,start)
        for r,m in messages:nav.push(r['kind'],m,r['record_ns'])
        nav.finish();nav.save();nav.close();results[label]=analyze(out/label,cfg,start,end,time.monotonic()-t0)
    imus=[m for r,m in messages if r['kind']=='imu'];gnss=[]
    for r,m in messages:
        if r['kind']!='gnss':continue
        names=['source_time_valid','position_type','heading_flag_raw','satellites_used','latitude_deg','longitude_deg','ellipsoid_height_m']
        n={k:getattr(m,k) for k in names};n.update(stamp_ns=stamp(m),heading_deg=(m.heading_deg-cfg['navigation']['gnss_heading_offset_deg'])%360);gnss.append(n)
    timeline=PoseTimeline([stamp(m) for m in imus],[[m.orientation.x,m.orientation.y,m.orientation.z,m.orientation.w] for m in imus],gnss,cfg['navigation'])
    direct=[]
    for n in gnss:
        t=n['stamp_ns']
        if not start<=t<=end:continue
        try:
            ant,rot=timeline.poses(np.array([t],np.int64));p=ant[0]-rot.apply(cfg['navigation']['imu_to_left_antenna_m'])[0]
            direct.append(dict(stamp_ns=t,position=p.tolist(),quaternion=rot.as_quat()[0].tolist(),antenna=ant[0].tolist()))
        except PoseSupportError:pass
    write(out/'direct_gnss.json',direct)
    result=dict(source_start_ns=start,source_end_ns=end,source_offset_s=offset,duration_s=duration,
        processed=dict(Counter(r['kind'] for r,_ in messages)),comparison=results,
        direct_gnss_samples=len(direct),independent_accuracy=False,originals_opened_read_only=True)
    write(out/'comparison.json',result)
    print(json.dumps(dict(output=str(out),counts={k:v['counts'] for k,v in results.items()},
        probe={k:v['support_probe'] for k,v in results.items()})),flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--config',default=str(ROOT/'config/run.json'))
    ap.add_argument('--offset',type=float,default=1025.);ap.add_argument('--duration',type=float,default=35.)
    ap.add_argument('--output',required=True);args=ap.parse_args()
    run(read(args.config),args.offset,args.duration,Path(args.output))
