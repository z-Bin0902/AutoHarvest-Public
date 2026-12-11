"""Recorded and fault-injection parity checks for the complete C++ navigation core."""
from bindings import *
import argparse
import copy
import csv
import sqlite3
import subprocess
from types import SimpleNamespace as NS
import numpy as np
from scipy.spatial.transform import Rotation
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu
from autohar_data_capture_interfaces.msg import GnssNav
from navigation_cpp import prepare, executable
from navigation_v4 import NavigationMap

def event(kind,msg,receipt,cfg):
    t=stamp(msg);nav=cfg['navigation']
    e=dict(kind=0 if kind=='imu' else 1,raw=t,t=t,arrival=int(receipt))
    if kind=='imu':
        e.update(t=t+round(nav['imu_clock_shift_s']*1e9),
            q=[getattr(msg.orientation,k) for k in ['x','y','z','w']],
            x=[getattr(v,k) for v in [msg.angular_velocity,msg.linear_acceleration] for k in ['x','y','z']],
            orientation_valid=bool(msg.orientation_covariance[0]!=-1))
    else:
        n={k:getattr(msg,k) for k in ['source_time_valid','position_type','heading_flag_raw','satellites_used',
            'heading_deg','latitude_deg','longitude_deg','ellipsoid_height_m','hdop','pdop']}
        n.update(heading_deg=(msg.heading_deg-nav.get('gnss_heading_offset_deg',0.))%360,
            raw_heading_deg=msg.heading_deg,
            velocity_enu_mps=[getattr(msg,'velocity_'+k+'_mps') for k in ['east','north','up']],
            velocity_std_mps=[getattr(msg,'velocity_'+k+'_std_mps') for k in ['east','north','up']],
            ecef_std_m=[getattr(msg,'ecef_'+k+'_std_m') for k in ['x','y','z']])
        e['nav']=n
    return e

def compare(reference,native,tolerance=1e-7):
    def trajectory(path):
        with (path/'trajectory.csv').open() as f:return list(csv.DictReader(f))
    a,b=trajectory(reference),trajectory(native)
    assert len(a)==len(b),(len(a),len(b))
    for x,y in zip(a,b):
        assert (x['stamp_ns'],x['chain_id'])==(y['stamp_ns'],y['chain_id'])
    fields=['imu_e_m','imu_n_m','imu_u_m','ve_mps','vn_mps','vu_mps','bax','bay','baz','bgx','bgy','bgz']
    av=np.array([[float(r[k]) for k in fields] for r in a]);bv=np.array([[float(r[k]) for k in fields] for r in b])
    np.testing.assert_allclose(av,bv,rtol=0,atol=tolerance)
    qa=np.array([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in a])
    qb=np.array([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in b])
    qb*=np.where(np.sum(qa*qb,axis=1)>=0,1.,-1.)[:,None]
    np.testing.assert_allclose(qa,qb,rtol=0,atol=tolerance)
    def quality(path):return [json.loads(l) for l in (path/'pose_quality.jsonl').read_text().splitlines()]
    aa,bb=quality(reference),quality(native);assert len(aa)==len(bb)
    keys=['stamp_ns','chain','map_eligible','drive_eligible','reason','mode','join_ok','consecutive_good_fixes','required_good_fixes']
    for x,y in zip(aa,bb):
        for k in keys:assert x.get(k)==y.get(k),(k,x,y)
        for k in ['position_std_m','rotation_std_deg','yaw_std_deg','gnss_age_s','heading_age_s']:
            if x.get(k) is None:assert y.get(k) is None
            else:np.testing.assert_allclose(x[k],y[k],rtol=0,atol=tolerance)
    ac,bc=read(reference/'result.json')['counts'],read(native/'result.json')['counts']
    # Receipt-order bookkeeping may differ between ROS callback scheduling and original source order.
    for k,v in ac.items():
        if k not in ('imu_stalled_advances','gnss_stalled_advances'):assert v==bc[k],(k,v,bc[k])
    return dict(rows=len(a),maximum_state_difference=float(np.max(np.abs(av-bv))),
        maximum_quaternion_difference=float(np.max(np.abs(qa-qb))),quality_and_decisions_equal=True,counts=bc)

def cpp(cfg,out,events):
    config=prepare(cfg,out)
    subprocess.run([executable(),'--config',str(config),'--output',str(out),'--events',str(events)],check=True,timeout=90)

def recorded(reference,out):
    cfg=read(reference/'replay_config.json');connections={}
    out.mkdir(parents=True,exist_ok=False);events=out/'events.jsonl'
    try:
        with (reference/'source_messages.csv').open() as f,events.open('w') as target:
            for row in csv.DictReader(f):
                kind=row['kind']
                if kind not in ('imu','gnss'):continue
                number=int(row['file'])
                if number not in connections:
                    path=Path(cfg['bag'])/f'rosbag2_{number}.db3'
                    connections[number]=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
                payload=connections[number].execute('SELECT data FROM messages WHERE id=?',(int(row['id']),)).fetchone()[0]
                msg=deserialize_message(payload,Imu if kind=='imu' else GnssNav)
                target.write(json.dumps(event(kind,msg,int(row['record_ns']),cfg))+'\n')
    finally:
        for c in connections.values():c.close()
    cpp(cfg,out,events)
    result=compare(reference/'navigation',out/'navigation')
    write(out/'parity.json',result);return result

def synthetic(base,out):
    results={}
    cases=['normal','short_gap','long_gap','gnss_only_recovery','gnss_loss','rejected_heading','priority_long_gap']
    for case in cases:
        cfg=copy.deepcopy(base);cfg['source_mode']='live_topics'
        nav=cfg['navigation'];nav['gnss_heading_offset_deg']=0.;nav['imu_clock_shift_s']=0.
        nav['pose_quality'].update(continuity='gnss_priority' if case in ['gnss_only_recovery','gnss_loss','priority_long_gap'] else 'strict',
            gnss_only_map_eligible=True,imu_bridge_max_s=3.)
        dest=out/case;dest.mkdir(parents=True)
        ref=NavigationMap(nav,'fused',dest/'reference',1_000_000_000)
        rot=Rotation.from_euler('y',nav['mount_pitch_deg'],degrees=True);q=rot.as_quat();acc=rot.inv().apply([0,0,9.81])
        v=lambda x,y,z:NS(x=x,y=y,z=z)
        filename=dest/'events.jsonl'
        with filename.open('w') as stream:
            for t in range(1_000_000_000,5_000_000_001,2_000_000):
                skip=((case=='short_gap' and 2_400_000_000<t<2_406_000_000) or
                    (case in ['long_gap','priority_long_gap'] and 2_400_000_000<t<3_400_000_000) or
                    (case=='gnss_only_recovery' and t<2_000_000_000))
                header=NS(stamp=NS(sec=t//10**9,nanosec=t%10**9))
                items=[]
                if not skip:items.append(('imu',NS(header=header,orientation=NS(x=q[0],y=q[1],z=q[2],w=q[3]),
                    angular_velocity=v(0,0,0),linear_acceleration=v(*acc),orientation_covariance=[0.]*9)))
                if t%200_000_000==0 and not(case=='gnss_loss' and 2_400_000_000<t<3_400_000_000) and not(case=='long_gap' and skip):
                    g=nav['geodetic_origin']
                    items.append(('gnss',NS(header=header,source_time_valid=True,position_type=4,heading_flag_raw=4,satellites_used=20,
                        heading_deg=90. if case=='rejected_heading' and t==2_600_000_000 else 180.,
                        latitude_deg=g[0],longitude_deg=g[1],ellipsoid_height_m=g[2],
                        velocity_east_mps=0.,velocity_north_mps=0.,velocity_up_mps=0.,
                        velocity_east_std_mps=.02,velocity_north_std_mps=.02,velocity_up_std_mps=.03,
                        ecef_x_std_m=.01,ecef_y_std_m=.01,ecef_z_std_m=.02,hdop=.8,pdop=1.2)))
                for kind,msg in items:
                    receipt=t+300_000_000;ref.push(kind,msg,receipt)
                    stream.write(json.dumps(event(kind,msg,receipt,cfg))+'\n')
        ref.finish();ref.save();ref.close();cpp(cfg,dest/'cpp',filename)
        results[case]=compare(dest/'reference',dest/'cpp/navigation')
        print('PARITY',case,results[case]['rows'],flush=True)
    write(out/'synthetic_parity.json',results);return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    result=recorded(args.reference,args.output/'recorded');print('RECORDED',json.dumps(result),flush=True)
    synthetic(read(args.reference/'replay_config.json'),args.output/'synthetic')
if __name__=='__main__':main()
