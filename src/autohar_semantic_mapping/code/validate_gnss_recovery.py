"""Offline regression of the production GNSS policy, with independently gated observations."""
from bindings import *
import copy,csv,sqlite3,subprocess
from types import SimpleNamespace as NS
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Imu
from autohar_data_capture_interfaces.msg import GnssNav
from validate_navigation_cpp import cpp,compare,event,synthetic
from navigation_v4 import NavigationMap

def message(e):
    h=NS(stamp=NS(sec=e['raw']//10**9,nanosec=e['raw']%10**9))
    v=lambda a:NS(x=a[0],y=a[1],z=a[2])
    if e['kind']==0:
        return 'imu',NS(header=h,orientation=NS(**dict(zip(['x','y','z','w'],e['q']))),
          angular_velocity=v(e['x'][:3]),linear_acceleration=v(e['x'][3:]),orientation_covariance=[0.]*9)
    n=e['nav'];d={k:n[k] for k in ['source_time_valid','position_type','heading_flag_raw','satellites_used','latitude_deg','longitude_deg','ellipsoid_height_m','hdop','pdop']}
    d['heading_deg']=n.get('raw_heading_deg',n['heading_deg'])
    for i,k in enumerate(['east','north','up']):
        d['velocity_'+k+'_mps']=n['velocity_enu_mps'][i];d['velocity_'+k+'_std_mps']=n['velocity_std_mps'][i]
    for i,k in enumerate(['x','y','z']):d['ecef_'+k+'_std_m']=n['ecef_std_m'][i]
    return 'gnss',NS(header=h,**d)

def run_case(cfg,dest,events):
    dest.mkdir(parents=True,exist_ok=False);ev=dest/'events.jsonl'
    ev.write_text(''.join(json.dumps(e)+'\n' for e in events))
    ref=NavigationMap(cfg['navigation'],'fused',dest/'reference',cfg['start_ns'])
    try:
        for e in events:
            kind,m=message(e);ref.push(kind,m,e['arrival'])
        ref.finish();ref.save()
    finally:ref.close()
    cpp(cfg,dest/'cpp',ev)
    result=compare(dest/'reference',dest/'cpp/navigation')
    qualities=[json.loads(l) for l in (dest/'cpp/navigation/pose_quality.jsonl').read_text().splitlines()]
    stable=[q for q in qualities if q['stamp_ns']>=cfg['start_ns']+2_000_000_000]
    result['eligible_fraction']=sum(q['map_eligible'] for q in stable)/max(1,len(stable))
    write(dest/'parity.json',result);print(dest.name,result['maximum_state_difference'],result['eligible_fraction'],flush=True)
    return qualities

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    cfg=read(WS/'data/analysis/gnss_recording_20261104/preserved_config.json')
    live=read(WS/'src/pkg_harvester_walk_runtime/config/sensors.json')['navigation']
    cfg['source_mode']='live_topics'
    events=[];connections={}
    with np.load(cfg['timestamp_index'],allow_pickle=False) as z:
        for kind,prefix in [('imu','imu_data'),('gnss','gnss_nav')]:
            for number,mid,receipt in zip(z[prefix+'_file'],z[prefix+'_id'],z[prefix+'_recorder']):
                number=int(number)
                if number not in connections:connections[number]=sqlite3.connect((Path(cfg['bag'])/('rosbag2_'+str(number)+'.db3')).as_uri()+'?mode=ro&immutable=1',uri=True)
                payload=connections[number].execute('SELECT data FROM messages WHERE id=?',(int(mid),)).fetchone()[0]
                events.append(event(kind,deserialize_message(payload,Imu if kind=='imu' else GnssNav),int(receipt),cfg))
    for c in connections.values():c.close()
    events.sort(key=lambda e:(e['arrival'],e['kind']))
    q=run_case(cfg,out/'recorded',events);write(out/'config.json',cfg)
    # Use actual stationary synthetic inputs, then inject independent failures.
    base=read(WS/'data/analysis/full_load_20261104_cpp_parity_v2/synthetic/normal/cpp/navigation_cpp_config.json')
    base['source_mode']='live_topics';base['navigation']['pose_quality']=live['pose_quality']
    for k in ['process_noise_density','nis_gate_dof3']:base['navigation']['fusion'][k]=live['fusion'][k]
    original=[json.loads(l) for l in (WS/'data/analysis/full_load_20261104_cpp_parity_v2/synthetic/normal/events.jsonl').read_text().splitlines()]
    base['start_ns']=1_000_000_000
    for case in ['bad_speed','bad_position','bad_heading','no_imu','imu_acceleration','gnss_lost','shifted_fix','shifted_heading','no_imu_bad_velocity']:
        selected=[]
        for e in copy.deepcopy(original):
            t=e['t']
            if case in ('no_imu','no_imu_bad_velocity') and e['kind']==0:continue
            if case=='gnss_lost' and e['kind']==1 and t>2_000_000_000:continue
            if case=='imu_acceleration' and e['kind']==0 and t>2_000_000_000:e['x'][3]+=4.
            if e['kind']==1 and t==2_600_000_000:
                if case=='bad_speed':e['nav']['velocity_enu_mps']=[10.,0.,0.]
                if case=='bad_position':e['nav']['latitude_deg']+=.001
                if case=='bad_heading':e['nav']['heading_deg']=e['nav']['raw_heading_deg']=90.
            if e['kind']==1 and t>=3_000_000_000:
                if case=='shifted_fix':e['nav']['latitude_deg']+=5./111000.
                if case=='shifted_heading':e['nav']['heading_deg']=e['nav']['raw_heading_deg']=90.
                if case=='no_imu_bad_velocity':e['nav']['velocity_std_mps']=[.51]*3
            selected.append(e)
        quality=run_case(base,out/case,selected)
        tail=[x for x in quality if x['stamp_ns']>3_000_000_000]
        if case in ('shifted_fix','shifted_heading'):
            after=[q for q in tail if q['stamp_ns']>=3_400_000_000]
            assert after and all(not q['map_eligible'] and not q['drive_eligible'] for q in after)
            assert any(not q['join_ok'] for q in after)
        elif case=='no_imu_bad_velocity':
            assert len(tail)>=38 and all(q['map_eligible'] and not q['drive_eligible'] and
                q['velocity_source']=='position_difference' for q in tail)
        elif case=='gnss_lost':assert not any(x['drive_eligible'] or x['map_eligible'] for x in tail)
        elif case in ('bad_speed','bad_position','bad_heading','no_imu','imu_acceleration'):assert all(x['map_eligible'] for x in tail)
    print('Navigation recorded/synthetic checks passed',flush=True)
if __name__=='__main__':main()
