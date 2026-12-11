"""Bounded raw navigation replay, CPU only; no images, LiDAR, GPU or ROS graph."""
from bindings import *
import copy,csv,time,resource
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from validate_recorded_navigation import load,analyze
from navigation_v4 import NavigationMap
from rigid_reference import reference_state

def main():
    cfg=read(ROOT/'config/run.json');base=read(Path(read(ROOT/'evidence/base_snapshot.json')['base'])/'config/run.json')
    out=ROOT/'results/turn_navigation_check';out.mkdir(exist_ok=False)
    offset=1025.;duration=35.
    messages,start,end=load(cfg,offset,duration)
    write(out/'raw_navigation_manifest.json',[r for r,_ in messages])
    results={};trajectories={}
    for label,config in [('previous_parameters',base),('measured_parameters',cfg)]:
        began=time.monotonic();nav=NavigationMap(copy.deepcopy(config['navigation']),'fused',out/label,start)
        for r,msg in messages:nav.push(r['kind'],msg,r['record_ns'])
        nav.finish();nav.save();nav.close()
        results[label]=analyze(out/label,config,start,end,time.monotonic()-began)
        trajectories[label]=list(csv.DictReader((out/label/'trajectory.csv').open()))
    new=trajectories['measured_parameters'];rows=[];max_error=0.;yaws=[]
    for row in new:
        t=int(row['stamp_ns']);p=np.array([float(row[k]) for k in ['imu_e_m','imu_n_m','imu_u_m']]);q=np.array([float(row[k]) for k in ['qx','qy','qz','qw']])
        state=reference_state(t,int(row['chain_id']),p,q,cfg['navigation'])
        rc=np.asarray(state['vehicle_geometry']['rotation_world_from_C']);c=np.asarray(state['points']['vehicle'])
        expected=c+rc@np.array([1.6,-.35,2.9]);max_error=max(max_error,float(np.linalg.norm(p-expected)))
        rows.append(state)
        if start<=t<=end:yaws.append(state['yaw_rad'])
    with (out/'measured_reference_states.jsonl').open('w') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    old_by={r['stamp_ns']:r for r in trajectories['previous_parameters']};deltas=[]
    for r in new:
        if r['stamp_ns'] in old_by:
            a=old_by[r['stamp_ns']];deltas.append([float(r[k])-float(a[k]) for k in ['imu_e_m','imu_n_m','imu_u_m']])
    d=np.asarray(deltas);yaw_span=float(np.ptp(np.unwrap(yaws))*180/np.pi)
    summary=dict(source_offset_s=offset,main_window_s=duration,navigation_warmup_s=3,tail_s=1,
        read_only_input_counts=dict(Counter(r['kind'] for r,_ in messages)),results=results,
        current_reference_states=len(rows),body_offset_roundtrip_max_m=max_error,
        yaw_span_deg=yaw_span,common_state_comparison_count=len(d),
        changed_imu_position_delta_m=dict(horizontal_p95=float(np.percentile(np.linalg.norm(d[:,:2],axis=1),95)),vertical_median=float(np.median(d[:,2]))),
        independent_accuracy=False,semantic_map_recomputed=False,gpu_inference_started=False,
        ros_graph_started=False,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(out/'summary.json',summary)
    assert max_error<1e-10
    assert all(x['counts']['imu_processed']>0 and x['counts']['gnss_processed']>0 for x in results.values())
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},ensure_ascii=False))
if __name__=='__main__':main()
