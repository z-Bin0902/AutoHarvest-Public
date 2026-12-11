"""Exercise actual publisher/consumer methods with saved poses, without ROS spin or GPU."""
from bindings import *
from types import SimpleNamespace
from collections import deque
import csv,threading,time
import numpy as np
from std_msgs.msg import String
from navigation_node import NavigationProvider
from native_node import LiveMap
from viewer_node import Viewer
from rigid_reference import ReferenceBuffer

def main():
    old=Path('/home/router/Data/semantic_mapping_v3_20261027T074903Z/results/bag_20261027T095509Z')
    cfg=read(old/'replay_config.json');cfg['display_pose_reference']='imu';cfg['display_pose_time']='map'
    with (old/'navigation/trajectory.csv').open() as f:raw=list(csv.DictReader(f))
    rows=[(int(v['stamp_ns']),int(v['chain_id']),np.array([float(v[k]) for k in ['imu_e_m','imu_n_m','imu_u_m']]),
           np.array([float(v[k]) for k in ['qx','qy','qz','qw']])) for v in raw]
    map_row=[json.loads(l) for l in (old/'mapping.jsonl').read_text().splitlines() if json.loads(l)['accepted']][-1]
    t=map_row['source_stamp_ns'];support=[r for r in rows if t-1_000_000_000<=r[0]<=t+300_000_000]
    published=[]
    provider=SimpleNamespace(core=SimpleNamespace(poses=deque(support),counts={},last_output=support[-1][0]),
        cfg=cfg,last_emitted=-1,last_publish_wall=0,context=SimpleNamespace(ok=lambda:True),
        publisher=SimpleNamespace(publish=lambda msg:published.append(msg)))
    NavigationProvider.publish_new(provider,force=True)
    assert len(published)==1
    data=json.loads(published[0].data)
    receiver=SimpleNamespace(navcfg=cfg['navigation'],nav=SimpleNamespace(poses=deque(),counts={}),
        nav_lock=threading.Lock(),condition=threading.Condition())
    LiveMap.receive_poses(receiver,published[0]);assert len(receiver.nav.poses)==len(data['poses'])
    final=read(old/'viewer_final.json');maps=[{}, {tuple(r[:3]):r for r in final['rows']}]
    viewer=SimpleNamespace(cfg=cfg,lock=threading.Lock(),references=ReferenceBuffer(cfg['navigation']),
        map_stamp=t,maps=maps,batches=deque(),seq=final['seq'],pose=None,seg=final['seg'],mapping=map_row)
    Viewer.receive_pose(viewer,published[0]);state=Viewer.state(viewer,-1,1)
    assert state['map_reference']['stamp_ns']==t
    assert state['latest_reference']['stamp_ns']>t
    assert state['reference_error'] is None
    np.testing.assert_allclose(data['reference_points']['points']['imu'],support[-1][2],atol=1e-12)
    wrong=dict(data,position_reference='lidar_origin')
    rejected=0
    for fn,obj in [(LiveMap.receive_poses,receiver),(Viewer.receive_pose,viewer)]:
        try:fn(obj,String(data=json.dumps(wrong)))
        except ValueError:rejected+=1
    assert rejected==2
    write(ROOT/'evidence/pose_wiring.json',dict(passed=True,published_contract={k:data[k] for k in
        ['reference_schema','position_reference','rotation_from','rotation_to','frame_id']},
        source=str(old),source_map_stamp_ns=t,map_display_stamp_ns=state['map_reference']['stamp_ns'],
        latest_pose_stamp_ns=state['latest_reference']['stamp_ns'],wrong_reference_rejected_by_both_consumers=True,
        actual_methods_exercised=['NavigationProvider.publish_new','LiveMap.receive_poses','Viewer.receive_pose','Viewer.state'],
        ros_processes_started=False,gpu_inference_started=False))
    write(ROOT/'results/display_fixture.json',state)
    print(json.dumps(read(ROOT/'evidence/pose_wiring.json'),ensure_ascii=False))

if __name__=='__main__':main()
