"""CPU profiling of actual validation geometry; synthetic probabilities only for timing."""
from bindings import *
import csv,sqlite3,threading,cProfile,pstats,time
from types import SimpleNamespace
from collections import OrderedDict,deque
import numpy as np
from sensor_msgs.msg import Image,PointCloud2
from raw_messages import LazyMessage
from mapping_node import LiveMap
from bag_index import TOPICS
from pkg_harvester_localization.camera_color import CameraColorizer
from semantic_v3 import UpdateConfig
from semantic_fast import SemanticMap
from fast_transform import bind_geometry
from semantic_core import Observation
from incremental_geometry import IncrementalGeometry

def main():
    run=ROOT/'results/bag_20261027T082350Z';cfg=read(run/'replay_config.json')
    row=[json.loads(l) for l in (run/'mapping.jsonl').read_text().splitlines() if json.loads(l).get('accepted')][5]
    t=row['source_stamp_ns'];ct=row['lidar_stamp_ns'];camera=CameraColorizer(cfg['navigation'],projection=cfg['projection'])
    clouds=OrderedDict()
    with np.load(cfg['timestamp_index']) as z:
        for kind,target in [('image',t),('cloud',ct)]:
            prefix=TOPICS[kind].strip('/').replace('/','_');ts=z[prefix+'_header']
            take=np.flatnonzero(abs(ts-target)<200000000)
            for i in take:
                file=Path(cfg['bag'])/f'rosbag2_{int(z[prefix+"_file"][i])}.db3'
                con=sqlite3.connect(file.as_uri()+'?mode=ro&immutable=1',uri=True)
                raw=con.execute('SELECT data FROM messages WHERE id=?',(int(z[prefix+'_id'][i]),)).fetchone()[0];con.close()
                msg=LazyMessage(raw,Image if kind=='image' else PointCloud2,image=kind=='image')
                if kind=='image':camera.add_image(msg)
                else:clouds[stamp(msg)]=msg
    with (run/'navigation/trajectory.csv').open() as f:
        rows=list(csv.DictReader(f))
    poses=[(int(r['stamp_ns']),int(r['chain_id']),np.array([float(r[k]) for k in ['imu_e_m','imu_n_m','imu_u_m']]),
            np.array([float(r[k]) for k in ['qx','qy','qz','qw']])) for r in rows if abs(int(r['stamp_ns'])-t)<5e9]
    fake=SimpleNamespace(cfg=cfg,navcfg=cfg['navigation'],cache_lock=threading.Lock(),nav_lock=threading.Lock(),
                         clouds=clouds,camera=camera,nav=SimpleNamespace(poses=poses))
    function=bind_geometry(LiveMap.geometry_for)
    original=LiveMap.geometry_for(fake,t)
    pro=cProfile.Profile();pro.enable();start=time.monotonic();g=function(fake,t);elapsed=time.monotonic()-start;pro.disable()
    np.testing.assert_allclose(g['world'],original['world'],atol=2e-5)
    for field in ['point_index','u','v','point_time_ns']:
        np.testing.assert_array_equal(g['sources'][field],original['sources'][field])
    print('actual_frame_transform_projection_equivalence_passed',flush=True)
    with (ROOT/'evidence/profile_geometry.txt').open('w') as f:pstats.Stats(pro,stream=f).sort_stats('cumulative').print_stats(45)
    s=g['sources'];uv=np.column_stack([s['u'],s['v']]);p=np.tile([.97,.01,.01,.01],(len(uv),1))
    o=Observation(str(t),t,cfg['session'],cfg['model_id'],cfg['navigation']['frame_id'],tuple(cfg['navigation']['geodetic_origin']),
        g['chain'],g['world'][:,:3],p,uv,np.ones(len(uv),bool),s['point_index'],s['point_time_ns'],dict(camera_stamp_ns=t,lidar_stamp_ns=ct))
    binding=dict(model_id=o.model_id,frame_id=o.frame_id,origin=o.origin,session=o.session)
    pro=cProfile.Profile();pro.enable()
    for planar in [False,True]:SemanticMap(UpdateConfig(),planar=planar,**binding).observe(o)
    pro.disable()
    with (ROOT/'evidence/profile_semantic.txt').open('w') as f:pstats.Stats(pro,stream=f).sort_stats('cumulative').print_stats(45)
    geo=IncrementalGeometry(cfg['navigation']);pro=cProfile.Profile();pro.enable()
    geo.observe(np.concatenate([g['geometry_world'],g['world']]),np.concatenate([g['geometry_origins'],g['origins']]),1.)
    pro.disable()
    with (ROOT/'evidence/profile_insert.txt').open('w') as f:pstats.Stats(pro,stream=f).sort_stats('cumulative').print_stats(35)
    np.savez_compressed(ROOT/'evidence/profile_geometry_input.npz',world=g['world'],geometry_world=g['geometry_world'],
        origins=g['origins'],geometry_origins=g['geometry_origins'],pixels=uv,point_index=s['point_index'],point_time_ns=s['point_time_ns'],
        camera_stamp_ns=t,lidar_stamp_ns=ct)
    print('geometry_elapsed_s',elapsed,flush=True)

if __name__=='__main__':main()
