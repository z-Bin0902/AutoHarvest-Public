"""Freeze a validation-region raw-message allowlist without reading payloads."""
from bindings import *
import copy
import subprocess
import numpy as np

def main():
    if (ROOT/'config/run.json').exists():
        raise RuntimeError('Already frozen')
    old = read(OFFLINE/'config/run.json')
    seg = old['segments'][0]
    start = int(seg['start_ns'])
    end = start + 60_000_000_000
    index = Path(seg['frames'][0]['association']['source_timestamp_index'])
    bag = Path(seg['frames'][0]['association']['source_bag'])
    session = seg['frames'][0]['association']['source_session']
    split = read(SPLIT/'split_manifest.json')
    clips = read(SPLIT/'causal_clips.json')['records']
    assignments = {r['family']:r for r in split['family_assignments']}
    relevant = [r for r in clips if r['family'].startswith(session+'/')]
    anchors = sorted((max(f['header_ns'] for f in r['frames']),r) for r in relevant)
    touched = [r for t,r in anchors if start <= t <= end]
    assert touched and all(r['partition']=='val' and assignments[r['family']]['component_id']=='G03' for r in touched)
    before = max((t,r) for t,r in anchors if t<=start)
    after = min((t,r) for t,r in anchors if t>=end)
    assert before[1]['partition']==after[1]['partition']=='val'
    forbidden_camera = set()
    forbidden_cloud = set()
    for r in relevant:
        if r['partition']!='val':
            forbidden_camera.update((f['source_db'],int(f['message_id'])) for f in r['frames'])
    for r in assignments.values():
        if r['partition']!='val' and r['source_lidar_key'][0]==session:
            forbidden_cloud.add((r['source_lidar_key'][1],int(r['source_lidar_key'][2])))
    specs = [('image','camera_image_raw','/camera/image_raw'),('cloud','iv_points','/iv_points'),
             ('imu','imu_data','/imu/data'),('gnss','gnss_nav','/gnss/nav')]
    messages=[]
    with np.load(index,allow_pickle=False) as z:
        for kind,key,topic in specs:
            # Only navigation receives pre/post-roll. Camera and LiDAR payloads
            # are strictly inside the frozen sixty-second validation corridor.
            lo = start if kind in ('image','cloud') else start-3_000_000_000
            hi = end if kind in ('image','cloud') else end+1_000_000_000
            columns={s:z[key+'_'+s] for s in ['header','recorder','id','file']}
            ids = np.flatnonzero((columns['header']>=lo)&(columns['header']<=hi))
            for i in ids:
                f='rosbag2_%d.db3'%int(columns['file'][i]);mid=int(columns['id'][i])
                assert kind!='image' or (f,mid) not in forbidden_camera
                assert kind!='cloud' or (f,mid) not in forbidden_cloud
                messages.append(dict(kind=kind,topic=topic,file=f,message_id=mid,
                    stamp_ns=int(columns['header'][i]),record_ns=int(columns['recorder'][i])))
        gaps={}
        for kind,key,_ in specs:
            ts=sorted(r['stamp_ns'] for r in messages if r['kind']==kind)
            gaps[kind]=float(np.max(np.diff(ts))/1e6)
        main_gaps={}
        for kind in ['imu','gnss']:
            ts=sorted(r['stamp_ns'] for r in messages if r['kind']==kind and start<=r['stamp_ns']<=end)
            main_gaps[kind]=float(np.max(np.diff(ts))/1e6)
        assert main_gaps['imu']<=3.0 and main_gaps['gnss']<=450,main_gaps
    messages.sort(key=lambda r:(r['record_ns'],r['file'],r['message_id']))
    with (ROOT/'config/messages.jsonl').open('w') as f:
        for r in messages:f.write(json.dumps(r)+'\n')
    nav=copy.deepcopy(old['source_contract']['navigation_config'])
    nav.update(origin_mode='configured',geodetic_origin=seg['origin'],frame_id='harvest_enu_images1',
        annotations='',baseline_seed='',camera_roi_bottom=1240,camera_buffer_size=64)
    cfg=dict(schema='autohar.segformer_live_validation.v1',session=session,bag=str(bag),
        start_ns=start,end_ns=end,duration_s=60.,component='G03',split='val',roi_bottom=1240,
        source_scope='Continuous raw validation-region interval, not only labeled anchors; no test examples',
        messages=str(ROOT/'config/messages.jsonl'),navigation=nav,projection=old['source_contract']['projection'],
        new_model=str(NEW_MODEL),old_model=str(OLD_MODEL),precision='float32',input_size=512,
        runtime=str(WS/'data_o/runtime/segformer/bin/python'),domain_id=96,
        camera_buffer=64,cloud_buffer=48,prediction_queue=1,pose_buffer_seconds=10,
        max_segmentation_rate_hz=30.,pose_wait_wall_s=2.,map_points=4096,ray_budget=512,
        topic_counts={k:sum(r['kind']==k for r in messages) for k,_,_ in specs},
        source_gaps_ms=gaps,main_window_navigation_gaps_ms=main_gaps,default_model_overwritten=False,vehicle_nodes=False)
    files={}
    def pin(p,role):
        p=Path(p);files[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size,role=role)
    for model in [NEW_MODEL,OLD_MODEL]:
        for f in ['model.safetensors','config.json','preprocessor_config.json']:pin(model/f,'frozen model')
    for p in [SPLIT/'split_manifest.json',SPLIT/'causal_clips.json',index,
              RESEARCH/'segformer_b0_single/train_image.py',RESEARCH/'segformer_b0_single/plan.json',
              RESEARCH/'expanded_training_20261020/extend_segformer.py',
              PREVIOUS/'code/semantic_core.py',PREVIOUS/'code/cache_adapter.py']:
        pin(p,'bound source/metadata')
    for sub in ['src','scripts','tools']:
        for p in (WS/sub).rglob('*'):
            if (p.is_file() and not p.is_symlink() and not p.name.startswith('._')
                and '__pycache__' not in p.parts and p.suffix in ['.py','.cpp','.hpp','.h','.yaml','.yml','.xml','.sh','.json']
                and p.stat().st_size<5_000_000):pin(p,'protected workspace source')
    for p in [RESEARCH/'fusion/joint_early_training_20261023',RESEARCH/'fusion/training_priority_20261024']:
        for f in p.iterdir():
            if f.is_file() and not f.name.startswith('._') and (f.suffix=='.py' or f.name in ['gpu_sharing_policy.json','priority_policy.json','external_source_revision.json']):pin(f,'protected training source/policy')
    cfg['model_id']='segformer_extended:'+files[str(NEW_MODEL/'model.safetensors')]['sha256']
    write(ROOT/'config/run.json',cfg)
    write(ROOT/'evidence/protected_before.json',files)
    write(ROOT/'evidence/bag_stats_before.json',{str(bag/f):stat(bag/f) for f in sorted(set(r['file'] for r in messages))})
    write(ROOT/'evidence/scope.json',dict(passed=True,component='G03',partition='val',start_ns=start,end_ns=end,
        anchor_sample_ids=[r['anchor_sample_id'] for r in touched],bracketing_anchors=[before[1]['anchor_sample_id'],after[1]['anchor_sample_id']],
        forbidden_camera_keys=len(forbidden_camera),forbidden_cloud_keys=len(forbidden_cloud),
        forbidden_overlap=0,raw_payloads_opened=0,annotations_opened=0,model_selection_by_predictions=False))
    print(json.dumps(dict(counts=cfg['topic_counts'],gaps=gaps,protected=len(files),model=cfg['model_id']),ensure_ascii=False))

if __name__=='__main__':main()
