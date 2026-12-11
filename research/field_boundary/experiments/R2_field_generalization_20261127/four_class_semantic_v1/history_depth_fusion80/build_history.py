"""Build sparse, auditable history packs without loading training or held-out labels."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np

from history_inputs import (OUT,DS,H,W,S,WINDOW,agreed,collect,image_check,
                           PastMotion,navigation,fusion,rec,sources)
BASE = DS/'training80'
sys.path.insert(0,str(BASE))
from files import contract,digest,manifest,read,save_json
CACHE = OUT/'history_pixels'
META = OUT/'history_sources'


def signature():
    dependencies = [OUT/'protocol.json',OUT/'history_inputs.py',Path(__file__),DS/'motion_semantic_prior80/motion_geometry.py',
                    fusion.OUT/'calibration.json',fusion.OUT/'tools/fusion.py',fusion.OUT/'tools/recordings.py',
                    DS/'pixel_early_fusion80/cache_complete.json',DS/'split_lock.json']
    return {p.name:digest(p) for p in dependencies}


def one(item):
    role,row,sig = item
    sid = row['sample_id']
    path = CACHE/(sid+'.npz')
    target = META/(sid+'.json')
    if target.exists():
        saved = read(target)
        assert saved['build']==sig and path.is_file() and saved['sha256']==digest(path)
        return saved
    record = read(fusion.OUT/row['frame_dir']/'record.json')
    assert record['session']==row['session'] and record['camera_stamp_ns']==row['camera_stamp_ns']
    camera,current,previous = sources(record)
    tc,rc = camera['stamp_ns'],camera['receipt_ns']
    assert tc==row['camera_stamp_ns'] and current['stamp_ns']==row['lidar_stamp_ns']
    measured = np.load(BASE/'lidar_raster'/(sid+'.npy'),allow_pickle=False)[:,:,0].ravel()>0
    estimate = np.load(DS/'pixel_early_fusion80/estimated_depth'/(sid+'.npy'),allow_pickle=False).ravel()>0
    assert not np.any(measured & estimate)
    holes = ~(measured|estimate)
    holes[:W] = holes[-W:] = False
    used,z,ts,issues = [],[],[],{}
    proof, motion = None,None
    try:
        nav,proof = navigation(fusion.OUT/row['frame_dir']/'navigation.npz',tc,rc)
        assert proof['imu_max_corrected']<=tc and proof['gnss_max_header']<=tc
        assert proof['imu_max_receipt']<=rc and proof['gnss_max_receipt']<=rc
        motion = PastMotion(nav,tc)
        used,z,ts,issues = collect(record,camera,current,motion)
    except rec.PoseSupportError as e:
        issues['navigation'] = str(e)
    cells,depth,support,slot,age = agreed(z,ts,holes,tc)
    flags,cam = image_check(cells,depth,camera,previous,motion)
    assert np.all(holes[cells]) and len(np.unique(cells))==len(cells)
    assert len(used)==len(set(x['header_ns'] for x in used))
    assert all(x['last_ns']<tc and x['last_ns']<=current['stamp_ns'] and x['receipt_ns']<=rc for x in used)
    tmp = path.with_suffix('.part.npz')
    np.savez_compressed(tmp,cell=cells,depth=(depth/50).astype(np.float16),support=support,scan_slot=slot,
                        firing_age_us=age,visual=flags)
    tmp.replace(path)
    ncam = np.bincount(flags,minlength=3).tolist()
    out = dict(id=sid,role=role,session=record['session'],target_ns=tc,receipt_ns=rc,
               current_lidar=dict(header_ns=current['stamp_ns'],receipt_ns=current['receipt_ns'],
                                  message=current['id'],shard=Path(current['db']).name),
               current_camera=dict(message=camera['id'],shard=Path(camera['db']).name),sources=used,
               navigation=proof,issues=issues,previous_camera=cam,
               measured=int(measured.sum()),local=int(estimate.sum()),geometric=len(cells),kept=ncam[0]+ncam[1],
               visual_abstain=ncam[0],visual_consistent=ncam[1],visual_veto=ncam[2],sha256=digest(path),build=sig)
    save_json(target,out)
    return out


def main():
    CACHE.mkdir(exist_ok=True); META.mkdir(exist_ok=True)
    protocol,lock = contract()
    sig = signature()
    stamp = hashlib.sha256(json.dumps(sig,sort_keys=True).encode()).hexdigest()
    rows = [(role,r,stamp) for role in ('train','validation','test') for r in manifest(role,protocol,lock)]
    assert len(rows)==len(set(r['sample_id'] for _,r,_ in rows))==1863
    rows.sort(key=lambda t:(t[1]['session'],t[1]['camera_stamp_ns']))
    if '--smoke' in sys.argv:
        groups = {}
        for row in rows:
            groups.setdefault(row[1]['session'],[]).append(row)
        for g in groups.values():
            r=one(g[len(g)//2])
            print(r['id'],len(r['sources']),r['geometric'],r['kept'],r['issues'],flush=True)
        return
    index = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i,r in enumerate(pool.map(one,rows,chunksize=5),1):
            index[r['id']] = {k:r[k] for k in ('role','session','sha256','measured','local','geometric','kept',
                                                  'visual_abstain','visual_consistent','visual_veto')}
            index[r['id']]['scans'] = len(r['sources'])
            if i%30==0 or i==len(rows):
                save_json(OUT/'cache_progress.json',dict(processed=i,total=len(rows)))
                print('processed',i,'of',len(rows),flush=True)
    save_json(OUT/'cache_index.json',index)
    counts = {}
    for role in ('train','validation','test'):
        group = [v for v in index.values() if v['role']==role]
        counts[role] = dict(frames=len(group),with_history=sum(v['kept']>0 for v in group),
                            with_two_scans=sum(v['scans']>=2 for v in group),
                            **{k:sum(v[k] for v in group) for k in ('measured','local','geometric','kept','visual_abstain','visual_consistent','visual_veto')})
        assert len(group)==S['splits'][role] and counts[role]['with_history']>0
    save_json(OUT/'cache_complete.json',dict(source=sig,aggregate_sha256=digest(OUT/'cache_index.json'),counts=counts))
    print(json.dumps(counts),flush=True)

if __name__=='__main__':
    main()
