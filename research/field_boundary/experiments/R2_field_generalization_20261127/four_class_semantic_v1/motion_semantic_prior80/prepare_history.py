"""Cache only the previous-time forecast. Current RGB, current points and labels are not read."""
import collections
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from motion_geometry import OUT, ROOT, RELEASE, HORIZON_NS, navigation, PastMotion, past_returns, project_correspondences, rec, fusion

CACHE = OUT/'geometry'
VERSION = hashlib.sha256(Path(__file__).read_bytes()+(OUT/'motion_geometry.py').read_bytes()+
                         (RELEASE/'calibration.json').read_bytes()+
                         (fusion.WS/'src/pkg_harvester_walk_runtime/config/sensors.json').read_bytes()).hexdigest()


def atomic_json(path, what):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(what,ensure_ascii=False,indent=2))
    temp.replace(path)


def prepare(row):
    sid = row['sample_id']
    dest = CACHE/(sid+'.npz')
    if dest.exists():
        with np.load(dest,allow_pickle=False) as f:
            meta = json.loads(f['metadata'].item())
        if meta['version'] == VERSION:
            return meta
    d = RELEASE/row['frame_dir']
    info = json.loads((d/'record.json').read_text())
    previous = info['previous']
    m = dict(sample_id=sid, session=row['session'], version=VERSION, points=0)
    keys, delta = np.empty(0,np.int32), np.empty((0,2),np.float16)
    if not previous or not (d/'previous.png').is_file():
        m['reason'] = 'no exported previous image'
    else:
        p = previous.get('stamp_ns',previous.get('header_ns'))
        receipt = previous.get('receipt_ns',previous.get('recorder_ns'))
        assert p == row['previous_camera_stamp_ns'] and p < row['camera_stamp_ns']
        if 'camera' in info['source']:
            assert receipt < info['source']['camera']['receipt_ns']
        m.update(previous_ns=p,receipt_cutoff_ns=receipt,forecast_ns=p+HORIZON_NS,
                 evaluation_target_ns=row['camera_stamp_ns'])
        try:
            nav,proof = navigation(d/'navigation.npz',p,receipt)
            motion = PastMotion(nav,p)
            m.update(**proof,knot_ns=motion.knot)
            cloud = past_returns(row['session'],p,receipt)
            if cloud is None:
                m['reason'] = 'no eligible previous sweep'
            else:
                xyz,times,ref = cloud
                assert times.max() <= p and ref['stamp_ns']<=p and ref['receipt_ns']<=receipt
                keys,delta = project_correspondences(xyz,times,motion,p)
                assert np.isfinite(delta).all() and np.all(np.diff(keys)>0)
                m.update(points=len(keys),source_sweep=ref,last_return_ns=int(times.max()),
                         reason='ok' if len(keys) else 'no common visible return')
        except rec.PoseSupportError as error:
            m['reason'] = 'pose unavailable: '+str(error)
    temp = dest.with_suffix(f'.{os.getpid()}.tmp.npz')
    np.savez_compressed(temp,keys=keys,delta=delta,metadata=json.dumps(m,ensure_ascii=False))
    temp.replace(dest)
    return m


def main():
    CACHE.mkdir(exist_ok=True)
    count = {}
    all_meta = []
    with (OUT/'.geometry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for role in ('train','validation','test'):
            rows = [json.loads(s) for s in (ROOT/(role+'.jsonl')).read_text().splitlines()]
            reasons = collections.Counter()
            total = 0
            with concurrent.futures.ProcessPoolExecutor(max_workers=3) as pool:
                for i,m in enumerate(pool.map(prepare,rows,chunksize=5),1):
                    reasons[m['reason']] += 1
                    total += m['points']
                    all_meta.append(dict(role=role,**m))
                    if i%25==0 or i==len(rows):
                        count[role]=dict(processed=i,expected=len(rows),eligible=reasons['ok'],
                                         projected_pixels=total,reasons=dict(reasons))
                        atomic_json(OUT/'geometry_progress.json',count)
                        if i%150==0 or i==len(rows):
                            print(role,i,'/',len(rows),'eligible',reasons['ok'],flush=True)
            if not reasons['ok']:
                raise RuntimeError(role+' has no usable history')
        temp = OUT/'geometry_audit.part'
        temp.write_text(''.join(json.dumps(m,ensure_ascii=False)+'\n' for m in all_meta))
        temp.replace(OUT/'geometry_audit.jsonl')
        audit_hash = hashlib.sha256((OUT/'geometry_audit.jsonl').read_bytes()).hexdigest()
        atomic_json(OUT/'geometry_complete.json',dict(version=VERSION,split_counts=count,audit_sha256=audit_hash))


if __name__=='__main__':
    main()
