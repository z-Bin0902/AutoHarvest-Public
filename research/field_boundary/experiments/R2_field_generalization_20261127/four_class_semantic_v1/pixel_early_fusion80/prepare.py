"""Prepare and fingerprint the single auxiliary depth channel, shared by both arms."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from pixel_spec import (CACHE, OUT, SPEC, contract, digest, estimate_path, manifest,
                        prep_signature, raster_path, read, save_json, utc)
from depth_layers import check_raster, local_depth

def array_hash(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast('B')).hexdigest()

def prepare():
    state = OUT/'cache_complete.json'
    fingerprint = prep_signature()
    if state.is_file():
        stamp = read(state)
        assert stamp['source'] == fingerprint and digest(OUT/'cache_index.json') == stamp['aggregate_sha256']
        return
    cv2.setNumThreads(1)
    protocol, lock = contract()
    settings = read(SPEC)
    CACHE.mkdir(exist_ok=True)
    jobs = [(role,row) for role in ('train','validation','test') for row in manifest(role,protocol,lock)]
    assert len({row['sample_id'] for _,row in jobs}) == len(jobs) == 1863
    def compute(job):
        role,row = job
        measured = np.load(raster_path(row),allow_pickle=False)
        valid = check_raster(measured)
        estimate = local_depth(measured,settings)
        assert np.isfinite(estimate).all() and not estimate[valid].any() and not estimate[[0,-1]].any()
        path = estimate_path(row)
        tmp = path.with_suffix('.part.npy')
        np.save(tmp, estimate, allow_pickle=False)
        os.replace(tmp,path)
        return row['sample_id'], dict(role=role, measured=int(valid.sum()), estimated=int(np.count_nonzero(estimate)),
                                      raster_sha256=array_hash(measured), estimate_sha256=array_hash(estimate))
    index = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for sid, entry in pool.map(compute,jobs):
            index[sid] = entry
            if len(index)%75 == 0 or len(index)==len(jobs):
                save_json(OUT/'cache_progress.json', dict(done=len(index),total=len(jobs),utc=utc()))
    save_json(OUT/'cache_index.json',index)
    by_role = {}
    for role in ('train','validation','test'):
        group = [v for v in index.values() if v['role']==role]
        by_role[role] = {'frames':len(group),'measured_pixel_fraction_median':float(np.median([v['measured'] for v in group])/(318*416)),
                         'additional_pixel_fraction_median':float(np.median([v['estimated'] for v in group])/(318*416))}
    save_json(state, dict(utc=utc(),source=fingerprint,by_role=by_role,aggregate_sha256=digest(OUT/'cache_index.json')))
    print('Verified sensor-only cache',by_role,flush=True)

if __name__=='__main__':
    prepare()
