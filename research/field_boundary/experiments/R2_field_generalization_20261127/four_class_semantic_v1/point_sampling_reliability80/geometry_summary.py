"""Count explicitly abutting crop/stubble target cells only after the sensor graphs are frozen."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from paths import OUT, PROJECT, cache_path, contract, manifest, save_json

def adjacent(x,y):
    return ((x==0)&(y==2))|((x==2)&(y==0))

def one(row):
    with np.load(PROJECT/'cache_416x320'/row['cache_file'],allow_pickle=False) as old:
        sem=old['sem']; center_slots=old['patch_to_point']
    cell=sem.reshape(20,16,26,16).transpose(0,2,1,3)
    cross=(adjacent(cell[:,:,:,1:],cell[:,:,:,:-1]).any((2,3))|adjacent(cell[:,:,1:],cell[:,:,:-1]).any((2,3))).ravel()
    out=Counter(frames=1,total=int(cross.sum()),crossing_frames=int(cross.any()))
    if not cross.any():
        return out
    with np.load(cache_path(row),allow_pickle=False) as f:
        rows=((f['center_pixel'],center_slots),(f['spread_pixel'],f['patch_to_point']))
    both=[]
    for name,(pix,slots) in zip(('baseline','spread'),rows):
        keys=pix[slots.clip(min=0)]
        valid=(slots>=0)&(keys>=0)
        y=sem.ravel()[keys.clip(min=0)]
        a=((y==0)&valid).any(1);b=((y==2)&valid).any(1)
        mask=a&b&cross
        both.append(mask)
        out[name+'_both']=int(mask.sum())
        out[name+'_one']=int(((a^b)&cross).sum())
        out[name+'_neither']=int((~(a|b)&cross).sum())
    out['gained_both']=int((both[1]&~both[0]).sum())
    out['lost_both']=int((both[0]&~both[1]).sum())
    return out

def compute(role):
    if role=='test' and not (OUT/'weights_locked.json').is_file():
        raise RuntimeError('Lock all validation-selected checkpoints before northern diagnostics')
    p,lock=contract()
    total=Counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c in pool.map(one,manifest(role,p,lock)):
            total.update(c)
    assert total['gained_both']-total['lost_both']==total['spread_both']-total['baseline_both']
    total=dict(total)
    save_json(OUT/('south_geometry.json' if role=='validation' else 'north_geometry.json'),total)
    return total

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('role',choices=('validation','test'))
    print(compute(parser.parse_args().role))
