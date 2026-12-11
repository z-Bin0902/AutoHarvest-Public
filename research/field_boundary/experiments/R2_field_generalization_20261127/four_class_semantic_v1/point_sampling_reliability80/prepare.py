"""Cache physical point graphs. This program never opens targets or weak point labels."""
import fcntl
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from paths import CACHE, DATASET, OUT, PROJECT, cache_path, contract, digest, manifest, prep_signature, save_json, utc
sys.path.insert(0, str(PROJECT/'code'))
from geo_inventory import RELEASE
from prepare_cache import GRID_H, GRID_W, STRIDE, nearest_graph

PATCHES=GRID_H*GRID_W
CAP=16
SCALE=np.array([416/1624,318/1240])
CODE_HASH=hashlib.sha256(json.dumps(prep_signature(),sort_keys=True).encode()).hexdigest()

def group_ranks(sorted_ids):
    _, start, count=np.unique(sorted_ids,return_index=True,return_counts=True)
    return np.arange(len(sorted_ids))-np.repeat(start,count)

def candidate_edges(uv):
    low=np.floor((uv+.5)/STRIDE-.5).astype(np.int32)
    neighbors=np.full((len(uv),4),-1,np.int16)
    for k,(dx,dy) in enumerate(((0,0),(1,0),(0,1),(1,1))):
        ix=np.clip(low[:,0]+dx,0,GRID_W-1)
        iy=np.clip(low[:,1]+dy,0,GRID_H-1)
        cell=iy*GRID_W+ix
        fresh=~(neighbors[:,:k]==cell[:,None]).any(axis=1)
        neighbors[fresh,k]=cell[fresh]
    rows,col=np.nonzero(neighbors>=0)
    return neighbors,rows,neighbors[rows,col].astype(np.int32)

def subcells(positions, patch):
    centers=STRIDE*np.stack((patch%GRID_W,patch//GRID_W),axis=-1)+(STRIDE-1)/2
    offset=positions-centers
    xy=np.clip(np.floor((offset+STRIDE)/8).astype(np.int32),0,3)
    distance=((offset-(xy*8+4-STRIDE))**2).sum(axis=-1)
    return xy[...,1]*4+xy[...,0], distance

def spread_graph(uv, source, jump, old, oldslots, scan_stamp):
    neighbors,rows,patch=candidate_edges(uv)
    bins,local_distance=subcells(uv[rows],patch)
    order=np.lexsort((source[rows],local_distance,-jump[rows],bins,patch))
    starts=np.r_[0,np.bincount(patch,minlength=PATCHES).cumsum()]
    # Leave all original shared returns attached. Every remaining slot owns one
    # distinct physical return; another cell may use it only after release.
    graph=np.where(oldslots>=0,old[oldslots.clip(min=0)],-1)
    rr,cc=np.nonzero(oldslots>=0)
    use=np.bincount(graph[rr,cc],minlength=len(uv))
    owner=np.full(len(uv),-1,np.int32)
    owner[graph[rr,cc]]=rr
    owner[use>1]=-2
    sequence=np.random.Generator(np.random.PCG64(scan_stamp)).permutation(PATCHES)
    for cell in sequence:
        if starts[cell+1]-starts[cell]<=CAP:
            continue
        current=graph[cell]
        shared=current[owner[current]==-2]
        quota=CAP-len(shared)
        if not quota:
            continue
        owner[current[owner[current]==cell]]=-1
        candidates=order[starts[cell]:starts[cell+1]]
        free=candidates[owner[rows[candidates]]==-1]
        assert len(free)>=quota
        rank=group_ranks(bins[free])
        if len(shared):
            fixed_bins,_=subcells(uv[shared],cell)
            rank+=np.bincount(fixed_bins,minlength=16)[bins[free]]
        priority=np.lexsort((source[rows[free]],local_distance[free],-jump[rows[free]],rank))
        picked=rows[free[priority[:quota]]]
        owner[picked]=cell
        chosen=np.r_[shared,picked]
        center=STRIDE*np.array([cell%GRID_W,cell//GRID_W])+(STRIDE-1)/2
        dist=((uv[chosen]-center)**2).sum(1)
        graph[cell]=chosen[np.lexsort((source[chosen],dist))]
    valid=graph>=0
    selected,new_use=np.unique(graph[valid],return_counts=True)
    assert len(old)==len(selected) and np.array_equal(np.sort(use[use>0]),np.sort(new_use))
    slots=np.full_like(oldslots,-1)
    slots[valid]=np.searchsorted(selected,graph[valid])
    return selected,neighbors[selected],slots

def point_features(f):
    rgb=f['rgb'].astype(np.float32)/127.5-1
    xyz=np.clip(f['xyz']/25.,-2.,2.)
    radius=f['range_m'][:,None]/50.
    intensity=np.log1p(np.maximum(0.,f['intensity'][:,None]))/np.log(257.)
    diff=np.clip(f['scan_delta']/np.array([3.,1.,64.],np.float32),-3.,3.)
    valid=f['scan_valid'].astype(bool)
    gravity=bool(f['gravity_valid'])
    attributes=np.column_stack((rgb,xyz,radius,intensity,diff.reshape(len(rgb),6),
                                valid.astype(np.float32),np.full(len(rgb),float(gravity)))).astype(np.float16)
    strength=np.abs(diff[:,:,0])
    if gravity:
        strength=np.maximum(strength,np.abs(diff[:,:,1]))
    jump=np.where(valid,strength,0.).max(1)
    assert np.isfinite(attributes).all() and np.isfinite(jump).all()
    return attributes,jump,valid.any(1)

def reliability(uv, lines, valid_delta, selection, slots):
    valid=slots>=0
    row=selection[slots.clip(min=0)]
    patch=np.arange(PATCHES,dtype=np.int32)[:,None]
    bins,_=subcells(uv[row],patch)
    count=valid.sum(1)
    denom=np.maximum(count,1)
    occupied=np.zeros((PATCHES,16),bool)
    rr,cc=np.nonzero(valid)
    occupied[rr,bins[rr,cc]]=True
    scan=lines[row]
    same=(scan[:,:,None]==scan[:,None,:])&valid[:,:,None]&valid[:,None,:]
    most=same.sum(-1).max(1)
    signals=np.column_stack((count/CAP,occupied.sum(1)/16,(count-most)/denom,
                             (valid_delta[row]&valid).sum(1)/denom)).astype(np.float16)
    assert np.all((signals>=0)&(signals<=1)) and not signals[count==0].any()
    return signals

def prepare_one(row):
    out=cache_path(row)
    if out.is_file():
        with np.load(out,allow_pickle=False) as pack:
            if str(pack['version'])==CODE_HASH:
                counts=pack['counts'].tolist()
                return row['sample_id'],counts,digest(out)
    folder=RELEASE/row['frame_dir']
    with np.load(folder/'fusion.npz',allow_pickle=False) as f:
        uv=(f['uv']+.5)*SCALE-.5+[0,1]
        source=f['source_index']
        attributes,jump,valid=point_features(f)
    with np.load(folder/'raw_points.npz',allow_pickle=False) as f:
        lines=f['points']['scan_id'][source]
    old,oldlinks,oldslots=nearest_graph(uv,source)
    fresh,links,slots=spread_graph(uv,source,jump,old,oldslots,int(row['lidar_stamp_ns']))
    with np.load(PROJECT/'cache_416x320'/row['cache_file'],allow_pickle=False) as original:
        assert np.array_equal(original['point'],attributes[old])
        assert np.array_equal(original['point_to_patch'],oldlinks)
        assert np.array_equal(original['patch_to_point'],oldslots)
    a=(oldslots>=0).sum(axis=1)
    b=(slots>=0).sum(axis=1)
    assert np.array_equal(a,b) and np.all(b<=CAP)
    oldrows=np.where(oldslots>=0,old[oldslots.clip(min=0)],-1)
    newrows=np.where(slots>=0,fresh[slots.clip(min=0)],-1)
    assert np.array_equal(oldrows[a<CAP],newrows[b<CAP])
    for j in range(CAP):
        cur=newrows[:,j:j+1];assert not ((cur>=0)&(cur==newrows[:,:j])).any()
    xy=np.floor(uv+.5).astype(np.int32)
    inside=(xy[:,0]>=0)&(xy[:,0]<416)&(xy[:,1]>=1)&(xy[:,1]<319)
    pix=np.where(inside,xy[:,1]*416+xy[:,0],-1).astype(np.int32)
    quality0=reliability(uv,lines,valid,old,oldslots)
    quality1=reliability(uv,lines,valid,fresh,slots)
    assert np.all(quality1[:,1]>=quality0[:,1])
    counts=np.array([len(uv),len(old),len(fresh),a.sum(),b.sum(),(oldrows!=newrows).any(1).sum(),
                     np.rint(quality0[:,1].sum(dtype=np.float64)*16),np.rint(quality1[:,1].sum(dtype=np.float64)*16)],np.int64)
    tmp=out.with_name(out.stem+'.'+str(os.getpid())+'.tmp.npz')
    np.savez(tmp,version=CODE_HASH,counts=counts,point=attributes[fresh],point_to_patch=links,patch_to_point=slots,
             quality_center=quality0,center_pixel=pix[old],spread_pixel=pix[fresh])
    os.replace(tmp,out)
    return row['sample_id'],counts.tolist(),digest(out)

def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    with (OUT/'.prepare.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        p,lock=contract()
        summary={};records=[]
        with ProcessPoolExecutor(max_workers=5) as pool:
            for split in ('train','validation','test'):
                rows=manifest(split,p,lock)
                stats=np.zeros(8,np.int64)
                for i,(sid,counts,h) in enumerate(pool.map(prepare_one,rows,chunksize=3),1):
                    assert sid==rows[i-1]['sample_id']
                    records.append((split,sid,h));stats+=counts
                    if i==1 or i%40==0 or i==len(rows):
                        save_json(OUT/'cache_progress.json',dict(split=split,done=i,total=len(rows),utc=utc()))
                summary[split]=dict(frames=len(rows),**dict(zip(('visible','center_unique','spread_unique','center_slots',
                    'spread_slots','changed_patches','center_occupied_subcells','spread_occupied_subcells'),map(int,stats))))
        payload=''.join(f'{s} {sid} {h}\n' for s,sid,h in records)
        listing=OUT/'cache_hashes.txt'
        stage=listing.with_suffix('.tmp');stage.write_text(payload);stage.replace(listing)
        save_json(OUT/'cache_complete.json',dict(signature=prep_signature(),aggregate_sha256=digest(listing),splits=summary,utc=utc()))
        print(json.dumps(summary),flush=True)

if __name__=='__main__':
    main()
