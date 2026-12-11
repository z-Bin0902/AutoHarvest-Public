"""Prepare deterministic 416 by 320 RGB, sparse-return and two-frame inputs for Paper 1."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import cv2
import numpy as np
from geo_inventory import OUT, RELEASE, source_rows

WIDTH, HEIGHT, STRIDE = 416, 320, 16
GRID_W, GRID_H = WIDTH//STRIDE, HEIGHT//STRIDE
CACHE = OUT/'cache_416x320'
cv2.setNumThreads(1)

def resize_frame(image, width, height, top, method, background=0):
    shape = (HEIGHT, WIDTH) + image.shape[2:]
    canvas = np.full(shape, background, image.dtype)
    canvas[top:top+height, :width] = cv2.resize(image, (width,height), interpolation=method)
    return canvas

def nearest_graph(uv, source_ids):
    low = np.floor((uv+.5)/STRIDE-.5).astype(np.int32)
    nbr = np.full((len(uv),4),-1,np.int32)
    for k,(dx,dy) in enumerate(((0,0),(1,0),(0,1),(1,1))):
        xx=np.clip(low[:,0]+dx,0,GRID_W-1)
        yy=np.clip(low[:,1]+dy,0,GRID_H-1)
        flat=yy*GRID_W+xx
        fresh=~np.any(nbr[:,:k]==flat[:,None],axis=1)
        nbr[fresh,k]=flat[fresh]
    row,col=np.nonzero(nbr>=0)
    keys=nbr[row,col]
    centers=STRIDE*np.column_stack((keys%GRID_W,keys//GRID_W))+(STRIDE-1)/2
    dist=np.sum((uv[row]-centers)**2,axis=1)
    order=np.lexsort((source_ids[row],dist,keys))
    keys,row=keys[order],row[order]
    _,start,n=np.unique(keys,return_index=True,return_counts=True)
    rank=np.arange(len(keys))-np.repeat(start,n)
    keep=rank<16
    slots=np.full((GRID_W*GRID_H,16),-1,dtype=np.int32)
    selected=np.unique(row[keep])
    slots[keys[keep],rank[keep]]=np.searchsorted(selected,row[keep])
    assert len(selected)>0 and len(selected)<=len(slots)*16
    return selected,nbr[selected].astype(np.int16),slots.astype(np.int16)

def warp_evidence(d, u, prev, valid, sx, sy, top):
    count=GRID_W*GRID_H
    shift=np.zeros((count,2),np.float32)
    conf=np.zeros(count,np.float32)
    if not (d/'tracks.npz').is_file():
        return shift,conf
    with np.load(d/'tracks.npz') as z:
        good=z['track_valid']
        ix=z['row'][good]
        resid=z['pose_residual_px'][good]
        fb=z['forward_backward_px'][good]
        phot=z['patch_photo_error'][good]
    assert np.all(valid[ix])
    if not len(ix):return shift,conf
    grid=np.clip(np.floor((u[ix]+.5)/16).astype(int),[0,0],[GRID_W-1,GRID_H-1])
    group=grid[:,1]*GRID_W+grid[:,0]
    target=(prev[ix]+.5)*[sx,sy]-.5+[0,top]
    delta=(target-u[ix])/STRIDE
    weights=np.exp(-.5*(resid/4.)**2-.5*(fb/.8)**2-.5*(phot/16.)**2)
    weights=np.maximum(weights,0.)
    total=np.bincount(group,weights=weights,minlength=count); nums=np.bincount(group,minlength=count)
    for j in range(2):
        shift[:,j]=np.bincount(group,weights=weights*delta[:,j],minlength=count)/np.maximum(total,1e-12)
    conf=np.divide(total,np.maximum(nums,1))*np.minimum(nums/2.,1.)
    return shift,np.asarray(conf,np.float32)

def convert(rec):
    sid=rec['sample_id'];d=RELEASE/rec['path'];out=CACHE/(sid+'.npz')
    if out.is_file():return sid
    im=cv2.cvtColor(cv2.imread(str(d/'image.png')),cv2.COLOR_BGR2RGB)
    h,w=im.shape[:2];new_h=round(WIDTH*h/w);top=(HEIGHT-new_h)//2
    assert (w,h)==(1624,1240) and 0<=top<HEIGHT
    sx,sy=WIDTH/w,new_h/h
    rgb=resize_frame(im,WIDTH,new_h,top,cv2.INTER_AREA)
    old=rgb if not rec['history'] else resize_frame(cv2.cvtColor(cv2.imread(str(d/'previous.png')),cv2.COLOR_BGR2RGB),WIDTH,new_h,top,cv2.INTER_AREA)
    sem=resize_frame(cv2.imread(str(d/'semantic.png'),0),WIDTH,new_h,top,cv2.INTER_NEAREST_EXACT,255)
    truth=cv2.imread(str(d/'boundary.png'),0)
    valid=resize_frame((truth!=255).astype(np.float32),WIDTH,new_h,top,cv2.INTER_AREA) >= .5
    edge=np.zeros((HEIGHT,WIDTH),np.uint8)
    yy,xx=np.nonzero((truth!=0)&(truth!=255))
    gx=np.floor((xx+.5)*sx).astype(int);gy=top+np.floor((yy+.5)*sy).astype(int)
    np.bitwise_or.at(edge,(gy,gx),truth[yy,xx]); edge[(~valid)&(edge==0)]=255
    with np.load(d/'fusion.npz') as f:
        uv=(f['uv']+.5)*[sx,sy]-.5+[0,top]
        selected,p2q,q2p=nearest_graph(uv,f['source_index'])
        rgb_pt=f['rgb'][selected].astype(np.float32)/127.5-1.
        xyz=np.clip(f['xyz'][selected]/25.,-2.,2.)
        rng=f['range_m'][selected,None]/50.
        intensity=np.log1p(np.maximum(0.,f['intensity'][selected,None]))/np.log(257.)
        delta=f['scan_delta'][selected]/np.array([3.,1.,64.],np.float32)
        attributes=np.column_stack((rgb_pt,xyz,rng,intensity,np.clip(delta,-3.,3.).reshape(len(selected),6),
                                    f['scan_valid'][selected].astype(np.float32),np.full(len(selected),float(f['gravity_valid'])))).astype(np.float16)
        weak=f['weak_label'][selected]
        if rec['history']:
            motion,conf=warp_evidence(d,uv,f['prev_uv'],f['prev_projectable'],sx,sy,top)
        else:
            motion=np.zeros((GRID_W*GRID_H,2),np.float32);conf=np.zeros(GRID_W*GRID_H,np.float32)
    assert attributes.shape==(len(selected),17) and np.isfinite(attributes).all()
    assert np.isfinite(motion).all() and np.all((conf>=0)&(conf<=1))
    tmp=out.with_suffix('.stage.npz')
    np.savez(tmp,rgb=rgb,prev=old,sem=sem,edge=edge,point=attributes,point_to_patch=p2q,patch_to_point=q2p,
             weak=weak,motion=motion,confidence=conf)
    tmp.replace(out)
    return sid

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=5);args=parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    rows=source_rows()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,_ in enumerate(pool.map(convert,rows,chunksize=3),1):
            if i%200==0:print(i,'/',len(rows),flush=True)
    print('Prepared',len(rows),flush=True)
