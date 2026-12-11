"""Local vertical moments on measured returns in a shared, gravity-aligned metric grid."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parent
WORLD=OUT.parent
DS=WORLD.parent
sys.path.insert(0,str(DS/"vehicle_surface_probe"))
from terrain import (STEP,FIT_RADIUS,anchor_plane,fetch_sum,neighborhoods,moments,
                     plane_from_moments,save_npz)
from diagnose_inputs import digest,read,save
PLAN=read(OUT/"protocol.json")
POSES=read(WORLD/"poses.json")
INDEX=[json.loads(s) for s in (WORLD/"cloud_index.jsonl").read_text().splitlines()]
assert read(WORLD/"conversion.json")["index_sha256"]==digest(WORLD/"cloud_index.jsonl")
assert STEP==PLAN["grid_m"]==.5

def frame_heights(enu,contact):
    # World-fixed XY lattice. For fitting use small coordinates relative to the contact point.
    xy=np.floor(enu[:,:2]/STEP).astype(np.int32)
    bins,ix=np.unique(xy,axis=0,return_inverse=True)
    ix=ix.reshape(-1)
    xyz=enu-contact
    x,y,z=xyz.T
    centre=(bins+.5)*STEP-contact[:2]
    cx,cy=centre.T
    support=np.bincount(ix,minlength=len(bins))
    order=np.lexsort((z,ix))
    low=order[np.cumsum(support)-support+np.floor((support-1)*.1).astype(int)]
    anchor=anchor_plane(x[low],y[low],z[low],support)
    near,_=neighborhoods(bins,FIT_RADIUS)
    candidate=np.zeros(len(bins),bool)
    if anchor is not None:
        residual=np.abs(z[low]-(anchor[0]*x[low]+anchor[1]*y[low]))
        candidate=(support>=3)&(residual<=np.minimum(.65,.38+.008*np.hypot(cx,cy)))
    observed=[fetch_sum(v*candidate,near) for v in moments(x[low],y[low],z[low])]
    ax,ay,b,rmse,known,mx,my=plane_from_moments(observed,5)
    known&=(rmse<=.18)&(np.hypot(ax,ay)<=.5)&(np.hypot(cx-mx,cy-my)<=1.)
    h=z-(ax[ix]*x+ay[ix]*y+b[ix])
    avg=np.bincount(ix,weights=h,minlength=len(bins))/support
    variance=np.bincount(ix,weights=(h-avg[ix])**2,minlength=len(bins))/support
    usable=known & (support>=PLAN["minimum_cell_returns"])
    assert np.all(variance>=0)
    return dict(bin_en=bins,group=ix.astype("i4"),n=support.astype("i4"),h_m=np.where(known[ix],h,np.nan).astype("f4"),
                mean_m=np.where(usable,avg,np.nan).astype("f4"),variance_m2=np.where(usable,variance,np.nan).astype("f4"),
                ground_valid=known,moments_valid=usable)

def prepare(rec):
    role,sid=rec["role"],rec["sample_id"]
    with np.load(WORLD/rec["path"],allow_pickle=False) as cloud:
        n=int(cloud["n_per_source"][0])
        cell=cloud["cell"][:n].copy()
        assert n==rec["counts"][0] and np.all(np.diff(cell)>0)
        if rec["world"]:
            enu=cloud["enu_xyz"][:n].astype(float)
            contact=cloud["T_enu_vehicle"][:3,3]
            feat=frame_heights(enu,contact)
        else:
            feat=dict(bin_en=np.empty((0,2),"i4"),group=np.full(n,-1,"i4"),n=np.empty(0,"i4"),
                      h_m=np.full(n,np.nan,"f4"),mean_m=np.empty(0,"f4"),variance_m2=np.empty(0,"f4"),
                      ground_valid=np.empty(0,bool),moments_valid=np.empty(0,bool))
        feat.update(cell=cell,world_valid=np.uint8(rec["world"]))
    out=OUT/"features"/role/(sid+".npz")
    save_npz(out,feat)
    if rec["world"]:
        good=feat["moments_valid"][feat["group"]]
        assert int(feat["n"].sum())==n and np.all(np.isfinite(feat["h_m"][good]))
    else:
        good=np.zeros(n,bool)
    return role,sid,dict(points=n,valid_pixels=int(good.sum()),valid_cells=int(feat["moments_valid"].sum()),sha256=digest(out))

def main():
    for role in ("train","validation","test"):
        (OUT/"features"/role).mkdir(parents=True,exist_ok=True)
    manifest={}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for k,(role,sid,meta) in enumerate(pool.map(prepare,INDEX,chunksize=2),1):
            manifest[sid]=dict(role=role,**meta)
            if k%300==0: print("prepared",k,flush=True)
    assert len(manifest)==1863
    save(OUT/"feature_index.json",dict(protocol_sha256=digest(OUT/"protocol.json"),script_sha256=digest(Path(__file__)),frames=manifest))
    print("done",len(manifest),flush=True)

if __name__=="__main__":
    main()

