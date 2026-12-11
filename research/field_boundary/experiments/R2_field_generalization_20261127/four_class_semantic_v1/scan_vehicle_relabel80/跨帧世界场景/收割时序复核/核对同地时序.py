"""从冻结训练集和南区验证集的当前实测点核查同一田面格的时间变化。"""
from collections import defaultdict,Counter
from itertools import groupby
from pathlib import Path
import hashlib
import json
import sys

import cv2
import numpy as np

ROOT=Path.cwd()
BASE=ROOT/"scan_vehicle_relabel80"
STUDY=ROOT/"vehicle_neighborhood_middle80"
GRID=.5
MAX_ANCHOR_SHIFT=.25
MIN_HEIGHT_DELTA=.30
ROLES=("train","validation")


def read(p):return json.loads(p.read_bytes())


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):h.update(chunk)
    return h.hexdigest()


def quantile(v):
    if len(v)==0:return None
    return dict(zip(("min","p05","median","p95","max"),np.percentile(v,[0,5,50,95,100]).tolist()))


def observations(cloud, mask):
    """一个世界半米格产生一条记录。所有被纳入的近距点都须落入同一类别内部。"""
    n=int(cloud["n_per_source"][0])
    assert np.all(cloud["source"][:n]==0)
    veh=cloud["vehicle_xyz"][:n]
    near=(veh[:,0]>=3)&(np.hypot(veh[:,0],veh[:,1])<=20)
    if not near.any():return []
    enu=cloud["enu_xyz"][:n][near]
    px=cloud["cell"][:n][near]+mask.shape[1]
    lut=np.full(mask.shape,255,np.uint8)
    kernel=np.ones((5,5),np.uint8)
    for label in (0,2):
        inner=cv2.erode((mask==label).astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
        lut[inner>0]=label
    c=lut.ravel()[px]
    address=np.floor(enu[:,:2]/GRID).astype("i4")
    cells,inv,npoint=np.unique(address,axis=0,return_inverse=True,return_counts=True)
    inv=inv.ravel()
    order=np.argsort(inv,kind="stable")
    start=np.r_[0,np.cumsum(npoint)[:-1]]
    low=np.minimum.reduceat(c[order],start);high=np.maximum.reduceat(c[order],start)
    keep=(low==high)&(high!=255)&(npoint>=5)
    if not keep.any():return []
    a=(start+(npoint-1)//2)[keep];b=(start+npoint//2)[keep]
    med=[]
    for col in enu.T:
        rank=np.lexsort((col,inv))
        med.append((col[rank[a]].astype(float)+col[rank[b]])*.5)
    return zip(cells[keep].tolist(),low[keep].tolist(),*med,npoint[keep].tolist())


def paired(cells):
    candidates=[];revisits=Counter()
    for key,values in cells.items():
        if len(values)<2:continue
        # tuple = epoch_ns, frame_index, class, E,N,U, n.
        values.sort(key=lambda v:v[0])
        if values[-1][0]-values[0][0] < 10**9:continue
        revisits["revisited"]+=1
        groups=[(k,list(v)) for k,v in groupby(values,key=lambda item:item[2])]
        if len(groups)>1:revisits["different_labels"]+=1
        for (from_c,before),(to_c,after) in zip(groups,groups[1:]):
            last=before[-1];first=after[0]
            old=next((v for v in reversed(before) if last[0]-v[0]>=10**9),None)
            new=next((v for v in after if v[0]-first[0]>=10**9),None)
            if old is None or new is None:continue
            assert from_c!=to_c and from_c in (0,2) and to_c in (0,2)
            anchors=[old,last,first,new]
            xy=np.array([v[3:5] for v in anchors])
            drift=np.max(np.linalg.norm(xy[:,None,:]-xy[None,:,:],axis=-1))
            if drift>MAX_ANCHOR_SHIFT:continue
            tall=[v[5] for v in anchors if v[2]==0]
            short=[v[5] for v in anchors if v[2]==2]
            gap=min(tall)-max(short)
            if gap<MIN_HEIGHT_DELTA:continue
            candidates.append(dict(site=key[0],cell=key[1:],from_class=from_c,to_class=to_c,
                   before=last[1],after=first[1],before_support=old[1],after_support=new[1],
                   elapsed_s=(first[0]-last[0])*1e-9,gap=float(gap),anchor_diameter_m=float(drift),
                   median_before=float(last[5]),median_after=float(first[5])))
    return candidates,revisits


def connected(keys):
    left=set(keys)
    while left:
        seed=left.pop();stack=[seed];area=[seed]
        while stack:
            x,y=stack.pop()
            for near in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if near in left:
                    left.remove(near);stack.append(near);area.append(near)
        yield sorted(area)


def describe(items,frames):
    keys={(a["site"],*a["cell"]) for a in items}
    pair_cells=defaultdict(dict)
    for x in items:pair_cells[(x["before"],x["after"])][tuple(x["cell"])]=x
    patches=[]
    for (before,after),cells in pair_cells.items():
        for component in connected(cells.keys()):
            patches.append(dict(before=before,after=after,
                cells=component,n=len(component),elapsed_s=cells[component[0]]["elapsed_s"],
                drop_or_rise_m=quantile([cells[k]["gap"] for k in component])))
    patches.sort(key=lambda p:(-p["n"],p["before"],p["after"],p["cells"][0]))
    record=dict(events=len(items),unique_cells=len(keys),ordered_frame_pairs=len(pair_cells),
          within_same_recording=sum(frames[a["before"]]["session"]==frames[a["after"]]["session"] for a in items),
          time_to_next_observation_s=quantile([a["elapsed_s"] for a in items]),
          min_canopy_minus_max_stubble_m=quantile([a["gap"] for a in items]),
          patches_at_least_four_cells=sum(p["n"]>=4 for p in patches),largest=patches[:1])
    return record,patches


def main(out):
    cv2.setNumThreads(1)
    frame_file=BASE/"跨帧世界场景/逐帧索引.json"
    assert sha(frame_file)==read(BASE/"跨帧世界场景/跨帧场景核验.json")["frame_index_sha256"]
    all_frames=read(frame_file)["frames"]
    output=dict(rule="训练和南区分别按采集地的固定 ENU 对齐，0.5米格。仅取当前扫描实测点，车前至少3米、水平距车至多20米。每帧每格至少5点，同格近距点均在同一人工类别内部（5×5像素均为该类，排除标注边缘与未标）。按时间排序，变化两侧各需至少2次同类观测且各相隔至少1秒，四次点的水平中位位置最大偏差不超过0.25米，四次中最低的未收割表面也须比较高的已收表面高至少0.30米。同一格可能有多个事件；相同两帧上相邻的四个格作为一组连续证据。观察间隔并非真实切割耗时。",roles={})
    best=None
    for role in ROLES:
        records=[r for r in all_frames if r["role"]==role]
        order=read(STUDY/(role+"_inputs.json"))["ordered_ids"]
        assert order==[r["sample_id"] for r in records]
        target=BASE/"targets.npy" if role=="train" else ROOT/"camera_history_current_lidar80/targets/validation.npy"
        sig=read(BASE/"返标核验.json")["targets_sha256"] if role=="train" else read(target.with_suffix(".json"))["sha256"]
        assert sha(target)==sig
        y=np.load(target,mmap_mode="r")
        groups=defaultdict(list);ages=[];counts=np.zeros(3,np.int64)
        for i,(r,mask) in enumerate(zip(records,y)):
            counts+=r["counts"]
            sid=r["sample_id"]
            if r["counts"][2]:
                with np.load(BASE/"几何缓存"/(sid+".npz")) as cache:
                    hist=cache["history_features"]
                    assert len(hist)==r["counts"][2] and np.all(hist[:,1]==1)
                    millis=hist[:,3].astype(float)*500
                    assert np.all((millis>0)&(millis<=500))
                    ages.extend(millis.tolist())
            if not r["world"]:continue
            with np.load(BASE/"三维点云"/role/(sid+".npz")) as cloud:
                assert int(cloud["camera_stamp_ns"])==int(r["stamp_ns"]) and str(cloud["site"])==r["site"]
                for xy,cls,e,n,u,support in observations(cloud,mask):
                    groups[(r["site"],xy[0],xy[1])].append((int(r["stamp_ns"]),r["frame_id"],cls,e,n,u,support))
        items,seen=paired(groups)
        part=dict(frames=len(records),geolocated=sum(r["world"] for r in records),eligible_cells=len(groups),
                  seen=seen,per_frame_input_sources=counts.tolist(),history_age_encoded_ms=quantile(ages),
                  history_share_percent=100*counts[2]/counts.sum())
        for cls,name in ((0,"standing_to_harvested"),(2,"harvested_to_standing")):
            description,patches=describe([a for a in items if a["from_class"]==cls],all_frames)
            part[name]=description
            if cls==0 and patches and (best is None or patches[0]["n"]>best["n"]):
                best=dict(role=role,**patches[0])
        output["roles"][role]=part
        print(role,dict(seen),[(name,part[name]["unique_cells"],part[name]["patches_at_least_four_cells"]) for name in ("standing_to_harvested","harvested_to_standing")],flush=True)
    if best is not None:
        for side in ("before","after"):best[side+"_frame"]=all_frames[best[side]]
        output["example"]=best
    (out/"同一田面收割状态复核.json").write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    if best:print("最大同帧对连通格示例",best["role"],best["n"],best["elapsed_s"],flush=True)


if __name__=="__main__":main(Path(sys.argv[1]))

