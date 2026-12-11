"""Find supported temporal disagreements only inside training, and publish versioned targets."""
import hashlib
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
DS = HERE.parent
REVIEW = DS / "训练标注人工复核" / "复核包"
PILOT = DS / "vehicle_surface_probe" / "area_subtypes80"
def read(p):
    return json.loads(p.read_bytes())

def dump(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    tmp.replace(path)

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else file_hash(f)

def file_hash(f):
    h=hashlib.sha256()
    for chunk in iter(lambda:f.read(1024*1024),b""):
        h.update(chunk)
    return h.hexdigest()

def pixel_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def manifest(path, rows):
    tmp=path.with_suffix(".part")
    tmp.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),encoding="utf-8")
    tmp.replace(path)

def stable(a):
    k=np.ones((5,5),np.uint8)
    return cv2.erode(a,k)==cv2.dilate(a,k)

def components(mask, code):
    out=np.zeros(mask.shape,bool)
    # Require a contiguous interior for the same ordered pair of labels.
    for value in np.unique(code[mask]):
        n,cc,stats,_=cv2.connectedComponentsWithStats((mask&(code==value)).astype(np.uint8),connectivity=8)
        if n>1:
            sizes=stats[:,cv2.CC_STAT_AREA].copy()
            sizes[0]=0
            out|=sizes[cc]>=48
    return out

def assess(a, b, ya, yb, flow, x, y):
    ga,gb=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in (a,b)]
    f=flow.calc(ga,gb,None); back=flow.calc(gb,ga,None)
    xx,yy=x+f[:,:,0],y+f[:,:,1]
    ok=(xx>=3)&(xx<ga.shape[1]-3)&(yy>=3)&(yy<ga.shape[0]-3)
    ix=np.clip(np.rint(xx).astype(np.int32),0,ga.shape[1]-1)
    iy=np.clip(np.rint(yy).astype(np.int32),0,ga.shape[0]-1)
    def warp(v):
        return cv2.remap(v,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    ok &= (np.square(f+warp(back)).sum(2)<=.6**2)
    # Reject untextured, repetitive 1-D edge matches and patches with changing appearance.
    ok &= cv2.cornerMinEigenVal(ga,5)>.00012
    ok &= warp(cv2.cornerMinEigenVal(gb,5))>.00012
    diff=(a.astype(np.float32)-warp(b).astype(np.float32))
    ok &= cv2.blur(np.abs(diff).mean(2),(5,5))<=7
    ok &= np.sqrt(np.square(f).sum(2))<=45
    ok[:3]=False;ok[-3:]=False;ok[:,:3]=False;ok[:,-3:]=False
    if ok.sum()<1200:
        ok[:]=False
    disp=np.sqrt(np.square(f).sum(2))
    useful=int(ok.sum())
    typical=float(np.median(disp[ok])) if useful else None
    ok &= stable(ya)&stable(yb)[iy,ix]
    aligned=yb[iy,ix]
    both=ok&(ya<4)&(aligned<4)
    one=ok&((ya<4)^(aligned<4))
    code=ya.astype(np.int16)*4+aligned
    raw=both&(ya!=aligned)
    big=components(raw,code)
    other=np.zeros(ya.shape,bool)
    other[iy[big],ix[big]]=True
    info=dict(tracked=useful,displacement_median=typical,comparable=int(both.sum()),
              only_one=int(one.sum()),earlier_labeled_only=int((one&(ya<4)).sum()),
              later_labeled_only=int((one&(aligned<4)).sum()),different=int(raw.sum()),
              candidate=int(big.sum()),class_pairs=np.bincount(code[big],minlength=16).reshape(4,4).tolist())
    return info,big,other

def main():
    cv2.setNumThreads(1)
    plan=read(DS/"training_protocol.json")["data"]
    cache=(DS/plan["working_cache_root"]).resolve()
    cat=read(REVIEW/"标注清单.json")
    all_rows=cat["frames"]
    allowed=all_rows[:1334]; bad=all_rows[1334:]
    assert [r["number"] for r in all_rows]==list(range(1,1362))
    assert allowed[-1]["id"]=="S21" and bad[0]["id"]=="S22" and bad[-1]["id"]=="T18"
    frozen=DS/"train.jsonl"; splits=read(DS/"split_lock.json")["manifest_sha256"]
    assert sha(frozen)==splits["train.jsonl"]
    old=[json.loads(l) for l in frozen.read_text().splitlines()]
    assert [r["sample_id"] for r in old]==[r["id"] for r in allowed[:-1]]
    held=set()
    for role in ("validation","test"):
        p=DS/(role+".jsonl");assert sha(p)==splits[p.name]
        held.update(json.loads(l)["session"] for l in p.read_text().splitlines())
    assert not held.intersection(r["session"] for r in allowed)
    target_path=DS/"camera_history_current_lidar80/targets/train.npy"
    assert sha(target_path)==read(target_path.with_suffix(".json"))["sha256"]
    base=np.load(target_path,mmap_mode="r")
    supplemental=PILOT/"labels/S21.npz"
    source=next(r for r in read(PILOT/"label_manifest.json")["assets"] if r["id"]=="S21")
    assert sha(supplemental)==source["mask_sha256"]
    with np.load(supplemental) as z:
        last=z["parent"].copy()
    labels=np.concatenate([base,last[None]],axis=0)
    flags=np.zeros(labels.shape,dtype=bool)
    ints=Counter()
    groups=defaultdict(list)
    for i,r in enumerate(allowed):
        assert pixel_hash(labels[i])==r["trainingIdSha"]
        assert np.all(labels[i,[0,-1]]==255)
        groups[r["session"]].append(i)
    @lru_cache(maxsize=6)
    def rgb(i):
        if i<len(old):
            with np.load(cache/old[i]["cache_file"]) as z:
                return z["rgb"][1:-1].copy()
        file=REVIEW/"原图"/allowed[i]["group"]/(allowed[i]["stem"]+".png")
        return cv2.cvtColor(cv2.resize(cv2.imread(str(file)),(416,318),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    out_gallery=HERE/"时序复核样例";out_gallery.mkdir(exist_ok=True)
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    y,x=np.mgrid[:318,:416].astype(np.float32)
    pairs=[]; clips={}; matrix=np.zeros((4,4),np.int64)
    for session, members in sorted(groups.items()):
        order=sorted(members,key=lambda i:int(allowed[i]["stamp"]))
        for ia,ib in zip(order,order[1:]):
            dt=(int(allowed[ib]["stamp"])-int(allowed[ia]["stamp"]))/1e9
            if dt>5 or dt<=0:
                continue
            a,b=rgb(ia),rgb(ib);ya,yb=labels[ia,1:-1],labels[ib,1:-1]
            row,left,right=assess(a,b,ya,yb,flow,x,y)
            row.update(a=ia+1,b=ib+1,session=session,seconds=dt)
            pairs.append(row)
            flags[ia,1:-1]|=left;flags[ib,1:-1]|=right
            matrix+=np.asarray(row["class_pairs"])
            for k in ("tracked","comparable","different","only_one","earlier_labeled_only","later_labeled_only","candidate"):
                ints[k]+=row[k]
            if row["candidate"]>0:
                key=(row["candidate"],ia,ib)
                if len(clips)<12 or key>min(clips):
                    clips[key]=(a,b,ya,yb,left,right)
                    if len(clips)>12: del clips[min(clips)]
        print("完成时序对齐",session,len(pairs),flush=True)
    palette=np.asarray(cat["colors"],np.uint8)
    for (_,ia,ib), parts in sorted(clips.items(),reverse=True):
        a,b,ya,yb,left,right=parts
        def paint(img,lab,flag):
            ov=img.copy();valid=lab<4
            ov[valid]=(.52*img[valid]+.48*palette[lab[valid]]).astype(np.uint8)
            edge=cv2.dilate(flag.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)&~flag
            ov[edge]=[255,20,91];return ov
        montage=np.vstack([np.hstack([a,b]),np.hstack([paint(a,ya,left),paint(b,yb,right)])])
        Image.fromarray(montage).save(out_gallery/(f"{ia+1:04d}_{ib+1:04d}.jpg"),quality=94)
    records=[];dropped=np.zeros(4,np.int64);support=np.zeros(4,np.int64);target=HERE/"训练监督";target.mkdir(exist_ok=True)
    for i,r in enumerate(allowed):
        mask=labels[i]; conflicted=flags[i]
        assert np.all(mask[conflicted]<4)
        loss=np.bincount(mask[conflicted].astype(int),minlength=4)
        counts=np.bincount(mask[mask<4],minlength=4)
        dropped+=loss;support+=counts
        clean=mask.copy();clean[conflicted]=255
        fname=r["stem"]+".png"
        Image.fromarray(clean).save(target/fname)
        records.append(dict(number=r["number"],id=r["id"],session=r["session"],stamp=r["stamp"],
                           target="训练监督/"+fname,baseline_target_sha=r["trainingIdSha"],screened_target_sha=pixel_hash(clean),
                           labeled_by_class=counts.tolist(),set_aside_by_class=loss.tolist(),original_sha256=r["originalSha"]))
    manifest(HERE/"当前训练清单.jsonl",records)
    manifest(HERE/"待重标排除清单.jsonl",[dict(number=r["number"],id=r["id"],session=r["session"],reason="用户指定重新标注") for r in bad])
    manifest(HERE/"相邻帧核对明细.jsonl",pairs)
    summary=dict(allowed=len(allowed),excluded=len(bad),accepted_extra=allowed[-1]["id"],class_order=cat["classes"],
                 gallery_fingerprint=cat["fingerprint"],held_out_splits=splits,recordings=len(groups),
                 unique_pngs=len({r["originalSha"] for r in allowed}),unique_capture_keys=len({(r["session"],r["stamp"]) for r in allowed}),
                 eligible_pairs=len(pairs),tracked_pairs=sum(bool(r["tracked"]) for r in pairs),
                 strong_similarity_pairs=sum(r["tracked"]>=416*318*.25 and r["displacement_median"]<=5 for r in pairs),
                 different_pairs=sum(r["candidate"]>0 for r in pairs),one_sided_pairs=sum(r["only_one"]>0 for r in pairs),
                 frames_masked=int(flags.any(axis=(1,2)).sum()),disagreements_by_ordered_class=matrix.tolist(),point_counts=dict(ints),
                 original_labeled_by_class=support.tolist(),quarantined_by_class=dropped.tolist(),retained_by_class=(support-dropped).tolist(),
                 train_manifest_sha256=sha(HERE/"当前训练清单.jsonl"),quarantine_sha256=sha(HERE/"待重标排除清单.jsonl"),
                 examples=[dict(a=a+1,b=b+1,count=c) for c,a,b in sorted(clips,reverse=True)])
    dump(HERE/"时序核验.json",summary)
    print({k:summary[k] for k in ["eligible_pairs","different_pairs","frames_masked","quarantined_by_class"]},flush=True)

if __name__=="__main__":
    main()
