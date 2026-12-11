"""Publish native training images and masks, with parity to every effective training target."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import re
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT=Path(__file__).resolve().parent
PACK=OUT/"复核包"
DS=OUT.parent
R2=(DS/json.loads((DS/"training_protocol.json").read_bytes())["data"]["sample_root"]).resolve()
WORK=(DS/json.loads((DS/"training_protocol.json").read_bytes())["data"]["working_cache_root"]).resolve()
SUP=DS/"vehicle_surface_probe/area_subtypes80"
W,H=1624,1240
AW,AH=416,318
LABELS=["未收割作物","道路","已收区","不可通行区"]
SUBS=["人员","外部车辆或农机","沟渠或陡坎"]
PAL=np.array([[240,182,34],[70,164,239],[110,201,84],[184,89,214]],np.uint8)
FINE=np.array([[251,92,90],[63,207,217],[246,143,49]],np.uint8)
CODES={"weishouge":0,"daolu":1,"yishouge":2,"wufatongguoquyu":3,"blocked_person":3,"blocked_external_vehicle":3,"blocked_ditch_bank":3}
CHILD={"blocked_person":0,"blocked_external_vehicle":1,"blocked_ditch_bank":2}
SUBSHEET=SUP/"label_manifest.json"
cv2.setNumThreads(1)

def read(p):return json.loads(p.read_bytes())

def sha(p):
    h=sha256()
    with p.open("rb") as file:
        for block in iter(lambda:file.read(2**20),b""):h.update(block)
    return h.hexdigest()

def ah(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def save_json(path,obj):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,separators=(",",":"),allow_nan=False),encoding="utf-8")
    tmp.replace(path)

def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]

def jobs():
    lock=read(DS/"split_lock.json");split=read(SUP/"split_plan.json");annotations=read(SUBSHEET)
    for role in ("train","validation","test"):
        name=role+".jsonl"
        assert sha(DS/name)==lock["manifest_sha256"][name]
    train=lines(DS/"train.jsonl")
    assert len(train)==lock["splits"]["train"]["frames"]==1333
    newmap={r["id"]:r for r in read(SUP/"new_sensor_manifest.json")}
    pilots={r["id"]:r for r in annotations["assets"] if r["group"] in ("old","new")}
    targets=DS/"camera_history_current_lidar80/targets/train.npy"
    assert read(targets.with_suffix(".json"))["sha256"]==sha(targets)
    rows=[]
    for i,r in enumerate(train):
        sid=r["sample_id"]
        area={"sep_area":"九月作业区","oct_west":"十月西区","oct_east":"十月东区"}[r["work_area"]]
        rows.append(dict(id=sid,group="冻结训练",area=area,session=r["session"],stamp=r["camera_stamp_ns"],
                         folder=str(R2/r["frame_dir"]),cache=r["cache_file"],target=i,pilot=pilots.get(sid)))
    for sid in split["train_add"]:
        r=newmap[sid];assert r["role"]=="train_add" and pilots[sid]["group"]=="new"
        rows.append(dict(id=sid,group="补入训练",area="补样 "+r["session"][:8],session=r["session"],stamp=r["camera"]["stamp_ns"],
                         folder=str(SUP/"sensor_cache/samples"/sid),rgb_sha=r["rgb_sha256"],pilot=pilots[sid]))
    excluded=lines(DS/"validation.jsonl")+lines(DS/"test.jsonl")
    exclude_ids={r["sample_id"] for r in excluded}|set(split["field_test"])
    exclude_stamps={(r["session"],r["camera_stamp_ns"]) for r in excluded}
    exclude_stamps.update((newmap[s]["session"],newmap[s]["camera"]["stamp_ns"]) for s in split["field_test"])
    assert len(rows)==len({r["id"] for r in rows})==1361
    assert {r["id"] for r in rows}.isdisjoint(exclude_ids)
    assert {(r["session"],r["stamp"]) for r in rows}.isdisjoint(exclude_stamps)
    assert set(pilots)<=set(r["id"] for r in rows)
    for i,r in enumerate(rows):
        r["number"]=i+1
        assert re.fullmatch(r"[a-zA-Z0-9_\-.]+",r["id"])
    return rows

def raster_polygons(path):
    doc=read(path);assert (doc["imageWidth"],doc["imageHeight"])==(W,H)
    def masks(mapping,k):
        planes=np.zeros((k,H,W),np.uint8)
        for s in doc["shapes"]:
            name=s["label"];assert name in CODES and s["shape_type"]=="polygon"
            if name in mapping:
                coords=np.asarray(s["points"])
                assert np.array_equal(coords,np.rint(coords)) and len(coords)>=3
                cv2.fillPoly(planes[mapping[name]],[coords.astype(np.int32)],1)
        return np.where(planes.sum(0)==1,planes.argmax(0),255).astype(np.uint8)
    parent=masks(CODES,4);sub=masks(CHILD,3);sub[parent!=3]=255
    return parent,sub

def training_size(ids):
    return np.pad(cv2.resize(ids,(AW,AH),interpolation=cv2.INTER_NEAREST_EXACT),((1,1),(0,0)),constant_values=255)

def lut(colors):
    table=np.zeros((256,3),np.uint8);table[:len(colors)]=colors;table[255]=[120,130,136];return table

def indexed(path,ids,colors):
    im=Image.fromarray(ids,mode="P")
    im.putpalette(lut(colors).ravel().tolist())
    im.save(path,transparency=255,compress_level=3)
    with Image.open(path) as check:
        assert check.mode=="P" and check.info["transparency"]==255
        np.testing.assert_array_equal(np.asarray(check),ids)
        assert np.array_equal(np.array(check.getpalette()[:3*len(colors)]).reshape(-1,3),colors)

def boundary(a):
    # Draw the inside of each region. Adjacent known classes both retain their own colour.
    minval=cv2.erode(a,KERNEL);maxval=cv2.dilate(a,KERNEL)
    return np.where((a!=255)&((minval!=a)|(maxval!=a)),a,255).astype(np.uint8)

def overlay(rgb,ids,colors,edges,alpha):
    known=ids!=255
    tint=lut(colors)[ids]
    normal=cv2.addWeighted(rgb,1-alpha,tint,alpha,0)
    out=rgb.copy();out[known]=normal[known]
    strong=edges!=255
    out[strong]=lut(colors)[edges[strong]]
    return out

def footer(rgb,frame,sub=False):
    h=91;sheet=Image.new("RGB",(W,H+h),"#f6f8f3")
    sheet.paste(Image.fromarray(rgb),(0,0));d=ImageDraw.Draw(sheet)
    d.text((18,H+7),f'{frame["number"]:04d}   {frame["id"]}    {frame["group"]}',font=SMALL,fill="#24413c")
    if sub: entries=list(zip(SUBS,FINE))+[("父类不可通行区",PAL[3])]
    else: entries=list(zip(LABELS,PAL))+[("斜纹为未标或忽略",[143,151,155])]
    x=20
    for name,col in entries:
        d.rectangle((x,H+53,x+19,H+72),fill=tuple(map(int,col)))
        d.text((x+28,H+46),name,font=FONT,fill="#193735")
        x+=int(d.textlength(name,font=FONT))+67
    if frame["group"]=="补入训练" or sub:
        d.text((W-286,H+46),"目视试标 · 待人工复核",font=FONT,fill="#8b452d")
    return sheet

KERNEL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7))
fontfile=subprocess.check_output(["fc-match","-f","%{file}","Noto Sans CJK SC:lang=zh-cn"],text=True).strip()
FONT=ImageFont.truetype(fontfile,23);SMALL=ImageFont.truetype(fontfile,20)
HATCH=((np.arange(H,dtype="i4")[:,None]+np.arange(W,dtype="i4")[None,:])%26)<3
TARGETS=None

def prepare(r):
    global TARGETS
    sid=r["id"];base=Path(r["folder"]);pilot=r["pilot"];old=r["group"]=="冻结训练"
    stem=f'{r["number"]:04d}_{sid}'
    def at(kind,ext="png"):
        return PACK/kind/r["group"]/(stem+"."+ext)
    rec=read(base/"record.json")
    assert (rec["sample_id"],rec["camera_stamp_ns"],rec["session"])==(sid,r["stamp"],r["session"])
    source=base/"image.png";rgb=cv2.cvtColor(cv2.imread(str(source)),cv2.COLOR_BGR2RGB)
    assert rgb.shape==(H,W,3)
    if old:
        parent=cv2.imread(str(base/"semantic.png"),cv2.IMREAD_GRAYSCALE)
        if TARGETS is None: TARGETS=np.load(DS/"camera_history_current_lidar80/targets/train.npy",mmap_mode="r")
        target=TARGETS[r["target"]]
        with np.load(WORK/r["cache"],allow_pickle=False) as pack:
            np.testing.assert_array_equal(pack["sem"],target)
            np.testing.assert_array_equal(pack["rgb"][1:-1],cv2.resize(rgb,(AW,AH),interpolation=cv2.INTER_AREA))
    else:
        assert ah(rgb)==r["rgb_sha"]
    sub=None
    if pilot:
        src=SUP/"labels"/(sid+".npz");assert sha(src)==pilot["mask_sha256"]
        with np.load(src,allow_pickle=False) as z:
            pilot_parent,pilot_fine=z["parent"],z["subtype"]
        candidate,sub=raster_polygons(SUP/"labelme"/pilot["group"]/(sid+".json"))
        if old:np.testing.assert_array_equal(target,pilot_parent)
        else:parent=candidate;target=pilot_parent
        sub[parent!=3]=255
        np.testing.assert_array_equal(training_size(sub),pilot_fine)
    native_work=training_size(parent)
    np.testing.assert_array_equal(native_work,target)
    assert parent.shape==(H,W) and np.isin(parent,[0,1,2,3,255]).all() and np.all(target[[0,-1]]==255)
    shutil.copyfile(source,at("原图"))
    rawhash=sha(source);assert sha(at("原图"))==rawhash
    indexed(at("四类掩膜"),parent,PAL)
    indexed(at("训练尺寸掩膜"),target,PAL)
    edge=boundary(parent)
    indexed(at("类别轮廓"),edge,PAL)
    striped=(parent==255)&HATCH
    void=np.where(striped,0,255).astype(np.uint8)
    indexed(at("忽略区斜纹"),void,np.array([[205,211,208]],np.uint8))
    pic=overlay(rgb,parent,PAL,edge,.40)
    pic[striped]=np.rint(.63*pic[striped]+.37*np.array([190,197,194])).astype(np.uint8)
    footer(pic,r).save(at("标注叠图","jpg"),quality=90,subsampling=0)
    sub_counts=[0,0,0];fine_present=False
    if sub is not None:
        assert np.all(parent[sub<3]==3)
        sc=np.bincount(sub.ravel(),minlength=256);sub_counts=sc[:3].tolist()
        fine_present=any(sub_counts)
        if fine_present:
            indexed(at("子类掩膜"),sub,FINE)
            subedge=boundary(sub);indexed(at("子类轮廓"),subedge,FINE)
            pilotpic=overlay(rgb,np.where(parent==3,3,255).astype("u1"),PAL,np.where(edge==3,3,255).astype("u1"),.22)
            footer(overlay(pilotpic,sub,FINE,subedge,.60),r,True).save(at("子类叠图","jpg"),quality=90,subsampling=0)
    hist=np.bincount(parent.ravel(),minlength=256)
    whist=np.bincount(target.ravel(),minlength=256)
    return dict(id=sid,number=r["number"],group=r["group"],area=r["area"],session=r["session"],stamp=str(r["stamp"]),stem=stem,
                counts=hist[[0,1,2,3,255]].tolist(),trainingCounts=whist[[0,1,2,3,255]].tolist(),fineCounts=sub_counts,
                trial=pilot is not None,fine=fine_present,originalSha=rawhash,parentIdSha=ah(parent),trainingIdSha=ah(target),
                fineIdSha=ah(sub) if fine_present else None)

def main():
    batches=jobs()
    dirs=["原图","四类掩膜","类别轮廓","训练尺寸掩膜","忽略区斜纹","标注叠图","子类掩膜","子类轮廓","子类叠图"]
    for d in dirs:
        for g in ("冻结训练","补入训练"):(PACK/d/g).mkdir(parents=True,exist_ok=True)
    frames=[]
    with ProcessPoolExecutor(max_workers=7) as pool:
        for k,rec in enumerate(pool.map(prepare,batches,chunksize=1),1):
            frames.append(rec)
            if k%100==0 or k==1:print("verified and rendered",k,"/",len(batches),flush=True)
    frozen=[r for r in frames if r["group"]=="冻结训练"]
    total=np.sum([r["trainingCounts"] for r in frozen],axis=0)
    np.testing.assert_array_equal(total,read(DS/"split_lock.json")["splits"]["train"]["working_resolution_label_counts"]["pixels_by_id"])
    assert len(frozen)==1333 and len(frames)==1361
    for r in frames:
        assert sum(r["counts"])==W*H and sum(r["trainingCounts"])==416*320
    fp=sha256("".join(r["id"]+":"+r["originalSha"]+":"+r["parentIdSha"]+":"+(r["fineIdSha"] or "")+"\n" for r in frames).encode()).hexdigest()
    meta=dict(dataset="AutoHar-01",fingerprint=fp,native=[W,H],working=[416,320],content=[416,318],classes=LABELS,subtypes=SUBS,
              colors=PAL.tolist(),fineColors=FINE.tolist(),counts=dict(total=len(frames),frozen=len(frozen),added=28,
              fine_old=sum(r["fine"] for r in frozen),fine_new=sum(r["fine"] for r in frames if r["group"]!="冻结训练"),
              pilot_frames=sum(r["trial"] for r in frames)),frames=frames)
    save_json(PACK/"标注清单.json",meta)
    tmp=PACK/"catalog.part";tmp.write_text("window.TRAIN_REVIEW = "+json.dumps(meta,ensure_ascii=False,separators=(",",":"))+";\n",encoding="utf-8");tmp.replace(PACK/"catalog.js")
    save_json(OUT/"生成核验.json",dict(**{k:v for k,v in meta.items() if k!="frames"},frozen_target_pixels=total.tolist(),train_manifest_sha256=sha(DS/"train.jsonl"),
            supplemental_split_sha256=sha(SUP/"split_plan.json"),supplemental_labels_sha256=sha(SUBSHEET),
            parent_and_rgb_checked=len(frames),effective_training_masks_checked=len(frames),native_dimensions=[W,H],
            sessions=dict(Counter(r["session"] for r in frames)),paths_are_training_only=True))
    print(meta["counts"],flush=True)

if __name__=="__main__":
    main()

