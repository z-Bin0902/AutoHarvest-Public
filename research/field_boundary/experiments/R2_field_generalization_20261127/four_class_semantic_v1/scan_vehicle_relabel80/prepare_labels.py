"""Ingest the completed LabelMe originals and propagate the existing ignore convention."""
import base64
import io
import shutil
import sys
from collections import Counter, defaultdict
import cv2
import numpy as np
from PIL import Image, ImageDraw
from paths import HERE,DS,QC,CLEAN,DESK,H,W,digest,frame,jobs,pixel_sha,read,rows,save

sys.path.insert(0,str(QC))
from audit_pairs import assess

CODES = {"weishouge":0,"daolu":1,"yishouge":2,"wufatongguoquyu":3}
COLORS = np.array([[228,174,62],[101,135,178],[73,151,108],[150,116,153]],np.uint8)

def label_frame(row, delivery, dest):
    stem=f'{delivery["number"]:04d}_{row["sample_id"]}'
    source=DESK/"01-重新标注"
    png, label=source/(stem+".png"), source/(stem+".json")
    doc=read(label)
    assert row["sample_id"]==delivery["id"] and row["session"]==delivery["session"]
    assert row["camera_stamp_ns"]==int(delivery["camera_stamp_ns"])
    assert digest(png)==delivery["sha256"]==digest(frame(row)/"image.png"),stem
    assert doc["imagePath"].replace("\\","/").split("/")[-1]==png.name
    assert (doc["imageWidth"],doc["imageHeight"])==(1624,1240)
    with Image.open(png) as f:
        image=np.array(f.convert("RGB"))
    if doc.get("imageData"):
        with Image.open(io.BytesIO(base64.b64decode(doc["imageData"],validate=True))) as f:
            np.testing.assert_array_equal(np.asarray(f.convert("RGB")),image)
    bits=np.zeros(image.shape[:2],np.uint8)
    counts=Counter()
    for shape in doc["shapes"]:
        points=np.asarray(shape["points"],np.float64)
        assert shape["shape_type"]=="polygon" and len(points)>=3 and np.isfinite(points).all()
        assert not shape.get("flags") and not shape.get("mask") and not shape.get("group_id")
        code=CODES[shape["label"]]
        layer=Image.new("L",(1624,1240))
        ImageDraw.Draw(layer).polygon([tuple(p) for p in points],fill=1)
        bits[np.asarray(layer,dtype=bool)] |= 1<<code
        counts[shape["label"]]+=1
    assert counts
    native=np.full(bits.shape,255,np.uint8)
    for code in range(4):
        native[bits==(1<<code)]=code
    y=np.full((H,W),255,np.uint8)
    y[1:-1]=cv2.resize(native,(W,H-2),interpolation=cv2.INTER_NEAREST_EXACT)
    target=dest/"人工标注"/label.name
    shutil.copyfile(label,target)
    assert digest(target)==digest(label)
    return y,dict(number=delivery["number"],sample_id=row["sample_id"],source_png_sha256=digest(png),
                  label_sha256=digest(target),polygons=dict(counts),full_overlap=int(np.count_nonzero(bits&(bits-1))),
                  original_working_valid=int((y<4).sum()))

def main():
    cv2.setNumThreads(1)
    g=jobs(); rr=g["train"]; old=read(CLEAN/"训练输入核验.json")
    (HERE/"人工标注").mkdir(exist_ok=True); (HERE/"返标叠图").mkdir(exist_ok=True)
    assert digest(CLEAN/"clean_train_targets.npy")==old["targets_sha256"]
    before=np.load(CLEAN/"clean_train_targets.npy",mmap_mode="r")
    ys=np.full((len(rr),H,W),255,np.uint8);ys[:len(before)]=before
    oldrows=rows(QC/"当前训练清单.jsonl")
    assert [r["sample_id"] for r in rr[:1334]]==[r["id"] for r in oldrows]
    listed=read(DESK/"交接清单.json")
    assert [r["number"] for r in listed]==list(range(1335,1362))
    audits=[]
    for i,entry in enumerate(listed,1334):
        ys[i],info=label_frame(rr[i],entry,HERE);audits.append(info)
    sessions=defaultdict(list)
    for i,r in enumerate(rr): sessions[r["session"]].append(i)
    def rgb(i):
        src=cv2.imread(str(frame(rr[i])/"image.png"))
        assert src is not None
        return cv2.cvtColor(cv2.resize(src,(W,H-2),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    y,x=np.mgrid[:H-2,:W].astype(np.float32); flags={};pairs=[]
    for members in sessions.values():
        ids=sorted(members,key=lambda i:rr[i]["camera_stamp_ns"])
        for a,b in zip(ids,ids[1:]):
            dt=(rr[b]["camera_stamp_ns"]-rr[a]["camera_stamp_ns"])/1e9
            if max(a,b)<1334 or not 0<dt<=5: continue
            stats,fa,fb=assess(rgb(a),rgb(b),ys[a,1:-1],ys[b,1:-1],flow,x,y)
            for i,flag in ((a,fa),(b,fb)):
                if i not in flags: flags[i]=np.zeros(flag.shape,bool)
                flags[i]|=flag
            pairs.append(dict(earlier=rr[a]["sample_id"],later=rr[b]["sample_id"],seconds=dt,**stats))
    for i,flag in flags.items():ys[i,1:-1][flag]=255
    changecount=int(np.count_nonzero(ys[:1334]!=before))
    for i,info in enumerate(audits,1334):
        lab=ys[i,1:-1];img=rgb(i);over=img.copy();valid=lab<4
        over[valid]=np.rint(.5*img[valid]+.5*COLORS[lab[valid]]).astype(np.uint8)
        Image.fromarray(np.hstack((img,over))).save(HERE/"返标叠图"/(rr[i]["sample_id"]+".jpg"),quality=94)
        info["working_valid_by_class"]=np.bincount(lab[valid],minlength=4).tolist()
        info["ignored_temporal"]=info["original_working_valid"]-int(valid.sum())
        assert valid.any()
    f=HERE/"targets.npy";tmp=f.with_suffix(".part.npy");np.save(tmp,ys);tmp.replace(f)
    hist=np.bincount(ys.ravel(),minlength=256);assert hist[4:255].sum()==0 and (ys[:,[0,-1]]==255).all()
    save(HERE/"返标核验.json",dict(train=1361,south=370,north=160,old_clean_sha256=old["targets_sha256"],
         new_frames=audits,temporal_pairs=pairs,additional_ignored_old=changecount,targets_sha256=digest(f),
         total_valid_by_class=hist[:4].tolist(),total_ignored=int(hist[255])))
    gallery="<meta charset='utf-8'><title>27 张人工返标</title><h1>27 张人工返标</h1><p>左为原图，右为进入训练的四类区域。金色为未收割作物，蓝色为道路，绿色为已收区，紫色为不可通行区。留白和冲突处保留原图颜色。</p>"
    for item in audits:
        sid=item["sample_id"]
        gallery+=f'<figure><figcaption>{item["number"]} · {sid}</figcaption><img loading="lazy" src="返标叠图/{sid}.jpg"></figure>'
    (HERE/"返标复核.html").write_text(gallery,encoding="utf8")
    print("已合入人工返标",len(audits),"张，四类监督像素",hist[:4].tolist(),flush=True)
if __name__=="__main__":main()

