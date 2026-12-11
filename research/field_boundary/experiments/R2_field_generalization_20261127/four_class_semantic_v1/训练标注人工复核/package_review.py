"""Read the deliverables and package a fully offline review copy."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile,ZIP_STORED,ZIP_DEFLATED
import json
import os
import numpy as np
from PIL import Image

from build_review import PACK,OUT,W,H,read,sha,ah,save_json

def check(r):
    def path(name,ext="png"):return PACK/name/r["group"]/(r["stem"]+"."+ext)
    assert sha(path("原图"))==r["originalSha"]
    for name,digest,size in [("四类掩膜",r["parentIdSha"],(W,H)),("训练尺寸掩膜",r["trainingIdSha"],(416,320))]+([("子类掩膜",r["fineIdSha"],(W,H))] if r["fine"] else []):
        with Image.open(path(name)) as im:
            a=np.asarray(im)
            assert im.size==size and im.mode=="P" and ah(a)==digest and im.info["transparency"]==255
            idx=[0,1,2,3,255] if name!="子类掩膜" else [0,1,2]
            counts=np.bincount(a.ravel(),minlength=256)[idx].tolist()
            expected=r["trainingCounts"] if name=="训练尺寸掩膜" else r["fineCounts"] if name=="子类掩膜" else r["counts"]
            assert counts==expected
    for name in ["标注叠图"]+(["子类叠图"] if r["fine"] else []):
        with Image.open(path(name,"jpg")) as im:
            im.load();assert im.size==(W,H+91) and im.mode=="RGB"
    assert path("忽略区斜纹").exists() and path("类别轮廓").exists()
    if r["fine"]:assert path("子类轮廓").exists()
    return r["id"]

def main():
    m=read(PACK/"标注清单.json");frames=m["frames"];ids=[r["id"] for r in frames]
    with ThreadPoolExecutor(max_workers=5) as pool:
        assert list(pool.map(check,frames))==ids
    counts=m["counts"]
    assert counts["total"]==len(list((PACK/"标注叠图").rglob("*.jpg")))==1361
    assert counts["fine_new"]+counts["fine_old"]==len(list((PACK/"子类叠图").rglob("*.jpg")))==55
    js=(PACK/"catalog.js").read_text()
    assert json.loads(js.removeprefix("window.TRAIN_REVIEW = ").removesuffix(";\n"))==m
    assets=sorted(p for p in PACK.rglob("*") if p.is_file() and not any(x.startswith(".") for x in p.relative_to(PACK).parts))
    fixed={"开始核对.html","review.js","catalog.js","标注清单.json","阅读说明.txt"}
    assert set(p.name for p in assets if p.parent==PACK)==fixed
    assert len(assets)==6*len(frames)+3*55+len(fixed),len(assets)
    final=OUT/"全量训练标注离线复核包.zip";tmp=OUT/"离线复核包.partial"
    with ZipFile(tmp,"w",allowZip64=True) as z:
        for p in assets:
            key="AutoHar训练标注复核/"+p.relative_to(PACK).as_posix()
            z.write(p,key,compress_type=ZIP_STORED if p.suffix.lower() in (".png",".jpg") else ZIP_DEFLATED)
    with ZipFile(tmp) as z:
        assert z.testzip() is None and len(z.namelist())==len(assets)
        arcmeta=json.loads(z.read("AutoHar训练标注复核/标注清单.json"));assert arcmeta==m
    os.replace(tmp,final)
    info=dict(frames=len(frames),subtype_overlays=55,checked_all_png_mask_hashes=True,checked_all_rgb_hashes=True,
              fully_decoded_overlays=len(frames)+55,zip_members=len(assets),zip_crc="all members",zip_bytes=final.stat().st_size,
              zip_sha256=sha(final),dataset_fingerprint=m["fingerprint"])
    save_json(OUT/"交付核验.json",info);print(info,flush=True)
if __name__=="__main__":main()

