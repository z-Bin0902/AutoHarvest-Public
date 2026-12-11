"""Verify old camera tokens by source identity and create missing current RGB features."""
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from camera import CACHE, HERE, load_grid, sample_grid, token_xy

PAPER = HERE.parent
PREVIOUS = PAPER / "legacy_dual_backbone_eval"
sys.path.insert(0,str(PREVIOUS))
from image_features import Encoder, MODEL_SHA, file_hash, read, atomic_json, timestamp

DATA = next(p for p in PAPER.parents if (p / "field_boundary_fusion_R2_20261127").is_dir())
SOURCE = DATA / "field_boundary_fusion_R2_20261127"
OCT_DATA = DATA / "multimodal_release_review_20261019_j9jklvmv/full_dataset"
EXPANDED = DATA / "multimodal_training_20261019_i6p36e30/comparisons_5frame_20261020/expanded_training_20261020"
OLD_TEST = EXPANDED / "test_evaluation_20261022"
CAMERA = PAPER / "camera_history_current_lidar80"
META = CACHE / "provenance"


def anchors():
    lock, audit = read(PAPER/"split_lock.json"),read(CAMERA/"camera_audit.json")
    used = set()
    for role in ("train","validation"):
        p = PAPER / (role+".jsonl")
        c = CAMERA / "camera" / p.name
        assert file_hash(p) == lock["manifest_sha256"][p.name]
        assert file_hash(c) == audit["splits"][role]["files"][p.name]
        rows,refs = [[json.loads(l) for l in f.read_text().splitlines()] for f in (p,c)]
        assert len(rows)==len(refs)=={"train":1333,"validation":370}[role]
        for r,a in zip(rows,refs):
            assert r["sample_id"] == a["sample_id"] and r["sample_id"] not in used
            used.add(r["sample_id"])
            assert (r["session"]==a["session"] and r["camera_stamp_ns"]==a["current"]["stamp_ns"]
                    and a["current_raw_equals_release"] and a["released_current_rgb_sha256"]==a["current"]["rgb_sha256"])
            yield role,r,a["current"]


def october_indexes():
    frames = {}
    for clip in read(OCT_DATA/"causal_clips.json")["records"]:
        for f in clip["frames"]:
            key = (str(Path(f["source_bag"]) / f["source_db"]), f["message_id"])
            assert frames.setdefault(key, f) == f
    features = {}
    for path, prefix in ((EXPANDED/"vit_cache.json", "oct_train_val"),
                         (OLD_TEST/"test_vit_cache.json", "oct_holdout")):
        idx = read(path)
        assert idx["backbone_sha256"] == MODEL_SHA and idx["passed"]
        assert idx.get("labels_used_in_cache",idx.get("labels_used")) is False
        assets = read(path.parent/"preflight.json")["asset_sha256"]
        for k,v in idx["index"].items():
            if not k.endswith("|normal"):
                continue
            rel = k.rsplit("|",1)[0]
            p = Path(v["path"])
            local = path.parent / ("test_vit_features" if p.is_absolute() else p.parent) / p.name
            entry = (local,v["sha256"],assets[rel],prefix)
            if rel in features:
                assert entry[1:3] == features[rel][1:3]
            features[rel] = entry
    return frames,features


def checked_old(path, sha):
    if file_hash(path)!=sha:
        raise ValueError(f"Archived camera feature changed: {path}")
    v = np.load(path,allow_pickle=False)
    if v.shape != (1369,384) or v.dtype != np.float32 or not np.isfinite(v).all():
        raise ValueError(f"Invalid archived token shape or values: {path}")
    return v


def choose(encoder, role, r, ref, rgb, old, tokens):
    if role == "validation":
        p = PREVIOUS/"image_cache/current"/(r["sample_id"]+".json")
        marker = read(p)
        assert marker["model_sha256"]==MODEL_SHA and marker["role"]=="validation" and marker["complete"]
        assert (marker["session"],marker["sample_id"])==(r["session"],r["sample_id"])
        frame, = marker["frames"]
        assert all(frame[k]==v for k,v in ref.items())
        path = PREVIOUS/"image_cache"/frame["tokens"]
        return checked_old(path,frame["token_sha256"]), "south_current", dict(old_token_sha256=frame["token_sha256"])
    f = old.get((ref["db"],ref["id"]))
    if f is not None and f["path"] in tokens:
        assert f["header_ns"]==ref["stamp_ns"] and f["recorder_ns"]==ref["receipt_ns"]
        assert f["payload_sha256"]==ref["cdr_sha256"] and f["shape"]==list(rgb.shape)
        # October raw export wrote decoded BGR; the current file is decoded as RGB.
        assert hashlib.sha256(np.ascontiguousarray(rgb[:,:,::-1])).hexdigest()==f["decoded_pixel_sha256"]
        p,h,old_png_sha,name = tokens[f["path"]]
        assert old_png_sha==f["file_sha256"]
        return checked_old(p,h),name,dict(old_token_sha256=h,old_png_sha256=old_png_sha,old_camera_image=f["path"])
    return encoder.encode(rgb),"new_current",{}


def verify_mapping():
    # Independently compute index locations through full-resolution source pixels.
    import torch
    import torch.nn.functional as F
    rng = np.random.default_rng(1942)
    ids = np.r_[416,831,318*416,319*416-1,rng.integers(416,319*416,1000)]
    y,x = np.divmod(ids,416)
    src_x = (x+.5)*1624/416-.5
    src_y = (y-1+.5)*1240/318-.5
    dino_x=(src_x+.5)*(518/1624)-.5
    dino_y=(src_y+.5)*(396/1240)-.5+61
    xy = np.stack(((dino_x+.5)/14-.5,(dino_y+.5)/14-.5),axis=-1)
    np.testing.assert_allclose(token_xy(ids),xy,atol=2e-6,rtol=0)
    data=rng.normal(size=(37,37,384)).astype(np.float32)
    g=torch.from_numpy(data).permute(2,0,1)[None]
    sample_coords=torch.from_numpy((2*(xy+.5)/37-1).astype(np.float32))[None,:,None,:]
    expected=F.grid_sample(g,sample_coords,mode="bilinear",padding_mode="border",align_corners=False)[0,:,:,0].T.numpy()
    result=sample_grid(data,ids)
    diff=float(np.max(np.abs(expected-result)))
    np.testing.assert_allclose(result,expected,atol=2e-5,rtol=1e-5)
    assert sample_grid(data,np.asarray([],np.int32)).shape==(0,384)
    for pad in (0,320*416-1):
        try:
            token_xy([pad])
        except ValueError:
            continue
        raise AssertionError("letterbox pad scored as image")
    return dict(canvas=[416,320],content=[416,318],working_top=1,dino_input=[518,518],
                dino_content=[518,396],dino_top=61,patch_size=14,grid=[37,37,384],
                bilinear_reference="torch.grid_sample align_corners=False border",max_abs=diff)


def main():
    CACHE.mkdir(exist_ok=True)
    META.mkdir(exist_ok=True)
    mapping = verify_mapping()
    encoder = Encoder()
    old,tokens = october_indexes()
    fixture = encoder.old_fixture()
    counts={k:Counter() for k in ("train","validation")}
    crosschecks={}
    rows=list(anchors())
    for i,(role,r,ref) in enumerate(rows):
        sid=r["sample_id"]
        path=CACHE/(sid+".npy")
        marker=META/(sid+".json")
        if marker.exists() and path.exists():
            entry=read(marker)
            assert entry["model_sha256"]==MODEL_SHA and entry["sample_id"]==sid and entry["role"]==role
            assert all(entry["source"][k]==v for k,v in ref.items()) and file_hash(path)==entry["grid_sha256"]
            source=entry["feature_origin"]
        else:
            image=SOURCE/r["frame_dir"]/"image.png"
            with Image.open(image) as im:
                rgb=np.asarray(im.convert("RGB"))
            assert rgb.shape==(1240,1624,3)
            assert hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()==ref["rgb_sha256"], sid
            feat,source,proof=choose(encoder,role,r,ref,rgb,old,tokens)
            if source not in crosschecks and source!="new_current":
                direct=encoder.encode(rgb)
                if not np.array_equal(direct,feat):
                    raise ValueError(f"Image features differ from the frozen source at {sid}: {abs(direct-feat).max()}")
                crosschecks[source]=dict(sample_id=sid,max_abs=0.)
            tmp=path.with_suffix(f".{os.getpid()}.tmp")
            with tmp.open("wb") as f:
                np.save(f,feat.reshape(37,37,384),allow_pickle=False)
            os.replace(tmp,path)
            np.testing.assert_array_equal(load_grid(sid).reshape(1369,384),feat)
            entry=dict(sample_id=sid,session=r["session"],role=role,source=ref,feature_origin=source,
                       model_sha256=MODEL_SHA,rgb_file_sha256=file_hash(image),grid_sha256=file_hash(path),**proof)
            atomic_json(marker,entry)
        counts[role][source]+=1
        if (i+1)%25==0 or i+1==len(rows):
            progress=dict(current=i+1,total=len(rows),last=sid,utc=timestamp(),counts=counts)
            atomic_json(HERE/"camera_progress.json",progress)
            print(json.dumps(progress,ensure_ascii=False),flush=True)
    summary_hash=hashlib.sha256()
    for role,r,ref in rows:
        p=META/(r["sample_id"]+".json")
        m=read(p)
        assert m["role"]==role and np.isfinite(load_grid(r["sample_id"])).all()
        assert m["grid_sha256"]==file_hash(CACHE/(r["sample_id"]+".npy"))
        summary_hash.update((role+" "+r["sample_id"]+" "+file_hash(p)+"\n").encode())
    atomic_json(HERE/"camera_audit.json",dict(complete=True,roles=["train","validation"],frames=len(rows),
            feature_origins=counts,model_sha256=MODEL_SHA,october_fixture=fixture,geometry=mapping,
            direct_source_checks=crosschecks,input="current full-resolution RGB only",north_samples_opened=0,
            ordered_provenance_digest=summary_hash.hexdigest(),verified_utc=timestamp()))


if __name__=="__main__":
    main()
