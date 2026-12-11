"""Certify all 1334 training masks and build the extra frame from causal raw camera and LiDAR."""
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from clean_data import OUT,DS,OLD,QC,SEEDS,lines,read,digest,arr_hash,save_json
from audit_inputs import verify_archive
from study import canvas,save_array,select_previous,rows,utc
from prepare_camera import camera_message,candidates,archive_image
from prepare_posterior import checked_teacher
from paired_model import teacher_logits

def extra_inputs(record_dir):
    meta=read(record_dir/"record.json")
    ref=meta["source"]["camera"];db=Path(ref["db"])
    current,raw=camera_message(db,ref["id"])
    assert db.parent.parent.name==meta["session"]
    assert all(current[k]==v for k,v in ref.items() if k in current)
    assert current["stamp_ns"]==meta["camera_stamp_ns"]
    np.testing.assert_array_equal(raw,archive_image(record_dir/"image.png"))
    available=candidates(db.parent,current);chosen=select_previous(current,available)
    history=None;previous=np.zeros((320,416,3),np.uint8)
    if chosen is not None:
        history,image=camera_message(Path(chosen["db"]),chosen["id"])
        assert all(history[k]==v for k,v in chosen.items()) and history["frame_id"]==current["frame_id"]
        previous=canvas(image)
    with np.load(record_dir/"fusion.npz",allow_pickle=False) as f:
        uv=f["uv"].astype(np.float64);dep=f["depth_m"].astype(np.float32).reshape(-1)
        z=f["xyz"][:,2].astype(np.float32);refl=f["intensity"].astype(np.float32).reshape(-1)
        src=f["source_index"].reshape(-1)
    xy=np.floor((uv+.5)*[416/1624,318/1240]).astype(np.int64);xy[:,1]+=1
    keep=np.flatnonzero((xy[:,0]>=0)&(xy[:,0]<416)&(xy[:,1]>=1)&(xy[:,1]<319)&(dep>0)&np.isfinite(dep)&np.isfinite(z)&np.isfinite(refl))
    flat=416*xy[keep,1]+xy[keep,0];order=np.lexsort((src[keep],dep[keep],flat))
    cells=flat[order];first=np.r_[True,cells[1:]!=cells[:-1]];pix=cells[first];pick=keep[order[first]]
    geometry=np.zeros((4,320*416),np.float16)
    geometry[:,pix]=np.stack([np.clip(dep[pick]/50,0,1),(np.clip(z[pick],-5,5)+5)/10,
                              np.clip(np.log1p(np.maximum(refl[pick],0))/np.log(257.),0,1),np.ones(len(pick))])
    with np.load(record_dir/"terrain.npz",allow_pickle=False) as t:
        np.testing.assert_array_equal(pix,t["flat"])
    assets=dict(rgb=canvas(raw)[None],geometry=geometry.reshape(1,4,320,416),has_history=np.array([history is not None]))
    teachers={}
    for seed in SEEDS:
        model,weight_hash=checked_teacher(seed)
        value=(teacher_logits(model,previous[None]).cpu().numpy() if history is not None else np.zeros((1,4,80,104),np.float16))
        assert value.shape==(1,4,80,104) and value.dtype==np.float16 and np.isfinite(value).all()
        assets[f"history_logits_{seed}"]=value
        teachers[str(seed)]=dict(weight=weight_hash,logits_sha256=arr_hash(value))
        del model
    target=OUT/"S21_inputs.npz"
    tmp=target.with_suffix(".tmp.npz");np.savez_compressed(tmp,**assets);tmp.replace(target)
    return dict(row=dict(sample_id="S21",session=meta["session"],family=meta["family"],camera_stamp_ns=current["stamp_ns"],
                camera_receipt_ns=current["receipt_ns"],previous_camera_stamp_ns=history["stamp_ns"] if history else None),
                current=current,previous=history,camera_candidates=len(available),lidar=meta["source"]["lidar"],
                lidar_receipt_offset_ms=(meta["source"]["lidar"]["receipt_ns"]-current["receipt_ns"])/1e6,
                projected_pixels=len(pix),fusion_npz_sha256=digest(record_dir/"fusion.npz"),teachers=teachers,inputs_sha256=digest(target))

def main():
    cv2.setNumThreads(1)
    q=read(QC/"时序核验.json");v=read(QC/"交付核验.json")
    active=lines(QC/"当前训练清单.jsonl");bad=lines(QC/"待重标排除清单.jsonl")
    assert q["train_manifest_sha256"]==digest(QC/"当前训练清单.jsonl") and q["quarantine_sha256"]==digest(QC/"待重标排除清单.jsonl")
    assert [r["number"] for r in active]==list(range(1,1335)) and [r["number"] for r in bad]==list(range(1335,1362))
    assert v["screened_targets_rechecked"]==len(active) and v["gradient_probe"]["ignored_logit_gradient_max"]==0
    assert [r["sample_id"] for r in rows("train")]==[r["id"] for r in active[:-1]] and active[-1]["id"]=="S21"
    assert not set(r["id"] for r in bad).intersection(r["id"] for r in active)
    held=set(r["session"] for role in ("validation","test") for r in rows(role))
    assert not held.intersection(r["session"] for r in active)
    original=read(OLD/"input_proof.json")
    fresh=verify_archive()
    import json
    for k,vv in fresh.items():
        assert json.loads(json.dumps(vv))==original[k],k
    source=DS/"camera_history_current_lidar80/targets/train.npy";base=np.load(source,mmap_mode="r")
    assert digest(source)==read(source.with_suffix(".json"))["sha256"]
    add=DS/"vehicle_surface_probe/area_subtypes80"
    lastfile=add/"labels/S21.npz";record_dir=add/"sensor_cache/samples/S21"
    assert digest(lastfile)==next(r["mask_sha256"] for r in read(add/"label_manifest.json")["assets"] if r["id"]=="S21")
    with np.load(lastfile) as z:last=z["parent"].copy()
    targets=np.empty((1334,320,416),np.uint8)
    for i,r in enumerate(active):
        with Image.open(QC/r["target"]) as im:y=np.array(im)
        origin=base[i] if i<len(base) else last
        assert arr_hash(y)==r["screened_target_sha"] and arr_hash(origin)==r["baseline_target_sha"]
        assert np.isin(y,[0,1,2,3,255]).all() and (y[[0,-1]]==255).all()
        assert np.all((origin==y)|(y==255))
        assert np.count_nonzero(y!=origin)==sum(r["set_aside_by_class"])
        targets[i]=y
    target=OUT/"clean_train_targets.npy";save_array(target,targets)
    counts=np.bincount(targets.ravel(),minlength=256)
    assert counts[:4].tolist()==q["retained_by_class"]
    supplement=extra_inputs(record_dir)
    assert supplement["row"]["session"]==active[-1]["session"] and supplement["row"]["camera_stamp_ns"]==int(active[-1]["stamp"])
    assert digest(record_dir/"image.png")==active[-1]["original_sha256"]
    proof=dict(manifest=q["train_manifest_sha256"],excluded=q["quarantine_sha256"],archived_inputs=digest(OLD/"input_proof.json"),
               targets_sha256=digest(target),valid_by_class=counts[:4].tolist(),ignored=int(counts[255]),removed=q["quarantined_by_class"],
               eligible=1334,previous_frozen_training=1333,south=370,north=160,S21=supplement)
    path=OUT/"训练输入核验.json"
    if path.exists():assert read(path)==proof
    else:save_json(path,proof)
    print("verified",proof["eligible"],proof["valid_by_class"],"S21 previous",supplement["row"]["previous_camera_stamp_ns"],flush=True)

if __name__=="__main__":
    main()
