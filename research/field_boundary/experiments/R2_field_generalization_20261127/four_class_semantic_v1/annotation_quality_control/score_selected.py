"""Score locked heads on identical human labels on both held-out fields."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from train_selected import HERE, DS, SURFACE, PILOT, SEEDS, ARMS, Head
from probe import digest, read, save, interpolation_lut, interpolate, terrain_data, standardize, role_inputs
from camera import load_grid
import terrain
sys.path.append(str(DS/"legacy_dual_backbone_eval"))
from image_features import load_sequence

def count(y, pred):
    return np.bincount(4*y.astype(np.int64)+pred.astype(np.int64),minlength=16).reshape(4,4)

def metrics(cm):
    intersection=cm.diagonal()
    union=cm.sum(0)+cm.sum(1)-intersection
    assert (union>0).all()
    iou=intersection/union
    return dict(confusion=cm.tolist(),iou=iou.tolist(),miou=float(iou.mean()))

def load_models():
    ours=read(HERE/"权重锁定.json")
    archive=read(PILOT/"weights_lock.json")
    assert ours["inputs"]["archived_lock"]==digest(PILOT/"weights_lock.json")
    models={}
    for s in SEEDS:
        for m in ("archived","keep","screened"):
            for arm in ARMS:
                old=m=="archived"
                name=("expanded_coarse" if old else m)+"_"+arm
                path=(PILOT if old else HERE)/"runs"/str(s)/(name+".pt")
                sig=(archive if old else ours)["runs"][str(s)]["weights"][name]
                assert digest(path)==sig
                state=torch.load(path,map_location="cpu",weights_only=False)
                assert state["epoch"]==80 and state["seed"]==s
                net=Head(arm,False).cuda().eval()
                net.load_state_dict(state["model"])
                models[f"{s}/{m}_{arm}"]=net
    return models

def north_inputs():
    p=DS/"test.jsonl"
    assert digest(p)==read(DS/"split_lock.json")["manifest_sha256"][p.name]
    rows=[json.loads(l) for l in p.read_text().splitlines()]
    targets=DS/"camera_history_current_lidar80/targets/test.npy"
    assert digest(targets)==read(targets.with_suffix(".json"))["sha256"]
    cam=DS/"camera_history_current_lidar80/camera/test.jsonl"
    assert digest(cam)==read(DS/"camera_history_current_lidar80/camera_audit.json")["splits"]["test"]["files"][cam.name]
    refs=[json.loads(l) for l in cam.read_text().splitlines()]
    seq=np.load(targets,mmap_mode="r")
    assert len(rows)==len(refs)==len(seq)==160
    return rows,seq,refs

def north_features(row,ref):
    sid=row["sample_id"]
    old=read(DS/"legacy_dual_backbone_eval/image_cache/current"/(sid+".json"))
    assert old["complete"] and old["role"]=="test" and len(old["frames"])==1
    source=old["frames"][0]
    assert (ref["sample_id"],ref["session"])==(sid,row["session"])
    assert ref["current_raw_equals_release"] and old["camera_cdr_sha256"]==ref["current"]["cdr_sha256"]
    assert all(source[k]==v for k,v in ref["current"].items())
    grid,delta=load_sequence(sid)
    assert grid.shape==(1,1369,384) and delta.tolist()==[0.]
    terrain.CACHE=HERE/"北区地形缓存";terrain.CACHE.mkdir(exist_ok=True)
    result=terrain.run_frame(("test",row))
    path=terrain.CACHE/(sid+".npz")
    assert result[-1]==digest(path)
    flat,val=terrain_data(path)
    return grid.reshape(37,37,384),flat,val

@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    models=load_models()
    camera={k:v for k,v in models.items() if k.endswith("_camera")}
    lut,mix=interpolation_lut();norm=read(SURFACE/"training_normalization.json")
    history=read(PILOT/"scores.json")
    assert history["weights_sha256"]==digest(PILOT/"weights_lock.json")
    result={}
    for role in ("validation","test"):
        if role=="validation":
            rows,targets=role_inputs(role)
        else:
            rows,targets,refs=north_inputs()
        measured={k:np.zeros((4,4),np.int64) for k in models}
        elsewhere={k:np.zeros((4,4),np.int64) for k in camera}
        expected_labeled=np.zeros(4,np.int64)
        expected_measured=np.zeros(4,np.int64)
        for idx,(r,tar) in enumerate(zip(rows,targets)):
            sid=r["sample_id"]
            if role=="validation":
                grid=load_grid(sid)
                flat,val=terrain_data(SURFACE/"terrain_cache"/(sid+".npz"))
            else:
                grid,flat,val=north_features(r,refs[idx])
            g=torch.from_numpy(np.array(grid.reshape(-1,384))).cuda()
            geo=torch.from_numpy(standardize(val,norm)).cuda()
            ids=torch.from_numpy(flat.astype(np.int64)).cuda()
            target=tar.ravel()
            valid=target<4
            expected_labeled+=np.bincount(target[valid],minlength=4)
            yf=target[flat];keep=yf<4
            expected_measured+=np.bincount(yf[keep],minlength=4)
            for i in range(0,len(flat),4096):
                sl=slice(i,i+4096);pos=ids[sl]
                ca=interpolate(g,lut[pos],mix[pos])
                pred=torch.stack([m(ca,geo[sl]).argmax(1) for m in models.values()]).to(torch.uint8).cpu().numpy()
                ok=keep[sl];y=yf[sl][ok]
                for k,v in zip(models,pred): measured[k]+=count(y,v[ok])
            valid[flat]=False
            uncovered=np.flatnonzero(valid)
            for i in range(0,len(uncovered),8192):
                where=uncovered[i:i+8192];pos=torch.from_numpy(where).cuda()
                ca=interpolate(g,lut[pos],mix[pos])
                blank=ca.new_zeros((len(pos),13))
                pred=torch.stack([m(ca,blank).argmax(1) for m in camera.values()]).to(torch.uint8).cpu().numpy()
                y=target[where]
                for k,v in zip(camera,pred): elsewhere[k]+=count(y,v)
            if (idx+1)%40==0 or idx+1==len(rows): print(role,idx+1,"/",len(rows),flush=True)
        for k,m in measured.items():
            np.testing.assert_array_equal(m.sum(1),expected_measured)
            if role=="validation" and "archived" in k:
                prev=history["regions"]["south"]["runs"][k.replace("archived","expanded_coarse")]["default"]["confusion"]
                np.testing.assert_array_equal(m,prev)
        dense={k:measured[k]+v for k,v in elsewhere.items()}
        for k,m in dense.items():np.testing.assert_array_equal(m.sum(1),expected_labeled)
        result[role]=dict(frames=len(rows),support_dense=expected_labeled.tolist(),support_measured=expected_measured.tolist(),
                          dense_camera={k:metrics(v) for k,v in dense.items()},measured={k:metrics(v) for k,v in measured.items()})
        save(HERE/(role+"_scores.json"),result[role])
    save(HERE/"留出评分.json",dict(weights_sha256=digest(HERE/"权重锁定.json"),score_script_sha256=digest(Path(__file__)),
        archive_replay="6 southern measured confusion matrices exactly reproduce archived scores",regions=result))

if __name__=="__main__":
    main()
