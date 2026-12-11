"""Score the nine locked heads on identical, exhaustive southern measured locations."""
from collections import defaultdict
import os

import numpy as np
import torch

from camera import load_grid
from probe import (ARMS, HERE, SEEDS, Probe, bind_inputs, digest, interpolate, interpolation_lut,
                   read, role_inputs, save, standardize, terrain_data)

RANGE_NAMES = ["distance_0_10", "distance_10_20", "distance_20_plus"]


def confusion(target, pred):
    return np.bincount(4*target.astype(np.int64)+pred,minlength=16).reshape(4,4)


def ratio(num,den):
    return float(num/den) if den else None


def metrics(cm):
    support = cm.sum(1)
    tp = cm.diagonal()
    union = support+cm.sum(0)-tp
    iou = [ratio(t,u) for t,u in zip(tp,union)]
    valid = [v for v in iou if v is not None]
    return {"confusion":cm.tolist(),"support":support.tolist(),"total":int(cm.sum()),
            "impassable_as_road":int(cm[3,1]),"impassable_as_road_rate":ratio(cm[3,1],support[3]),
            "road_tp":int(cm[1,1]),"road_recall":ratio(cm[1,1],support[1]),
            "road_precision":ratio(cm[1,1],cm.sum(0)[1]),"iou":iou,"miou":np.mean(valid).item() if valid else None}


def scope_indices(row, target, distance):
    keep = np.flatnonzero(target < 4)
    by_range = np.searchsorted([10.,20.], distance[keep],side="right")
    groups = {"all":keep, "session/"+row["session"]:keep}
    if np.any(target[keep]==1) and np.any(target[keep]==3):
        groups["both_classes_same_frame"] = keep
    for i,name in enumerate(RANGE_NAMES):
        groups[name] = keep[by_range==i]
    return groups


def transitions(truth, camera, joint):
    road, other = truth==1, truth==3
    a,b = camera==1, joint==1
    return np.array([np.count_nonzero(other&a&~b),np.count_nonzero(other&~a&b),
                     np.count_nonzero(road&~a&b),np.count_nonzero(road&a&~b)],np.int64)


@torch.inference_mode()
def main():
    seal = read(HERE/"weights_lock.json")
    expected_inputs = bind_inputs()
    expected_inputs["training_normalization.json"] = digest(HERE/"training_normalization.json")
    assert expected_inputs == seal["inputs"]
    norm = read(HERE/"training_normalization.json")
    models = {}
    for seed in SEEDS:
        for arm in ARMS:
            path=HERE/"runs"/str(seed)/(arm+".pt")
            assert digest(path)==seal["runs"][str(seed)][arm]
            state=torch.load(path,map_location="cpu",weights_only=False)
            assert state["epoch"]==80 and state["arm"]==arm and state["seed"]==seed and state["inputs"]==expected_inputs
            model=Probe(arm)
            model.load_state_dict(state["model"],strict=True)
            models[seed,arm]=model.cuda().eval()
    rows,targets=role_inputs("validation")
    lookup,weight=interpolation_lut()
    matrices=defaultdict(lambda:np.zeros((4,4),np.int64))
    changes=defaultdict(lambda:np.zeros(4,np.int64))
    frames=defaultdict(int)
    support_frames=defaultdict(int)
    empty=[]
    output=HERE/"preds"
    output.mkdir(exist_ok=True)
    for i,row in enumerate(rows):
        sid=row["sample_id"]
        flat,val=terrain_data(HERE/"terrain_cache"/(sid+".npz"))
        target=targets[i].ravel()[flat]
        idx=torch.from_numpy(flat.astype(np.int64)).cuda()
        grid=torch.from_numpy(np.array(load_grid(sid).reshape(-1,384))).cuda()
        terrain=torch.from_numpy(standardize(val,norm)).cuda()
        pred={key:np.empty(len(flat),np.uint8) for key in models}
        for start in range(0,len(flat),4096):
            chunk=slice(start,start+4096)
            indices=idx[chunk]
            image=interpolate(grid,lookup[indices],weight[indices])
            out=torch.stack([model(image,terrain[chunk]).argmax(1) for model in models.values()])
            out=out.to(torch.uint8).cpu().numpy()
            for key,arr in zip(models,out):
                pred[key][chunk]=arr
        groups=scope_indices(row,target,val[:,0])
        if not len(groups["all"]):
            empty.append(sid)
        # Independent prior selection via the original geometry-only z-buffer must agree by true class.
        ref=read(PAPER_REF/(sid+".json"))["confusion"]["supported_rgb"]
        assert np.array_equal(np.sum(ref,axis=1),np.bincount(target[target<4],minlength=4))
        for name,part in groups.items():
            frames[name]+=int(name=="all" or name.startswith("session/") or len(part)>0)
            support_frames[name]+=int(len(part)>0)
            yy=target[part]
            for key,estimate in pred.items():
                matrices[key[0],key[1],name]+=confusion(yy,estimate[part])
            for seed in SEEDS:
                changes[seed,name]+=transitions(yy,pred[seed,"camera"][part],pred[seed,"joint"][part])
        tmp=output/("."+sid+".npz")
        np.savez_compressed(tmp,flat=flat,target=target,**{arm:pred[2411,arm] for arm in ARMS})
        os.replace(tmp,output/(sid+".npz"))
        if (i+1)%25==0 or i==0 or i+1==len(rows):
            print("validation",i+1,len(rows),flush=True)
            save(HERE/"progress.json",dict(stage="southern_scoring",frames=i+1,total=len(rows)))
    groups=list(frames)
    results={}
    for seed in SEEDS:
        result={}
        for arm in ARMS:
            cms = {k:matrices[seed,arm,k] for k in groups}
            assert np.array_equal(cms["all"],sum(cms[k] for k in RANGE_NAMES))
            assert np.array_equal(cms["all"],sum(v for k,v in cms.items() if k.startswith("session/")))
            for k in groups:
                assert np.array_equal(cms[k].sum(1),matrices[2411,"camera",k].sum(1))
            result[arm]={k:metrics(v) for k,v in cms.items()}
        for k in groups:
            a,b,c,d=changes[seed,k]
            assert b-a==matrices[seed,"joint",k][3,1]-matrices[seed,"camera",k][3,1]
            assert c-d==matrices[seed,"joint",k][1,1]-matrices[seed,"camera",k][1,1]
        results[str(seed)]=result
    assert frames["all"]==370 and frames["both_classes_same_frame"]==150
    assert support_frames["all"]+len(empty)==len(rows)
    save(HERE/"scores.json",dict(weight_lock_sha256=digest(HERE/"weights_lock.json"),runs=results,frames=frames,
         frames_with_scored_support=support_frames,no_valid_overlap=empty,
         transitions_order=["removed_3_as_road","added_3_as_road","recovered_true_road","lost_true_road"],
         joint_vs_camera={str(s):{k:changes[s,k].tolist() for k in groups} for s in SEEDS}))
    save(HERE/"progress.json",dict(stage="scored",frames=370,models=len(models)))


if __name__ == "__main__":
    from probe import PAPER
    PAPER_REF = PAPER/"legacy_dual_backbone_eval/frames/single/validation"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    main()
