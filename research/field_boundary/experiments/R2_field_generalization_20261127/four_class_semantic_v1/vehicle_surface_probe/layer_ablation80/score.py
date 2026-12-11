"""Score the sealed epoch-80 models at every southern labeled measurement."""
import math
from pathlib import Path

import numpy as np
import torch

from layer_models import ARMS, HERE, OUT, SEEDS, inputs, new_inputs, normalized, models_for_seed, seals
from probe import Probe, digest, interpolate, interpolation_lut, read, role_inputs, save
from range_review.road_scores import operating_point, road_auc
from score_probe import confusion, metrics
from terrain import RELEASE, ORIGIN, ROT, save_npz

METHODS = ("camera","archive","mixed","ground","separated")
RECALL = (.80,.90,.95)
DISTANCES = ("under10","10to20","20plus")


def load_locked():
    lock = read(OUT/"weights_lock.json")
    sig = seals()
    sig["normalization.json"] = digest(OUT/"normalization.json")
    assert sig == lock["inputs"]
    models = {}
    for seed in SEEDS:
        new = models_for_seed(seed)
        for arm,m in new.items():
            p = OUT/"runs"/str(seed)/(arm+".pt")
            assert digest(p) == lock["runs"][str(seed)][arm]
            s = torch.load(p,map_location="cpu",weights_only=False)
            assert (s["seed"],s["arm"],s["epoch"],s["inputs"]) == (seed,arm,80,sig)
            m.load_state_dict(s["model"],strict=True)
        for arm,original in (("camera","camera"),("archive","joint")):
            m = Probe(original)
            state = torch.load(HERE/"runs"/str(seed)/(original+".pt"),map_location="cpu",weights_only=False)
            assert state["arm"] == original and state["epoch"] == 80 and state["seed"] == seed
            m.load_state_dict(state["model"],strict=True)
            new[arm]=m.cuda()
        models[seed]={k:m.eval() for k,m in new.items()}
    return models


def geography(row, flat):
    with np.load(HERE/"terrain_cache"/(row["sample_id"]+".npz"),allow_pickle=False) as cache:
        np.testing.assert_array_equal(flat,cache["flat"])
        ids, distance, ground, ok = cache["source_index"],cache["range"],cache["ground_z"],cache["ground_valid"]
    level = np.full(len(flat),-2,"i1")
    with np.load(RELEASE/row["frame_dir"]/"fusion.npz",allow_pickle=False) as f:
        if bool(f["gravity_valid"]):
            native = f["source_index"]
            ix = np.searchsorted(native,ids)
            np.testing.assert_array_equal(native[ix],ids)
            xyz = f["xyz"][ix].astype("f8") @ ROT.T + ORIGIN
            xyz[:,2] = ground
            z = (xyz @ (f["T_world_lidar"][2,:3] @ ROT.T)).astype("f4")
            level[ok] = np.where(z[ok] < -.20,-1,np.where(z[ok] > .20,1,0))
    return np.searchsorted([10.,20.],distance,side="right").astype("u1"), level


def binary_stats(y, decision):
    v = np.bincount(y[decision],minlength=4)
    n = np.bincount(y,minlength=4)
    return dict(true_road=int(v[1]), blocked_as_road=int(v[3]),
                road_recall=float(v[1]/n[1]) if n[1] else None,
                blocked_as_road_rate=float(v[3]/n[3]) if n[3] else None)


def scoped_scores(truth, pred, scores, global_threshold):
    cm = confusion(truth,pred)
    result = dict(default=metrics(cm),operating_points={},global90=binary_stats(truth,scores>=global_threshold))
    arrays = [np.sort(scores[truth==i]) for i in range(4)]
    if len(arrays[1]) and len(arrays[3]):
        for r in RECALL:
            result["operating_points"][f"{r:.2f}"] = operating_point(arrays, math.ceil(r*len(arrays[1])))
        result["road_vs_blocked_auc"] = road_auc(arrays[1],arrays[3])
    return result


def moves(y, old, new):
    return {name:int(p.sum()) for name,p in (
        ("fixed_blocked_false_roads",(y==3)&old&~new),("new_blocked_false_roads",(y==3)&~old&new),
        ("recovered_roads",(y==1)&~old&new),("lost_roads",(y==1)&old&~new))}


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    models=load_locked()
    norm, manifest=read(OUT/"normalization.json"),read(OUT/"feature_manifest.json")
    records, masks=role_inputs("validation")
    lookup, coeff=interpolation_lut()
    pred={k:[] for k in ((s,a) for s in SEEDS for a in METHODS)}
    margins={k:[] for k in pred}
    meta=[]
    frames=[]
    output=OUT/"predictions_2411"
    output.mkdir(exist_ok=True)
    for i,r in enumerate(records):
        sid=r["sample_id"]
        flat,base,extra,grid=inputs(sid,manifest,"validation")
        target=masks[i].ravel()[flat]
        keep=target<4
        dist,level=geography(r,flat)
        yy=target[keep]
        dual=np.any(yy==1) and np.any(yy==3)
        geo=np.empty(len(yy),dtype=[("y","u1"),("frame","u2"),("dual","?"),("distance","u1"),("level","i1"),
                                    ("near_valid","?"),("ref_valid","?"),("has_upper","?")])
        geo["y"],geo["frame"],geo["dual"],geo["distance"],geo["level"]=yy,i,dual,dist[keep],level[keep]
        geo["near_valid"],geo["ref_valid"],geo["has_upper"]=extra[keep,1]>0,extra[keep,4]>0,extra[keep,2]>0
        meta.append(geo)
        frames.append(dict(sample_id=sid,session=r["session"],labeled_measured=len(yy)))
        index=torch.from_numpy(flat.astype("i8")).cuda()
        image_grid=torch.from_numpy(np.array(grid.reshape(-1,384))).cuda()
        t=torch.from_numpy(np.column_stack((base,normalized(extra,norm)))).cuda()
        fp={k:np.empty(len(flat),"u1") for k in pred}
        fs={k:np.empty(len(flat),"f4") for k in pred}
        for start in range(0,len(flat),4096):
            sl=slice(start,start+4096)
            ind=index[sl]
            image=interpolate(image_grid,lookup[ind],coeff[ind])
            old, near, available, above=new_inputs(t[sl])
            local=[]
            for seed in SEEDS:
                m=models[seed]
                local.extend([m["camera"](image,old),m["archive"](image,old),m["mixed"](image,old),
                              m["ground"](image,near,available),m["separated"](image,near,above)])
            logits=torch.stack(local)
            classifications=logits.argmax(2).to(torch.uint8).cpu().numpy()
            score=(logits[:,:,1]-logits[:,:,[0,2,3]].amax(2)).cpu().numpy()
            for j,k in enumerate(pred):
                fp[k][sl]=classifications[j]
                fs[k][sl]=score[j]
        with np.load(HERE/"preds"/(sid+".npz"),allow_pickle=False) as f:
            np.testing.assert_array_equal(f["flat"],flat)
            np.testing.assert_array_equal(f["target"],target)
            np.testing.assert_array_equal(f["camera"],fp[2411,"camera"])
            np.testing.assert_array_equal(f["joint"],fp[2411,"archive"])
        for k in pred:
            assert np.isfinite(fs[k]).all()
            pred[k].append(fp[k][keep])
            margins[k].append(fs[k][keep])
        save_npz(output/(sid+".npz"),dict(flat=flat,target=target,**{a:fp[2411,a] for a in ("camera",*ARMS)}))
        if (i+1)%50==0 or i+1==len(records):
            print("validation",i+1,len(records),flush=True)
    meta=np.concatenate(meta)
    truth=meta["y"]
    y=truth
    scopes={"all":np.ones(len(y),bool),"both":meta["dual"],"level_unknown":meta["level"]==-2,
            "near_ground_valid":meta["near_valid"],"near_ground_missing":~meta["near_valid"],
            "above_observed":meta["has_upper"],"no_above_on_known_reference":meta["ref_valid"]&~meta["has_upper"]}
    for j,name in enumerate(DISTANCES):
        scopes[name]=meta["distance"]==j
        scopes[name+"_level"]=scopes[name]&(meta["level"]==0)
    for session in sorted({r["session"] for r in records}):
        scopes["session/"+session]=np.isin(meta["frame"],[i for i,r in enumerate(records) if r["session"]==session])
    old=read(HERE/"scores.json")
    curve=read(HERE/"range_review/road_operating_points.json")
    assert old["weight_lock_sha256"] == curve["weight_lock_sha256"] == digest(HERE/"weights_lock.json")
    comparison_scopes={"all":"all","both":"both_classes_same_frame", **dict(zip(DISTANCES,("distance_0_10","distance_10_20","distance_20_plus")))}
    results, paired, replay={}, {}, {}
    for seed in SEEDS:
        output_s, paired_s={},{}
        cls={a:np.concatenate(pred.pop((seed,a))) for a in METHODS}
        scores={a:np.concatenate(margins.pop((seed,a))) for a in METHODS}
        thresholds={}
        for a in METHODS:
            parts=[np.sort(scores[a][y==j]) for j in range(4)]
            thresholds[a]=operating_point(parts,math.ceil(.90*len(parts[1])))["threshold"]
        for name, take in scopes.items():
            ys=y[take]
            group={}
            for a in METHODS:
                result=scoped_scores(ys,cls[a][take],scores[a][take],thresholds[a])
                if a in ("camera","archive"):
                    ref="camera" if a=="camera" else "joint"
                    archived_name=comparison_scopes.get(name,name if name.startswith("session/") else None)
                    if archived_name:
                        assert result["default"]["confusion"]==old["runs"][str(seed)][ref][archived_name]["confusion"]
                    if name in ("all","both"):
                        old_scope="dual" if name=="both" else "all"
                        prior=curve["cohorts"][old_scope]["runs"][str(seed)][ref]
                        for op,point in result["operating_points"].items():
                            assert point == prior["operating_points"][op]
                group[a]=result
            output_s[name]=group
        for old_arm,new_arm in (("camera","separated"),("mixed","separated"),("ground","separated"),("mixed","ground")):
            old_mask=scores[old_arm]>=thresholds[old_arm]
            new_mask=scores[new_arm]>=thresholds[new_arm]
            trans=moves(y,old_mask,new_mask)
            diff=(output_s["all"][new_arm]["global90"]["blocked_as_road"]-
                  output_s["all"][old_arm]["global90"]["blocked_as_road"])
            assert trans["new_blocked_false_roads"]-trans["fixed_blocked_false_roads"]==diff
            paired_s[old_arm+"_to_"+new_arm]=dict(at_global_90=trans,default=moves(y,cls[old_arm]==1,cls[new_arm]==1))
        replay[str(seed)]=dict(different_predictions=int((cls["mixed"]!=cls["archive"]).sum()),
                               max_road_score_delta=float(np.max(np.abs(scores["mixed"]-scores["archive"]))))
        results[str(seed)],paired[str(seed)]=output_s,paired_s
        print("scored seed",seed,flush=True)
    support={k:dict(frames=int(len(np.unique(meta["frame"][m]))),points=int(m.sum()),
                    class_counts=np.bincount(y[m],minlength=4).tolist()) for k,m in scopes.items()}
    assert support["all"]["points"]==5336164 and support["all"]["frames"]==369 and len(records)==370
    out=dict(scope="southern validation, identical annotated measured locations",north_used=False,seeds=SEEDS,frames=frames,
        weights_lock_sha256=digest(OUT/"weights_lock.json"),original_all_scores_sha256=digest(HERE/"scores.json"),
        original_roc_sha256=digest(HERE/"range_review/road_operating_points.json"),support=support,runs=results,
        paired_transitions=paired,baseline_replay=replay,
        validation_checks=dict(archived_camera_and_fusion_default_and_equal_recall_reproduced=True,
                               seed2411_prior_per_pixel_predictions_reproduced=True))
    save(OUT/"scores.json",out)
    save(OUT/"progress.json",dict(stage="南区评分完成",frames=len(records),labeled_measured=len(y),seeds=SEEDS))


if __name__=="__main__":
    main()
