"""Independent CPU and journal verification of the fixed-epoch three-modality experiment."""
import ast
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from camera import load_grid, sample_grid


HERE=Path(__file__).resolve().parent
PAPER=HERE.parent
PLAN=json.loads((HERE/"protocol.json").read_text())
ARMS=PLAN["modalities"]
SEEDS=PLAN["seeds"]
SCOPES=("all","both_classes_same_frame")


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    h=sha256()
    with p.open("rb") as src:
        for block in iter(lambda:src.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def role_data(role):
    if role not in ("train","validation"): raise ValueError(role)
    path=PAPER/(role+".jsonl")
    assert digest(path)==read(PAPER/"split_lock.json")["manifest_sha256"][path.name]
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    gt=PAPER/"camera_history_current_lidar80"/"targets"/(role+".npy")
    assert digest(gt)==read(gt.with_suffix(".json"))["sha256"]
    target=np.load(gt,mmap_mode="r",allow_pickle=False)
    assert target.shape==(len(rows),320,416)
    return rows,target


def normalization():
    norm=read(HERE/"training_normalization.json"); rows,target=role_data("train")
    total=np.zeros(13); sq=np.zeros(13); count=np.zeros(13,np.int64)
    class_count=np.zeros(4,np.int64); empty=[]
    for i,r in enumerate(rows):
        with np.load(HERE/"terrain_cache"/(r["sample_id"]+".npz"),allow_pickle=False) as z:
            x=z["features"].astype(np.float64); flat=z["flat"]
            assert list(z["columns"])==norm["columns"]
        y=target[i].ravel()[flat]; y=y[y<4]; class_count+=np.bincount(y,minlength=4)
        if not len(y): empty.append(r["sample_id"])
        for j in range(x.shape[1]):
            keep=x[:,11]>0 if j in (6,7,9) else (x[:,12]>0 if j==8 else slice(None))
            v=x[keep,j]; count[j]+=len(v); total[j]+=v.sum(); sq[j]+=v@v
    mean=total/count; scale=np.maximum(np.sqrt(np.maximum(0,sq/count-mean**2)),1.e-5)
    weight=class_count.astype(float)**-.5; weight/=weight.mean()
    np.testing.assert_array_equal(count,norm["feature_valid_counts"])
    np.testing.assert_array_equal(class_count,norm["class_counts"])
    np.testing.assert_allclose(weight,norm["class_weights"],rtol=1.e-12)
    assert empty==norm["supportless_frames"] and len(rows)-len(empty)==norm["frames_with_valid_support"]
    np.testing.assert_allclose(mean,norm["mean"],rtol=1.e-12,atol=1.e-12)
    np.testing.assert_allclose(scale,norm["scale"],rtol=1.e-10,atol=1.e-10)
    return norm,{"train_frames":len(rows),"active_frames":len(rows)-len(empty),"class_counts":class_count.tolist(),
                 "recomputed_valid_counts":count.tolist(),"recomputed_scaling_and_weights_match":True}


def verify_journals(norm,lock):
    source=HERE/"fit_probe.py"
    assert digest(source)==lock["inputs"][source.name]
    node=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=="train_seed")
    # Verify the immutable trainer evaluated all three methods on exactly the same tensors.
    sample,=([n for n in ast.walk(node) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
             and ast.unparse(n.value.func)=="data.batch"])
    assert ast.unparse(sample.targets[0])=="(image, terrain, target)"
    loss,=([n for n in ast.walk(node) if isinstance(n,ast.ListComp)
            and ast.unparse(n.elt).startswith("F.cross_entropy(")])
    assert ast.unparse(loss.generators[0].iter)=="models.values()"
    assert ast.unparse(loss.elt.args[0])=="m(image, terrain)" and ast.unparse(loss.elt.args[1])=="target"
    results={}; curves={}
    active=norm["frames_with_valid_support"]; batches=math.ceil(active/PLAN["batch_frames"])
    for seed in SEEDS:
        run=HERE/"runs"/str(seed)
        with (run/"steps.csv").open() as f: steps=list(csv.DictReader(f))
        with (run/"epochs.csv").open() as f: epochs=list(csv.DictReader(f))
        assert len(epochs)==80 and len(steps)==batches*80
        for i,e in enumerate(epochs):
            assert int(e["epoch"])==i+1 and int(e["frames"])==active
            group=steps[i*batches:(i+1)*batches]
            for j,s in enumerate(group):
                assert (int(s["epoch"]),int(s["batch"]))==(i+1,j+1)
                expected=min(PLAN["batch_frames"],active-j*PLAN["batch_frames"])*PLAN["locations_per_frame"]
                assert int(s["locations"])==expected
                t=(i*batches+j)/(80*batches-1)
                assert abs(float(s["lr"])-(.0001+.0009*(1+math.cos(math.pi*t))/2))<1.e-12
            assert float(e["lr"])==float(group[-1]["lr"])
            assert sum(int(s["locations"]) for s in group)==int(e["locations"])==active*128
            for arm in ARMS:
                values=np.array([float(s[arm]) for s in group])
                assert np.isfinite(values).all() and (values>=0).all()
                assert values.min()-1.e-6<=float(e[arm])<=values.max()+1.e-6
        receipt=read(run/"complete.json")
        assert receipt["epochs"]==80 and receipt["inputs"]==lock["inputs"]
        for a in ARMS:
            assert digest(run/(a+".pt"))==receipt["weights"][a]==lock["runs"][str(seed)][a]
        results[str(seed)]={"epochs":80,"paired_batches":len(steps),"batches_per_epoch":batches,
                           "locations_per_arm":active*128*80,"steps_sha256":digest(run/"steps.csv"),
                           "epochs_sha256":digest(run/"epochs.csv")}
        curves[seed]={a:np.array([float(e[a]) for e in epochs]) for a in ARMS}
    return results,curves


def metrics(cm):
    v=cm.astype(np.float64); gt=v.sum(1); tp=np.diag(v)
    iou=np.divide(tp,gt+v.sum(0)-tp); assert np.isfinite(iou).all()
    return dict(confusion=cm.tolist(),support=gt.astype(np.int64).tolist(),iou=iou.tolist(),
                miou=float(iou.mean()),road_recall=float(tp[1]/gt[1]),impassable_as_road_rate=float(v[3,1]/gt[3]))


def cpu_predict(x,terrain,arm,state):
    def linear(t,name):
        return F.linear(t,state[name+".weight"],state[name+".bias"])
    def branch(t,name):
        t=linear(t,name+".0")
        return F.gelu(F.layer_norm(t,(32,),state[name+".1.weight"],state[name+".1.bias"],1.e-5))
    zero=terrain.new_zeros((len(terrain),32))
    image=branch(x,"camera") if arm!="lidar" else zero
    lidar=branch(terrain,"lidar") if arm!="camera" else zero
    return linear(F.gelu(linear(torch.cat((image,lidar),dim=1),"head.0")),"head.2")


def replay(sid,flat,terrain,norm,preds,states):
    mu=np.asarray(norm["mean"],np.float32); sd=np.asarray(norm["scale"],np.float32)
    normalized=np.clip((terrain-mu)/sd,-8,8)
    gn=terrain[:,11]==0
    for col in (6,7,9): normalized[gn,col]=0
    normalized[terrain[:,12]==0,8]=0
    normalized[:,11:]=terrain[:,11:]
    camera=sample_grid(load_grid(sid),flat)
    results={}
    for a,state in states.items():
        mismatches=0; gap_max=0.0; gap_pixels=[]
        for start in range(0,len(flat),2048):
            chunk=slice(start,start+2048); x=torch.from_numpy(camera[chunk]); t=torch.from_numpy(normalized[chunk])
            expected=preds[a][chunk]
            logits=cpu_predict(x,t,a,state).numpy()
            assert np.isfinite(logits).all()
            observed=logits.argmax(1); diff=np.flatnonzero(observed!=expected)
            if len(diff):
                # Only a near tie of the actual stored class can explain floating-point argmax changes.
                gaps=logits[diff,observed[diff]]-logits[diff,expected[diff]]
                assert np.max(gaps)<=5.e-4,(sid,a,float(np.max(gaps)))
                mismatches+=len(diff); gap_max=max(gap_max,float(gaps.max()))
                gap_pixels.extend(flat[start+diff].tolist())
        results[a]=dict(compared=len(flat),mismatches=mismatches,largest_discrepant_logit_gap=gap_max,
                        differing_flat=gap_pixels)
    return results


def predictions(norm,lock):
    rows,target=role_data("validation")
    scored=read(HERE/"scores.json")
    assert scored["weight_lock_sha256"]==digest(HERE/"weights_lock.json")
    states={}
    for arm in ARMS:
        state=torch.load(HERE/"runs/2411"/(arm+".pt"),map_location="cpu",weights_only=True)
        assert (state["epoch"],state["seed"],state["arm"])==(80,2411,arm) and state["inputs"]==lock["inputs"]
        states[arm]=state["model"]
    results={a:{k:np.zeros((4,4),np.int64) for k in SCOPES} for a in ARMS}
    counts={k:0 for k in SCOPES}; with_support={k:0 for k in SCOPES}; no_overlap=[]; replayed={}; valid_support=0
    for i,r in enumerate(rows):
        sid=r["sample_id"]; cpu_frame=i in (0,len(rows)//3,2*len(rows)//3,len(rows)-1)
        with np.load(HERE/"terrain_cache"/(sid+".npz"),allow_pickle=False) as t:
            flat=t["flat"]
            if cpu_frame: terrain=t["features"]
        assert np.all(np.diff(flat)>0)
        y=target[i].ravel()[flat]
        with np.load(HERE/"preds"/(sid+".npz"),allow_pickle=False) as p:
            np.testing.assert_array_equal(flat,p["flat"]); np.testing.assert_array_equal(y,p["target"])
            pred={a:p[a] for a in ARMS}
        ok=y<4; assert np.isin(y,[0,1,2,3,255]).all()
        if not ok.any(): no_overlap.append(sid)
        with_support["all"]+=int(ok.any())
        valid_support+=int(ok.sum())
        both=bool((y==1).any() and (y==3).any()); counts["all"]+=1; counts["both_classes_same_frame"]+=int(both)
        with_support["both_classes_same_frame"]+=int(both)
        for arm,guess in pred.items():
            assert guess.shape==y.shape and np.isin(guess,[0,1,2,3]).all()
            # Two-dimensional histogram has independent ground-truth and predicted axes.
            cm=np.histogram2d(y[ok],guess[ok],bins=(np.arange(5)-.5,np.arange(5)-.5))[0].astype(np.int64)
            assert cm.sum()==ok.sum()
            results[arm]["all"]+=cm
            if both: results[arm]["both_classes_same_frame"]+=cm
        if cpu_frame: replayed[sid]=replay(sid,flat,terrain,norm,pred,states)
    assert (counts["all"],counts["both_classes_same_frame"])==(370,150)
    assert with_support=={"all":369,"both_classes_same_frame":150} and len(no_overlap)==1
    assert all(with_support[k]==scored["frames_with_scored_support"][k] for k in SCOPES)
    assert no_overlap==scored["no_valid_overlap"]
    for a in ARMS:
        for k in SCOPES:
            m=metrics(results[a][k]); ref=scored["runs"]["2411"][a][k]
            assert counts[k]==scored["frames"][k]
            for field in ("confusion","support"): np.testing.assert_array_equal(m[field],ref[field])
            for field in ("road_recall","impassable_as_road_rate","miou","iou"):
                np.testing.assert_allclose(m[field],ref[field],atol=1.e-15,rtol=0)
            results[a][k]=m
    return {"seed":2411,"frames":counts,"frames_with_scored_support":with_support,"no_valid_overlap":no_overlap,"valid_labeled_locations":valid_support,"metrics":results,"cpu_replay":replayed}


def plot(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from PIL import Image
    font=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    plt.rcParams.update({"font.family":font.get_name(),"axes.unicode_minus":False,"font.size":11})
    fig,axs=plt.subplots(1,3,figsize=(12,3.75),sharex=True,sharey=True)
    names={"camera":"相机","lidar":"雷达","joint":"相机＋雷达"}
    inks={"camera":"#255C8A","lidar":"#BF6723","joint":"#347759"}
    styles={"camera":"-","lidar":"--","joint":"-."}
    for ax,seed in zip(axs,SEEDS):
        for a in ARMS:
            ax.plot(np.arange(1,81),curves[seed][a],color=inks[a],ls=styles[a],label=names[a],lw=1.8)
        ax.set_title(f"种子 {seed}",fontsize=12)
        ax.set_xlabel("训练轮次");ax.set_xticks([1,20,40,60,80]);ax.set_xlim(1,80)
        ax.grid(axis="y",lw=.55,color="#D4D9DC");ax.spines[["top","right"]].set_visible(False)
    axs[0].set_ylabel("训练加权交叉熵（对数刻度）")
    axs[0].set_yscale("log")
    low=min(y.min() for lines in curves.values() for y in lines.values())
    high=max(y.max() for lines in curves.values() for y in lines.values())
    ticks=[x for x in (.01,.02,.05,.1,.2,.5,1.,2.) if .85*low<=x<=1.15*high]
    axs[0].set_yticks(ticks,labels=[f"{x:g}" for x in ticks]);axs[0].set_ylim(.85*low,1.15*high)
    fig.legend(*axs[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.99),frameon=False,ncol=3)
    fig.subplots_adjust(top=.80,bottom=.19,left=.065,right=.985,wspace=.10)
    path=HERE/"三种子训练曲线.png";fig.savefig(path,dpi=200,facecolor="white");plt.close(fig)
    with Image.open(path) as img:
        img.load(); assert img.size==(2400,750)
    return {"path":path.name,"sha256":digest(path),"dimensions":[2400,750],"y":"class-weighted training cross-entropy (log scale)"}


if __name__=="__main__":
    torch.set_num_threads(1)
    lock=read(HERE/"weights_lock.json")
    assert {k:digest(HERE/k) for k in lock["inputs"]}==lock["inputs"]
    norm,norm_report=normalization()
    journals,curves=verify_journals(norm,lock)
    with torch.inference_mode(): scores=predictions(norm,lock)
    out=dict(passed=True,train_normalization_check=norm_report,training_runs=journals,
             batch_evidence="The frozen trainer calls data.batch once per minibatch and passes the same image/terrain/target tensors to all three methods. Shared journal lines identify each seed/epoch/batch and sample count. Individual sampled pixel IDs were not journaled.",
             independent_2411=scores,curve=plot(curves),weight_lock_sha256=digest(HERE/"weights_lock.json"),
             scores_sha256=digest(HERE/"scores.json"),verifier_sha256=digest(Path(__file__)))
    path=HERE/"verify_probe.json";tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n");tmp.replace(path)
    print("verified",scores["frames"],scores["valid_labeled_locations"],{k:v["paired_batches"] for k,v in journals.items()},flush=True)
