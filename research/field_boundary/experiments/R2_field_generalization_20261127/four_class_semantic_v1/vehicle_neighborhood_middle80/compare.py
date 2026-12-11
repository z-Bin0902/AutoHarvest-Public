"""Seal all southern selections and reproduce each baseline before making paired comparisons."""
import argparse
import csv
import math
import numpy as np
import torch

from common3d import BASE, HERE, SEEDS, CLASSES, run_dir, digest, read, save
from fusion_data import Frames as ReferenceFrames, P
from point_data import PointFrames
from point_net import PointNet, ReferenceNet, signature
from config import write_csv
from train_semantic import evaluate, metric

METRICS=["mIoU",*CLASSES]
NAMES={"reference":"投影二维编码","vehicle":"车辆三维邻域编码"}

def verify_batches(new, old):
    fields=("epoch","batch","update","frames_in_batch","frames_this_epoch","lr_encoder","lr_decoder")
    with new.open(newline="") as current, old.open(newline="") as previous:
        a=csv.DictReader(current); b=csv.DictReader(previous)
        for update in range(1,13681):
            row=next(a); ref=next(b)
            assert [row[k] for k in fields]==[ref[k] for k in fields]
            assert int(row["update"])==update and math.isfinite(float(row["batch_loss"]))
        assert next(a,None) is None and next(b,None) is None

def seal():
    old_seal=BASE/"评测权重锁定.json"
    old={r["seed"]:r for r in read(old_seal)["models"] if r["arm"]=="M"}
    models=[]
    for seed in SEEDS:
        folder=run_dir("M",seed)
        ref_folder=BASE/"runs"/"M"/f"seed_{seed}"
        complete=read(folder/"complete.json")
        assert (complete["epochs"],complete["updates"],complete["train_frames"],complete["validation_frames"])==(80,13680,1361,370)
        assert complete["signature"]==signature("M",seed)
        ref=read(ref_folder/"complete.json")
        assert complete["initial_common"]==ref["initial_common"] and complete["initial_gate"]==ref["initial_gate"]
        assert complete["parameters"]==complete["trainable_parameters"]==ref["parameters"]==3411925
        changes=read(folder/"整网首轮参数核验.json")
        assert sum(k["parameters"] for k in changes.values())==complete["parameters"]
        assert all(k["changed"]>0 for k in changes.values())
        assert all(min(row.values())>0 for row in read(folder/"雷达逐通道梯度.json").values())
        history=read(folder/"history.json")["epochs"]; ref_history=read(ref_folder/"history.json")["epochs"]
        assert [a["epoch"] for a in history]==list(range(1,81))
        for h,r in zip(history,ref_history):
            assert (h["train_frames"],h["validation"]["frames"])==(1361,370)
            for key in ("epoch","updates","order_sha256","augmentation_sha256","lr"):
                assert h[key]==r[key]
            assert metric(np.asarray(h["validation"]["confusion"]))==(h["validation"]["iou"],h["validation"]["miou"])
        verify_batches(folder/"steps.csv",ref_folder/"steps.csv")
        best=max(history,key=lambda h:h["validation"]["miou"])
        assert (best["epoch"],best["validation"]["miou"])==(complete["best_epoch"],complete["best_miou"])
        assert digest(folder/"best_validation.pt")==complete["best_sha256"] and digest(folder/"final_weights.pt")==complete["final_sha256"]
        assert digest(BASE/old[seed]["file"])==ref["best_sha256"]==old[seed]["sha256"]
        models.append(dict(seed=seed,epoch=complete["best_epoch"],south_miou=complete["best_miou"],
            file=str((folder/"best_validation.pt").relative_to(HERE)),sha256=complete["best_sha256"],
            reference_epoch=old[seed]["epoch"],reference_sha256=old[seed]["sha256"],
            steps_sha256=digest(folder/"steps.csv"),epochs_sha256=digest(folder/"epochs.csv")))
    lock=dict(models=models,criterion="南区370帧逐轮累计的未取整四类mIoU最高，并列取较早轮次",
              reference_lock_sha256=digest(old_seal),input_proof_sha256=digest(HERE/"入网与等价核验.json"))
    path=HERE/"评测权重锁定.json"
    if path.exists():assert read(path)==lock
    else:save(path,lock)
    return models

def capture(net, frames, weights, keep):
    predictions=[]
    net.cuda().eval()
    hook=net.register_forward_hook(lambda module,data,out:predictions.append(out.argmax(1).byte().cpu().numpy())) if keep else None
    try:
        result=evaluate(net,frames,8,weights)
    finally:
        if hook is not None:hook.remove()
    if not keep:return result,None
    pred=np.concatenate(predictions)
    cm=sum(np.bincount(4*t[t<4].astype(np.int64)+p[t<4],minlength=16).reshape(4,4) for t,p in zip(frames.labels,pred))
    assert cm.tolist()==result["confusion"]
    return result,pred

def scoring():
    models=seal()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    scores_file=BASE/"南北整图评分.json"
    assert digest(scores_file)==read(BASE/"配对变化.json")["scores_sha256"]
    base_scores=read(scores_file)
    assert base_scores["seal_sha256"]==digest(BASE/"评测权重锁定.json")
    frozen={(r["role"],r["seed"]):r for r in base_scores["runs"] if r["arm"]=="M"}
    old={r["seed"]:r for r in read(BASE/"评测权重锁定.json")["models"] if r["arm"]=="M"}
    assert digest(BASE.parent/"camera_history_current_lidar80"/"targets"/"test.npy")==base_scores["north_labels_sha256"]
    weights=torch.tensor(P["objective"]["class_weights"],device="cuda",dtype=torch.float32)
    scores=[];tables=[];summary={};maps={}
    for role in ("validation","test"):
        before=[];now=[]
        for item in models:
            seed=item["seed"]
            ref=ReferenceFrames(role,seed,"M")
            data=PointFrames(role,seed,"M")
            assert [r["sample_id"] for r in ref.rows]==[r["sample_id"] for r in data.rows]
            for key in ("rgb","history_logits","has_history"):
                assert torch.equal(ref.inputs[key],data.inputs[key])
            assert np.array_equal(ref.labels,data.labels)
            vals={}
            for key,cls,input_frames,weightpath,epoch,sha in (
                ("reference",ReferenceNet,ref,BASE/old[seed]["file"],item["reference_epoch"],item["reference_sha256"]),
                ("vehicle",PointNet,data,HERE/item["file"],item["epoch"],item["sha256"])):
                model=cls("M",seed)
                assert digest(weightpath)==sha
                st=torch.load(weightpath,map_location="cpu",weights_only=True)
                assert st["epoch"]==epoch and st["seed"]==seed
                model.load_state_dict(st["model"],strict=True)
                result,pred=capture(model,input_frames,weights,role=="test" and seed==2411)
                if key=="reference":
                    recorded=frozen[role,seed]
                    assert result["confusion"]==recorded["confusion"] and recorded["weight_sha256"]==sha
                    assert abs(result["loss"]-recorded["loss"])<1e-5
                elif role=="validation":
                    best=read(run_dir("M",seed)/"history.json")["epochs"][epoch-1]["validation"]
                    assert result["confusion"]==best["confusion"] and abs(result["loss"]-best["loss"])<1e-5
                scores.append(dict(role=role,encoder=key,seed=seed,epoch=epoch,weight_sha256=sha,**result))
                vals[key]=100*np.asarray([result["miou"],*result["iou"]])
                if pred is not None:maps[key]=pred
                del model,st
            if role=="test" and seed==2411:
                maps["sample_id"]=np.asarray([r["sample_id"] for r in data.rows])
                with np.load(BASE/"北区预测_2411.npz") as previous:
                    np.testing.assert_array_equal(maps["sample_id"],previous["sample_id"])
                    np.testing.assert_array_equal(maps["reference"],previous["M"])
            diff=vals["vehicle"]-vals["reference"]
            before.append(vals["reference"]);now.append(vals["vehicle"])
            row={"区域":"南区验证" if role=="validation" else "北区测试","种子":seed,
                 "原编码器选中轮":item["reference_epoch"],"新编码器选中轮":item["epoch"]}
            for j,name in enumerate(METRICS):
                row["原"+name+"(%)"]=vals["reference"][j];row["新"+name+"(%)"]=vals["vehicle"][j]
                row[name+"变化(百分点)"]=diff[j]
            tables.append(row)
            print(role,seed,dict(zip(METRICS,diff.tolist())),flush=True)
            del data,ref
            torch.cuda.empty_cache()
        before=np.stack(before);now=np.stack(now);diff=now-before
        summary[role]=dict(reference=before.mean(0).tolist(),vehicle=now.mean(0).tolist(),
                           paired_mean=diff.mean(0).tolist(),pairs=diff.tolist(),
                           paired_min=diff.min(0).tolist(),paired_max=diff.max(0).tolist())
    save(HERE/"整图评分.json",dict(runs=scores,classes=CLASSES,seal_sha256=digest(HERE/"评测权重锁定.json"),
        reference_scores_sha256=digest(scores_file),north_labels_sha256=base_scores["north_labels_sha256"]))
    save(HERE/"同种子配对结果.json",dict(metric_order=METRICS,seeds=SEEDS,regions=summary,
        scores_sha256=digest(HERE/"整图评分.json")))
    write_csv(HERE/"同种子逐类变化.csv",list(tables[0]),tables)
    tmp=HERE/"北区预测_2411.part.npz"
    np.savez_compressed(tmp,**maps)
    tmp.replace(HERE/"北区预测_2411.npz")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seal",action="store_true")
    if parser.parse_args().seal:seal()
    else:scoring()
