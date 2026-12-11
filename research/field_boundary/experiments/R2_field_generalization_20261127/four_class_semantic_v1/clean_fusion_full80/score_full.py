"""Select all six checkpoints using south only, then replay both vintages on one north loader."""
import csv
import fcntl
import math
from pathlib import Path

import numpy as np
import torch

from clean_data import OUT,DS,QC,OLD,P,ARMS,SEEDS,CleanFrames,arr_hash,digest,epoch_draws,read,run_dir,save_json,signature
from models import FusionNet
from train_semantic import evaluate,metric,weighted_sum
from config import utc,write_csv

NAMES={"F":"前融合","M":"中融合"}
CLASSES=["未收割作物","道路","已收区","不可通行区"]
STATS=["mIoU",*CLASSES]

def verify_log(arm,seed):
    folder=run_dir(arm,seed)
    done=read(folder/"complete.json")
    assert (done["method"],done["seed"],done["epochs"],done["updates"],done["train_frames"])==(arm,seed,80,13360,1334)
    assert done["signature"]==signature(arm,seed)
    history=read(folder/"history.json")["epochs"]
    assert [r["epoch"] for r in history]==list(range(1,81))
    old_h=read(OLD/"runs"/arm/f"seed_{seed}"/"history.json")["epochs"]
    from train_semantic import epoch_draws as archived_draws
    with (folder/"steps.csv").open() as stream:
        it=csv.DictReader(stream)
        for h,prev in zip(history,old_h):
            epoch=h["epoch"];order,aug=epoch_draws(seed,epoch,1334,P)
            old_order,old_aug=archived_draws(seed,epoch,1333,P)
            assert prev["order_sha256"]==arr_hash(old_order) and prev["augmentation_sha256"]==arr_hash(old_aug)
            assert h["order_sha256"]==arr_hash(order) and h["augmentation_sha256"]==arr_hash(aug)
            assert np.array_equal(aug[:-1],old_aug) and (order[:-1]!=old_order).sum()<=1
            assert h["train_frames"]==1334 and h["validation"]["frames"]==370
            iou,miou=metric(np.asarray(h["validation"]["confusion"]))
            assert (iou,miou)==(h["validation"]["iou"],h["validation"]["miou"])
            for b in range(1,168):
                row=next(it)
                assert tuple(int(row[k]) for k in ("epoch","batch","update","frames_in_batch","frames_this_epoch"))==(
                    epoch,b,(epoch-1)*167+b,min(8,1334-8*(b-1)),min(1334,8*b))
                assert math.isfinite(float(row["batch_loss"]))
        assert next(it,None) is None
    with (folder/"epochs.csv").open() as stream:
        log=list(csv.DictReader(stream))
        assert len(log)==80 and [int(r["epoch"]) for r in log]==list(range(1,81))
    best=max(history,key=lambda r:r["validation"]["miou"])
    assert (best["epoch"],best["validation"]["miou"])==(done["best_epoch"],done["best_miou"])
    model_file=folder/"best_validation.pt"
    assert digest(model_file)==done["best_sha256"] and digest(folder/"final_weights.pt")==done["final_sha256"]
    state=torch.load(model_file,map_location="cpu",weights_only=True)
    assert (state["epoch"],state["seed"],state["miou"],state["signature"])==(best["epoch"],seed,done["best_miou"],done["signature"])
    changes=read(folder/"整网首轮参数核验.json")
    assert set(changes)=={"图像编码器","解码器","雷达分支","前帧概率门"}
    assert sum(k["parameters"] for k in changes.values())==done["parameters"]==done["trainable_parameters"]
    assert all(k["changed"]>0 for k in changes.values())
    return dict(arm=arm,seed=seed,epoch=best["epoch"],south_miou=done["best_miou"],file=str(model_file.relative_to(OUT)),
                sha256=done["best_sha256"],steps_sha256=digest(folder/"steps.csv"),epochs_sha256=digest(folder/"epochs.csv"),
                parameter_counts=changes),best["validation"],done

def freeze():
    oldseal=read(OLD/"评测权重锁定.json")
    assert digest(OLD/"评测权重锁定.json")==read(OLD/"评分完成.json")["seal_sha256"]
    archive={(r["arm"],r["seed"]):r for r in oldseal["models"]}
    entries=[];south={}
    for s in SEEDS:
        for a in ARMS:
            entry,val,done=verify_log(a,s)
            entries.append(entry);south[(a,s)]=val
            other=archive[(a,s)];oldfolder=(OLD/other["file"]).parent
            d=read(oldfolder/"complete.json")
            assert digest(OLD/other["file"])==other["sha256"]==d["best_sha256"]
            assert d["signature"]==done["signature"]["original"] and all(d[k]==done[k] for k in (
                "parameters","trainable_parameters","initial_common","initial_gate"))
        assert tuple(south[(a,s)]["frames"] for a in ARMS)==(370,370)
    payload=dict(models=entries,training_proof_sha256=digest(OUT/"训练输入核验.json"),
                 original_seal_sha256=digest(OLD/"评测权重锁定.json"),
                 scoring_code_sha256=digest(Path(__file__)),criterion="全80轮未取整南区整图mIoU最高，并列取最早")
    seal=OUT/"评测权重锁定.json"
    if seal.exists():
        assert read(seal)==payload
    else:save_json(seal,payload)
    return {(e["arm"],e["seed"]):e for e in entries},south,archive

@torch.inference_mode()
def score_model(folder,entry,frames,weights,remember=False):
    p=folder/entry["file"];assert digest(p)==entry["sha256"]
    state=torch.load(p,map_location="cpu",weights_only=True)
    net=FusionNet(entry["arm"],entry["seed"])
    net.load_state_dict(state["model"]);net.cuda().eval()
    batches=[]
    if remember:
        def capture(module,args,output):
            batches.append(output.argmax(1).to(torch.uint8).cpu().numpy())
        hook=net.register_forward_hook(capture)
    try: result=evaluate(net,frames,8,weights)
    finally:
        if remember:hook.remove()
    if remember:
        masks=np.concatenate(batches)
        assert masks.shape==(frames.size,320,416)
        cm=np.zeros((4,4),np.int64)
        for pred,target in zip(masks,frames.labels):
            ok=target<4
            cm+=np.bincount(4*target[ok]+pred[ok],minlength=16).reshape(4,4)
        assert cm.tolist()==result["confusion"]
    else:masks=None
    return result,masks

def gradient_check():
    y=np.load(OUT/"clean_train_targets.npy",mmap_mode="r")[[646,647,1333]]
    base=np.load(DS/"camera_history_current_lidar80/targets/train.npy",mmap_mode="r")[[646,647]]
    removed=torch.from_numpy((base<4)&(y[:2]==255))
    targets=torch.from_numpy(y.copy()).long()
    params=torch.zeros((len(y),4,320,416),requires_grad=True)
    weights=torch.tensor(P["objective"]["class_weights"],dtype=torch.float32)
    weighted_sum(params,targets,weights).backward()
    grads=params.grad.abs().sum(1)
    assert removed.any() and grads[:2][removed].max().item()==0 and grads[targets==255].max().item()==0
    assert (grads[targets<4]>0).all()
    return dict(frames=[647,648,1334],ignored_logit_grad_max=0,disputed_tested=int(removed.sum()),
                labeled_nonzero=int((grads>0).sum()),ignored_tested=int((targets==255).sum()))

def main():
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    new,south,old=freeze()
    north_file=DS/"camera_history_current_lidar80/targets/test.npy"
    assert digest(north_file)==read(OLD/"评分完成.json")["target_sha256"]
    archive_path=OLD/"分区混淆矩阵.json"
    assert digest(archive_path)==read(OLD/"评分完成.json")["files"][archive_path.name]
    archive={(r["role"],r["arm"],r["seed"]):r for r in read(archive_path)["runs"]}
    weights=torch.tensor(P["objective"]["class_weights"],dtype=torch.float32,device="cuda")
    result=[];predictions={};stats={}
    for role in ("validation","test"):
        for seed in SEEDS:
            # Both networks and both training versions consume the very same evaluation tensors.
            frames=CleanFrames(role,seed,"F")
            for arm in ARMS:
                for version,locking,folder in (("old",old,OLD),("clean",new,OUT)):
                    entry=locking[arm,seed]
                    score,masks=score_model(folder,entry,frames,weights,role=="test" and seed==2411)
                    if version=="old" or role=="validation":
                        ref=archive[role,arm,seed] if version=="old" else south[arm,seed]
                        assert score["confusion"]==ref["confusion"] and abs(score["loss"]-ref["loss"])<1e-5
                    cm=np.asarray(score["confusion"]);iou,miou=metric(cm)
                    assert (iou,miou)==(score["iou"],score["miou"])
                    assert np.array_equal(cm.sum(1),frames.counts.sum(0))
                    assert np.array_equal(cm,sum(np.array(m) for m in score["session_confusion"].values()))
                    result.append(dict(role=role,arm=arm,seed=seed,version=version,epoch=entry["epoch"],
                                       weight_sha256=entry["sha256"],**score))
                    stats[role,arm,seed,version]=np.asarray([miou,*iou])*100
                    if masks is not None:predictions[version+"_"+arm]=masks
            if role=="test" and seed==2411:
                predictions["sample_id"]=np.asarray([r["sample_id"] for r in frames.rows])
            del frames
        print(utc(),role,"replayed all 12 checkpoints",flush=True)
    assert set(predictions)=={"sample_id","old_F","old_M","clean_F","clean_M"}
    pred_path=OUT/"北区预测_2411.npz"
    tmp=pred_path.with_suffix(".tmp.npz");np.savez_compressed(tmp,**predictions);tmp.replace(pred_path)
    score_file=OUT/"南北整图评分.json"
    save_json(score_file,dict(runs=result,classes=CLASSES,seal_sha256=digest(OUT/"评测权重锁定.json"),
              north_labels_sha256=digest(north_file),north_valid_pixels_per_class=np.asarray(result[-1]["confusion"]).sum(1).tolist(),
              original_south_north_matrices_reproduced=12,gradient=gradient_check()))
    rows=[];summary={}
    for role in ("validation","test"):
        summary[role]={}
        for arm in ARMS:
            previous=np.array([stats[role,arm,s,"old"] for s in SEEDS])
            current=np.array([stats[role,arm,s,"clean"] for s in SEEDS])
            delta=current-previous
            summary[role][arm]=dict(previous=previous.mean(0).tolist(),current=current.mean(0).tolist(),
                paired_mean=delta.mean(0).tolist(),paired_min=delta.min(0).tolist(),paired_max=delta.max(0).tolist(),pairs=delta.tolist())
            for i,s in enumerate(SEEDS):
                rr=dict(区域="南区验证" if role=="validation" else "北区测试",方法=NAMES[arm],种子=s,
                        原选中轮=old[arm,s]["epoch"],本轮选中轮=new[arm,s]["epoch"])
                for j,col in enumerate(STATS):
                    rr["原"+col+"(%)"]=previous[i,j];rr["本轮"+col+"(%)"]=current[i,j];rr[col+"变化(百分点)"]=delta[i,j]
                rows.append(rr)
        fusion=[stats[role,"M",s,"clean"]-stats[role,"F",s,"clean"] for s in SEEDS]
        summary[role]["middle_minus_front"]=dict(mean=np.mean(fusion,0).tolist(),pairs=np.array(fusion).tolist())
    write_csv(OUT/"同种子逐类变化.csv",list(rows[0]),rows)
    save_json(OUT/"配对变化.json",dict(metrics=STATS,seeds=list(SEEDS),units="均值为百分比，差值为百分点",regions=summary,
              scores_sha256=digest(score_file)))
    print(utc(),"north new-old",[(NAMES[a],summary["test"][a]["paired_mean"]) for a in ARMS],flush=True)

if __name__=="__main__":
    with (OUT/".score.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
