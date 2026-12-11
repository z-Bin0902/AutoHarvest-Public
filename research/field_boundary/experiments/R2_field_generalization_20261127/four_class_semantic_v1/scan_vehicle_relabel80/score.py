"""Lock six southern selections and evaluate the frozen northern split once per model."""
import csv
import math
import numpy as np
import torch
from fusion_data import ARMS,Frames,P,epoch_draws,run_dir
from matched_network import FusionNet,signature
from paths import HERE,CLEAN,DS,SEEDS,NAMES,CLASSES,digest,pixel_sha,read,save
from train_semantic import evaluate,metric
from config import write_csv

STATS=["mIoU",*CLASSES]
def freeze():
    entries=[]; vals={}; paired={}
    for s in SEEDS:
        for a in ARMS:
            folder=run_dir(a,s);done=read(folder/"complete.json")
            assert (done["epochs"],done["updates"],done["train_frames"])==(80,13680,1361)
            assert done["signature"]==signature(a,s)
            history=read(folder/"history.json")["epochs"];assert [h["epoch"] for h in history]==list(range(1,81))
            with (folder/"steps.csv").open() as f:
                log=csv.DictReader(f)
                for h in history:
                    e=h["epoch"];o,aug=epoch_draws(s,e,1361,P)
                    k=(s,e);current=(pixel_sha(o),pixel_sha(aug))
                    assert current==(h["order_sha256"],h["augmentation_sha256"])
                    if k in paired:assert paired[k]==current
                    paired[k]=current
                    assert h["validation"]["frames"]==370 and h["train_frames"]==1361
                    assert metric(np.asarray(h["validation"]["confusion"]))==(h["validation"]["iou"],h["validation"]["miou"])
                    for b in range(1,172):
                        row=next(log)
                        assert [int(row[k]) for k in ("epoch","batch","update","frames_in_batch","frames_this_epoch")]==[e,b,(e-1)*171+b,min(8,1361-8*(b-1)),min(1361,8*b)]
                        assert math.isfinite(float(row["batch_loss"]))
                assert next(log,None) is None
            best=max(history,key=lambda h:h["validation"]["miou"])
            assert (best["epoch"],best["validation"]["miou"])==(done["best_epoch"],done["best_miou"])
            assert digest(folder/"best_validation.pt")==done["best_sha256"] and digest(folder/"final_weights.pt")==done["final_sha256"]
            changes=read(folder/"整网首轮参数核验.json")
            assert all(d["changed"] for d in changes.values()) and sum(d["parameters"] for d in changes.values())==done["trainable_parameters"]==done["parameters"]
            assert min(read(folder/"雷达逐通道梯度.json").values())>0
            entry=dict(arm=a,seed=s,epoch=best["epoch"],south_miou=done["best_miou"],file=str((folder/"best_validation.pt").relative_to(HERE)),
                       sha256=done["best_sha256"],steps_sha256=digest(folder/"steps.csv"),epochs_sha256=digest(folder/"epochs.csv"))
            entries.append(entry);vals[a,s]=best["validation"]
    payload=dict(models=entries,inputs_sha256=digest(HERE/"训练输入核验.json"),
                 criterion="80 轮南区 370 张未取整整图 mIoU 最高，并列取最早")
    f=HERE/"评测权重锁定.json"
    if f.exists():assert read(f)==payload
    else:save(f,payload)
    return {(r["arm"],r["seed"]):r for r in entries},vals

def main():
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    seal,south=freeze()
    archive=CLEAN/"南北整图评分.json"
    previous=read(archive)
    assert digest(archive)==read(CLEAN/"配对变化.json")["scores_sha256"]
    oldseal=read(CLEAN/"评测权重锁定.json")
    assert digest(CLEAN/"评测权重锁定.json")==previous["seal_sha256"]
    old={(r["arm"],r["seed"]):r for r in oldseal["models"]}
    for r in old.values():assert digest(CLEAN/r["file"])==r["sha256"]
    north=DS/"camera_history_current_lidar80/targets/test.npy";assert digest(north)==previous["north_labels_sha256"]
    oldscores={(r["role"],r["arm"],r["seed"]):r for r in previous["runs"] if r["version"]=="clean"}
    weights=torch.tensor(P["objective"]["class_weights"],device="cuda",dtype=torch.float32)
    scores=[]; tables=[]; values={};summ={};maps={}
    for role in ("validation","test"):
        summ[role]={}
        for seed in SEEDS:
            frames=Frames(role,seed,"F")
            for arm in ARMS:
                key=(role,arm,seed);entry=seal[arm,seed]
                st=torch.load(HERE/entry["file"],map_location="cpu",weights_only=True)
                assert st["epoch"]==entry["epoch"] and st["seed"]==seed and st["method"]==arm
                model=FusionNet(arm,seed);model.load_state_dict(st["model"]);model.cuda().eval(); batches=[]
                take=role=="test" and seed==2411
                if take:
                    hook=model.register_forward_hook(lambda m,ins,out:batches.append(out.argmax(1).byte().cpu().numpy()))
                try:out=evaluate(model,frames,8,weights)
                finally:
                    if take:hook.remove()
                if take:
                    pred=np.concatenate(batches);maps[arm]=pred
                    cm=sum(np.bincount(4*t[t<4]+v[t<4],minlength=16).reshape(4,4) for t,v in zip(frames.labels,pred))
                    assert out["confusion"]==cm.tolist()
                    maps["sample_id"]=np.asarray([r["sample_id"] for r in frames.rows])
                if role=="validation":
                    assert out["confusion"]==south[arm,seed]["confusion"] and abs(out["loss"]-south[arm,seed]["loss"])<1e-5
                prev=oldscores[key]
                assert prev["weight_sha256"]==old[arm,seed]["sha256"]
                assert np.array_equal(np.asarray(prev["confusion"]).sum(1),np.asarray(out["confusion"]).sum(1))
                scores.append(dict(role=role,arm=arm,seed=seed,epoch=entry["epoch"],weight_sha256=entry["sha256"],**out))
                now=np.array([out["miou"],*out["iou"]])*100; before=np.array([prev["miou"],*prev["iou"]])*100
                values[key]=(before,now)
                tab=dict(区域="南区验证" if role=="validation" else "北区测试",方法=NAMES[arm],种子=seed,
                         上轮选中轮=prev["epoch"],本轮选中轮=entry["epoch"])
                for k,name in enumerate(STATS):
                    tab["上轮"+name+"(%)"]=before[k];tab["本轮"+name+"(%)"]=now[k];tab[name+"变化(百分点)"]=now[k]-before[k]
                tables.append(tab)
                del model,st
            del frames;torch.cuda.empty_cache()
        for arm in ARMS:
            prev=np.stack([values[role,arm,s][0] for s in SEEDS]);now=np.stack([values[role,arm,s][1] for s in SEEDS])
            diff=now-prev
            summ[role][arm]=dict(previous=prev.mean(0).tolist(),current=now.mean(0).tolist(),
                    paired_mean=diff.mean(0).tolist(),pairs=diff.tolist(),paired_min=diff.min(0).tolist(),paired_max=diff.max(0).tolist())
        diff=np.stack([values[role,"M",s][1]-values[role,"F",s][1] for s in SEEDS])
        summ[role]["middle_minus_front"]=dict(mean=diff.mean(0).tolist(),pairs=diff.tolist())
    save(HERE/"南北整图评分.json",dict(runs=scores,classes=CLASSES,seal_sha256=digest(HERE/"评测权重锁定.json"),
         previous_scores_sha256=digest(archive),north_labels_sha256=digest(north)))
    save(HERE/"配对变化.json",dict(metrics=STATS,seeds=SEEDS,regions=summ,scores_sha256=digest(HERE/"南北整图评分.json")))
    write_csv(HERE/"同种子逐类变化.csv",list(tables[0]),tables)
    p=HERE/"北区预测_2411.npz";tmp=p.with_suffix(".part.npz");np.savez_compressed(tmp,**maps);tmp.replace(p)
    print("南北评分完成",summ["test"],flush=True)
if __name__=="__main__":main()

