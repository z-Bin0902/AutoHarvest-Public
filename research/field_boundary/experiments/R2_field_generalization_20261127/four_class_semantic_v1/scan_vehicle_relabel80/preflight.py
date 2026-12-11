"""Validate labels, raw supplemented LiDAR, camera cache, and geometry at the actual model input."""
import gc
import hashlib
import json
from pathlib import Path
import sqlite3
import numpy as np
import torch
from fusion_data import ARMS,Frames,P,epoch_draws
from fusion_network import FusionNet
from paths import HERE,CLEAN,DS,SEEDS,digest,frame,jobs,pixel_sha,read,save
from geometry import COLUMNS,I
from audit_inputs import verify_archive
from train_semantic import weighted_sum

def main():
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    label=read(HERE/"返标核验.json");ge=read(HERE/"几何输入核验.json");archive=verify_archive()
    orig=read(DS/"encoder_middle_fusion80/input_proof.json")
    for k,value in archive.items():assert json.loads(json.dumps(value))==orig[k]
    rr=jobs()["train"]
    for row in rr[-28:]:
        meta=read(frame(row)/"record.json");ref=meta["source"]["lidar"]
        with sqlite3.connect(Path(ref["db"]).as_uri()+"?mode=ro&immutable=1",uri=True) as db:
            record=db.execute("SELECT t.name,m.timestamp,m.data FROM messages m JOIN topics t ON m.topic_id=t.id WHERE m.id=?",(ref["id"],)).fetchone()
        assert record[1]==ref["receipt_ns"] and hashlib.sha256(record[2]).hexdigest()==ref["cdr_sha256"]
    sampled={}; actual={}
    for role,ids in (("train",[0,646,647,1333,1334,1352,1360]),("validation",[0,124,369])):
        reference=None
        for arm in ARMS:
            frames=Frames(role,2411,arm,preflight=True)
            data=frames.batch(np.asarray(ids));net=FusionNet(arm,2411).cuda().eval()
            tap=[]
            handle=net.radar[0].register_forward_pre_hook(lambda m,a:tap.append(a[0].detach().half().cpu().numpy()))
            with torch.inference_mode(), torch.autocast('cuda',dtype=torch.float16):result=net(data)
            handle.remove()
            assert torch.isfinite(result).all() and result.shape==(len(ids),4,320,416)
            for j,i in enumerate(ids):
                geom=tap[0][j];ref=ge["splits"][role]["rows"][i]
                assert pixel_sha(geom)==ref["tensors_sha256"]
                m,l,h=[geom[I[k]]>0 for k in ("measured","local_valid","history_valid")]
                assert np.all((m.astype(int)+l+h)<=1)
                assert not geom[:,[0,-1]].any()
                for mask,keys in ((l,("local_depth","local_support")),(h,("history_depth","history_support","history_age"))):
                    for k in keys:
                        assert (geom[I[k]][~mask]==0).all() and (geom[I[k]][mask]>0).all()
                    assert (geom[I[keys[0]]][mask]<=1).all()
                if arm=="F":
                    sampled[ref["sample_id"]]=dict(working_measured=int(m.sum()),actual_local=int(l.sum()),actual_historical=int(h.sum()))
            fingerprint={k:pixel_sha(t.detach().cpu().numpy()) for k,t in data.items()}
            if reference is None:reference=fingerprint
            else:assert fingerprint==reference
            actual[role+arm]=dict(batch=fingerprint,radar_input=pixel_sha(tap[0]))
            del net,tap,result,data,frames;gc.collect();torch.cuda.empty_cache()
    mask=np.load(HERE/"targets.npy",mmap_mode="r")[[646,647,1334,1350,1360]].copy()
    target=torch.from_numpy(mask).long();logit=torch.zeros((len(mask),4,320,416),requires_grad=True)
    weighted_sum(logit,target,torch.tensor(P["objective"]["class_weights"])).backward()
    grads=logit.grad.abs().sum(1);assert (grads[target==255]==0).all() and (grads[target<4]>0).all()
    visits={}
    for seed in SEEDS:
        for epoch in range(1,81):
            order,aug=epoch_draws(seed,epoch,1361,P)
            assert np.array_equal(np.sort(order),np.arange(1361)) and aug.shape==(1361,2)
        visits[str(seed)]=80
    save(HERE/"训练输入核验.json",dict(geometry=digest(HERE/"几何输入核验.json"),labels=digest(HERE/"返标核验.json"),
           camera_add=digest(HERE/"补样相机核验.json"),archived_cameras=digest(DS/"encoder_middle_fusion80/input_proof.json"),
           arrays={k:v["array_sha256"] for k,v in ge["splits"].items()},hooks=actual,samples=sampled,
           acquired_lidar_messages=28,visits_per_frame=visits,ignored_pixels_checked=int((target==255).sum()),
           ignored_gradient_max=0,train=1361,validation=370,test=160,updates_per_epoch=171))
    print("两种网络真实入口张量逐字节一致，返标、补点、忽略掩膜与采样已核验。",flush=True)
if __name__=="__main__":main()

