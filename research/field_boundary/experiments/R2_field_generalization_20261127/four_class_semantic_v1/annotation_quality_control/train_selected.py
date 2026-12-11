"""Use a positive frame/label whitelist. Pair with the archived 1361-frame coarse heads."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE=Path(__file__).resolve().parent
DS=HERE.parent
SURFACE=DS/"vehicle_surface_probe"
PILOT=SURFACE/"area_subtypes80"
sys.path.insert(0,str(PILOT))
from train import Head, Inputs, file_signatures
from probe import digest, read, save, interpolation_lut, role_inputs, standardize, terrain_data
from camera import load_grid
from fit_probe import journal, write_state

SEEDS=(2411,7351,9817)
MODES=("keep","screened")
ARMS=("camera","joint")
LOSSES=[m+"_"+a for m in MODES for a in ARMS]

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

class SelectedInputs:
    features=Inputs.features
    batch=Inputs.batch
    def __init__(self):
        plans=rows(HERE/"当前训练清单.jsonl")
        quarantined=rows(HERE/"待重标排除清单.jsonl")
        self.ids=[r["id"] for r in plans]
        assert len(plans)==len(set(self.ids))==1334
        assert not set(self.ids).intersection(r["id"] for r in quarantined)
        old,targets=role_inputs("train")
        assert [r["sample_id"] for r in old]==self.ids[:-1] and self.ids[-1]=="S21"
        self.n_old=len(old)
        self.norm=read(SURFACE/"training_normalization.json")
        self.weights=torch.tensor(self.norm["class_weights"],dtype=torch.float32,device="cuda")
        self.lookup,self.mix=interpolation_lut()
        self.grids=torch.empty((len(plans)*1369,384),device="cuda")
        self.tables={}
        nums={m:[] for m in MODES}
        bank={m:{k:[] for k in ("loc","geo","y")} for m in MODES}
        supplement=next(r for r in read(PILOT/"new_sensor_manifest.json") if r["id"]=="S21")
        support=[]
        for i,row in enumerate(plans):
            sid=row["id"]
            if i<self.n_old:
                grid=load_grid(sid)
                flat,geo=terrain_data(SURFACE/"terrain_cache"/(sid+".npz"))
                base=targets[i]
            else:
                path=PILOT/"sensor_cache/samples"/sid
                for key,name in [("grid_sha256","grid.npy"),("terrain_sha256","terrain.npz")]:
                    assert digest(path/name)==supplement[key]
                grid=np.load(path/"grid.npy",mmap_mode="r")
                flat,geo=terrain_data(path/"terrain.npz")
                with np.load(PILOT/"labels"/(sid+".npz")) as z: base=z["parent"].copy()
            with Image.open(HERE/row["target"]) as im: cleaned=np.array(im)
            import hashlib
            assert hashlib.sha256(base.tobytes()).hexdigest()==row["baseline_target_sha"]
            assert hashlib.sha256(cleaned.tobytes()).hexdigest()==row["screened_target_sha"]
            assert np.all((base==cleaned)|(cleaned==255))
            self.grids[i*1369:(i+1)*1369].copy_(torch.from_numpy(np.array(grid.reshape(-1,384))))
            scaled=standardize(geo,self.norm)
            report={"id":sid,"number":i+1}
            for m,mask in zip(MODES,(base,cleaned)):
                y=mask.ravel()[flat];keep=y<4
                nums[m].append(int(keep.sum()))
                assert nums[m][-1]>0
                report[m]=np.bincount(y[keep],minlength=4).tolist()
                for key,arr in (("loc",flat[keep]),("geo",scaled[keep]),("y",y[keep])):
                    bank[m][key].append(arr)
            support.append(report)
        for m in MODES:
            table={k:torch.from_numpy(np.concatenate(v)).cuda() for k,v in bank.pop(m).items()}
            table["offset"]=torch.tensor(np.r_[0,np.cumsum(nums[m])[:-1]],device="cuda")
            table["length"]=torch.tensor(nums[m],dtype=torch.long,device="cuda")
            self.tables[m]=table
        save(HERE/"实际可采样位置.json",support)
    def with_mode(self,mode):
        for key,tensor in self.tables[mode].items():
            setattr(self,key,tensor)
        return self

def run_seed(data,seed,sig):
    path=HERE/"runs"/str(seed);path.mkdir(exist_ok=True,parents=True)
    if (path/"complete.json").exists():
        record=read(path/"complete.json")
        assert record["inputs"]==sig and all(digest(path/(k+".pt"))==h for k,h in record["weights"].items())
        return record
    models={}
    for name in LOSSES:
        torch.manual_seed(seed)
        models[name]=Head(name.split("_")[-1],False).cuda()
    opt=torch.optim.AdamW([p for m in models.values() for p in m.parameters()],lr=.001,weight_decay=.001)
    last=0
    ck=path/"last.pt"
    if ck.exists():
        state=torch.load(ck,map_location="cuda",weights_only=False)
        assert state["inputs"]==sig
        for k,m in models.items():m.load_state_dict(state["models"][k])
        opt.load_state_dict(state["optimizer"]);last=state["epoch"]
    common=["epoch","frames","positions","lr"]+LOSSES
    stepfile,steps=journal(path/"steps.csv",["batch"]+common,last)
    epochfile,epochs=journal(path/"epochs.csv",common,last)
    batches=math.ceil(data.n_old/32)
    for epoch in range(last+1,81):
        order=np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(data.n_old)
        # Match the archived S21 slot exactly; the 27 excluded supplement slots revert to their frozen frames.
        slots=np.random.default_rng(np.random.SeedSequence([101,seed,epoch])).choice(data.n_old,28,replace=False)
        order[slots[0]]=data.n_old
        assert len(set(order))==len(order)==1333 and sum(order==1333)==1
        g=torch.Generator(device="cuda").manual_seed(100000*seed+epoch)
        sums={k:0. for k in LOSSES};mass=sums.copy()
        for b,j in enumerate(range(0,len(order),32),1):
            idx=order[j:j+32]
            prog=((epoch-1)*batches+b-1)/(80*batches-1)
            lr=.0001+.0009*(1+math.cos(math.pi*prog))/2
            for group in opt.param_groups:group["lr"]=lr
            u=torch.rand((len(idx),128),generator=g,device="cuda")
            losses={};weights={}
            for mode in MODES:
                ca,ge,y=data.with_mode(mode).batch(idx,u)
                w=data.weights[y].sum().item()
                for arm in ARMS:
                    name=mode+"_"+arm
                    losses[name]=F.cross_entropy(models[name](ca,ge),y,weight=data.weights)
                    weights[name]=w
            opt.zero_grad(set_to_none=True);torch.stack(list(losses.values())).sum().backward();opt.step()
            values=dict(zip(losses,torch.stack(list(losses.values())).detach().cpu().tolist()))
            assert all(math.isfinite(v) for v in values.values())
            for k,v in values.items():
                sums[k]+=v*weights[k];mass[k]+=weights[k]
            steps.writerow(dict(batch=b,epoch=epoch,frames=len(idx),positions=u.numel(),lr=lr,**values))
        epochs.writerow(dict(epoch=epoch,frames=len(order),positions=len(order)*128,lr=lr,**{k:sums[k]/mass[k] for k in LOSSES}))
        write_state(ck,dict(inputs=sig,epoch=epoch,models={k:m.state_dict() for k,m in models.items()},optimizer=opt.state_dict()))
        save(HERE/"训练进度.json",dict(seed=seed,epoch=epoch,epochs=80,excluded_frames_accessed=0))
        if epoch==1 or epoch%10==0: print(seed,epoch,flush=True)
    stepfile.close();epochfile.close()
    weights={}
    for k,m in models.items():
        write_state(path/(k+".pt"),dict(name=k,seed=seed,epoch=80,model=m.state_dict(),inputs=sig))
        weights[k]=digest(path/(k+".pt"))
    rec=dict(inputs=sig,epochs=80,steps=batches*80,positions=80*len(order)*128,weights=weights)
    save(path/"complete.json",rec)
    return rec

if __name__=="__main__":
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
    archive=read(PILOT/"weights_lock.json")
    assert archive["inputs"]==file_signatures()
    protocol=read(HERE/"时序核验.json")
    assert protocol["train_manifest_sha256"]==digest(HERE/"当前训练清单.jsonl")
    assert protocol["quarantine_sha256"]==digest(HERE/"待重标排除清单.jsonl")
    sig={p:digest(HERE/p) for p in ["train_selected.py","audit_pairs.py","当前训练清单.jsonl","待重标排除清单.jsonl","时序核验.json"]}
    sig["archived_lock"]=digest(PILOT/"weights_lock.json")
    save(HERE/"训练进度.json",dict(stage="载入清单内的特征与标注",seeds=SEEDS))
    data=SelectedInputs()
    records={str(seed):run_seed(data,seed,sig) for seed in SEEDS}
    save(HERE/"权重锁定.json",dict(selection="对齐补样历史对照，固定第80轮，评分前锁定",inputs=sig,runs=records))
