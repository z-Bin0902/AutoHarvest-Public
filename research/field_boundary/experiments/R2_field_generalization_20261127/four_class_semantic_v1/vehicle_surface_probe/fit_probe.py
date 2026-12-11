"""Fit all three paired diagnostic heads, using only the frozen training targets."""
import csv
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from camera import load_grid, sample_grid
from probe import (ARMS, COLS, HERE, PLAN, SEEDS, Probe, bind_inputs, digest, interpolate,
                   interpolation_lut, read, role_inputs, save, standardize, terrain_data, validity)


class TrainingData:
    def __init__(self):
        rows, targets = role_inputs("train")
        self.grids = torch.empty((len(rows)*37*37,384),dtype=torch.float32,device="cuda")
        self.lut, self.mix = interpolation_lut()
        flat_list, terrain_list, labels, sizes = [], [], [], []
        count = np.zeros(len(COLS), np.int64)
        sums = np.zeros(len(COLS), np.float64)
        squares = sums.copy()
        class_count = np.zeros(4, np.int64)
        for i,r in enumerate(rows):
            sid = r["sample_id"]
            grid = load_grid(sid)
            self.grids[i*1369:(i+1)*1369].copy_(torch.from_numpy(np.array(grid.reshape(-1,384))))
            flat, val = terrain_data(HERE/"terrain_cache"/(sid+".npz"))
            ok = validity(val)
            m = np.where(ok,val,0.).astype(np.float64)
            count += ok.sum(0)
            sums += m.sum(0)
            squares += np.square(m).sum(0)
            y = targets[i].ravel()[flat]
            keep = y < 4
            class_count += np.bincount(y[keep],minlength=4)
            sizes.append(int(keep.sum()))
            flat_list.append(flat[keep])
            terrain_list.append(val[keep])
            labels.append(y[keep])
            if i == 0:
                sample = flat[::137].astype(np.int64)
                samples_gpu = torch.from_numpy(sample).cuda()
                ours = interpolate(self.grids,self.lut[samples_gpu],self.mix[samples_gpu]).cpu().numpy()
                np.testing.assert_allclose(ours,sample_grid(grid,sample),rtol=1e-5,atol=8e-6)
        active = np.flatnonzero(sizes)
        assert np.all(count>0) and np.all(class_count>0)
        mean = sums/count
        scale = np.maximum(np.sqrt(np.maximum(0,squares/count-mean*mean)),1.e-5)
        class_weights = 1/np.sqrt(class_count)
        class_weights /= class_weights.mean()
        self.norm = {"columns":COLS,"mean":mean.tolist(),"scale":scale.tolist(),"feature_valid_counts":count.tolist(),
                     "class_counts":class_count.tolist(),"class_weights":class_weights.tolist(),"train_frames":len(rows),
                     "frames_with_valid_support":len(active),"supportless_frames":[rows[i]["sample_id"] for i in range(len(rows)) if sizes[i]==0]}
        save(HERE/"training_normalization.json",self.norm)
        for i in range(len(terrain_list)):
            terrain_list[i] = standardize(terrain_list[i],self.norm)
        self.terrain = torch.from_numpy(np.concatenate(terrain_list)).cuda()
        self.flat = torch.from_numpy(np.concatenate(flat_list)).cuda()
        self.y = torch.from_numpy(np.concatenate(labels)).cuda()
        self.offset = torch.from_numpy(np.r_[0,np.cumsum(sizes)[:-1]]).cuda()
        self.length = torch.tensor(sizes,dtype=torch.long,device="cuda")
        self.active = active
        self.class_weights = torch.tensor(class_weights,dtype=torch.float32,device="cuda")
        print("training data",len(rows),len(active),class_count.tolist(),flush=True)

    def batch(self, ordered_frames, rng):
        frames = torch.from_numpy(ordered_frames).cuda()
        u = torch.rand((len(frames),PLAN["locations_per_frame"]),generator=rng, device="cuda")
        ix = self.offset[frames,None] + (u*self.length[frames,None]).long()
        flat = self.flat[ix].long()
        tokens = self.lut[flat] + (1369*frames)[:,None,None]
        camera = interpolate(self.grids,tokens.flatten(0,1),self.mix[flat].flatten(0,1))
        return camera,self.terrain[ix.flatten()],self.y[ix.flatten()].long()


def write_state(path, state):
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(state,tmp)
    tmp.replace(path)


def journal(path, fields, epoch):
    # On a retry an interrupted epoch may have left extra rows.
    if path.exists():
        with path.open() as src:
            kept = [r for r in csv.DictReader(src) if int(r["epoch"])<=epoch]
        tmp = path.with_suffix(".trim.csv")
        with tmp.open("w") as dst:
            writer = csv.DictWriter(dst,fieldnames=fields)
            writer.writeheader(); writer.writerows(kept)
        tmp.replace(path)
    new = not path.is_file()
    f = path.open("a",buffering=1)
    w = csv.DictWriter(f,fieldnames=fields)
    if new:
        w.writeheader()
    return f,w


def train_seed(seed, data, signature):
    run = HERE/"runs"/str(seed)
    run.mkdir(parents=True,exist_ok=True)
    done = run/"complete.json"
    if done.exists():
        receipt = read(done)
        assert receipt["inputs"] == signature
        for arm in ARMS:
            assert digest(run/(arm+".pt"))==receipt["weights"][arm]
        return
    models = {}
    for arm in ARMS:
        torch.manual_seed(seed)
        models[arm] = Probe(arm).cuda()
    params = [p for m in models.values() for p in m.parameters()]
    optimizer = torch.optim.AdamW(params,lr=.001,weight_decay=.001)
    path = run/"last.pt"
    previous = 0
    if path.is_file():
        state = torch.load(path,map_location="cuda",weights_only=False)
        assert state["inputs"]==signature
        for arm in ARMS:
            models[arm].load_state_dict(state["models"][arm])
        optimizer.load_state_dict(state["optimizer"])
        previous = state["epoch"]
    fields = ["epoch","batch","locations","lr",*ARMS]
    step_file,step_writer = journal(run/"steps.csv",fields,previous)
    epoch_file,epoch_writer = journal(run/"epochs.csv",["epoch","frames","locations","lr",*ARMS],previous)
    for epoch in range(previous+1,PLAN["epochs"]+1):
        order = np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(data.active)
        rng = torch.Generator(device="cuda").manual_seed(100000*seed+epoch)
        batches = math.ceil(len(order)/PLAN["batch_frames"])
        total = np.zeros(len(ARMS))
        weight_total = 0.
        for batch, start in enumerate(range(0,len(order),PLAN["batch_frames"]),1):
            progress = ((epoch-1)*batches+batch-1)/(PLAN["epochs"]*batches-1)
            lr = .0001+.0009*(1+math.cos(math.pi*progress))/2
            for g in optimizer.param_groups:
                g["lr"]=lr
            image,terrain,target = data.batch(order[start:start+PLAN["batch_frames"]],rng)
            losses = torch.stack([F.cross_entropy(m(image,terrain),target,weight=data.class_weights) for m in models.values()])
            optimizer.zero_grad(set_to_none=True)
            losses.sum().backward()
            optimizer.step()
            values=losses.detach().cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite training loss")
            mass=data.class_weights[target].sum().item()
            total += values*mass
            weight_total += mass
            step_writer.writerow(dict(epoch=epoch,batch=batch,locations=len(target),lr=lr,**dict(zip(ARMS,values))))
        epoch_writer.writerow(dict(epoch=epoch,frames=len(order),locations=len(order)*PLAN["locations_per_frame"],lr=lr,
                                   **dict(zip(ARMS,(total/weight_total).tolist()))))
        write_state(path,dict(epoch=epoch,inputs=signature,models={k:m.state_dict() for k,m in models.items()},optimizer=optimizer.state_dict()))
        save(HERE/"progress.json",dict(stage="training",seed=seed,epoch=epoch,epochs=PLAN["epochs"],
                                      steps_per_epoch=batches,run=str(run.relative_to(HERE))))
        if epoch in (1,PLAN["epochs"]) or epoch%10==0:
            print("seed",seed,"epoch",epoch,"loss",np.round(total/weight_total,4),flush=True)
    step_file.close()
    epoch_file.close()
    weights = {}
    for arm, model in models.items():
        path = run/(arm+".pt")
        write_state(path,dict(arm=arm,seed=seed,epoch=PLAN["epochs"],model=model.state_dict(),inputs=signature))
        weights[arm]=digest(path)
    save(done,dict(seed=seed,epochs=PLAN["epochs"],weights=weights,inputs=signature))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark=False
    while not all((HERE/name).is_file() for name in ("terrain_audit.json","camera_audit.json")):
        time.sleep(4)
    save(HERE/"progress.json",dict(stage="loading_training_data"))
    signature = bind_inputs()
    data = TrainingData()
    signature["training_normalization.json"] = digest(HERE/"training_normalization.json")
    for seed in SEEDS:
        train_seed(seed,data,signature)
    save(HERE/"weights_lock.json",dict(selection="fixed epoch 80; no southern scoring for selection",
        inputs=signature, runs={str(s):read(HERE/"runs"/str(s)/"complete.json")["weights"] for s in SEEDS}))
    save(HERE/"progress.json",dict(stage="weights_locked",seeds=SEEDS,epochs=PLAN["epochs"]))
