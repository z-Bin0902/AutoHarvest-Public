"""Paired end-to-end fit of the surface heads with the frozen southern diagnostic protocol."""
from collections import deque
import csv
import math

import numpy as np
import torch
from torch.nn import functional as F

from layer_models import (ARMS, HERE, OLD_NORM, OUT, SEEDS, inputs, logits, models_for_seed, normalized,
                          seals, validity)
from fit_probe import TrainingData as OriginalData, journal, write_state
from probe import PLAN, digest, interpolation_lut, read, role_inputs, save
from live import update


class TrainingData(OriginalData):
    def __init__(self, manifest):
        records, masks = role_inputs("train")
        self.grids = torch.empty((len(records)*1369,384),dtype=torch.float32,device="cuda")
        self.lut,self.mix = interpolation_lut()
        flat_list, old_list, new_list, label_list, sizes = [],[],[],[],[]
        count = np.zeros(5,"i8")
        sums,squares = np.zeros(5,"f8"),np.zeros(5,"f8")
        class_count = np.zeros(4,"i8")
        for i,r in enumerate(records):
            flat, base, extra, grid = inputs(r["sample_id"],manifest,"train")
            self.grids[i*1369:(i+1)*1369].copy_(torch.from_numpy(np.array(grid.reshape(-1,384))))
            ok = validity(extra)
            m = np.where(ok, extra, 0.).astype("f8")
            count += ok.sum(0)
            sums += m.sum(0)
            squares += np.square(m).sum(0)
            y = masks[i].ravel()[flat]
            valid = y < 4
            sizes.append(int(valid.sum()))
            class_count += np.bincount(y[valid], minlength=4)
            flat_list.append(flat[valid])
            old_list.append(base[valid])
            new_list.append(extra[valid])
            label_list.append(y[valid])
        mean = sums/count
        scale = np.maximum(np.sqrt(np.maximum(0,squares/count-mean**2)),1e-5)
        self.norm = dict(mean=mean.tolist(),scale=scale.tolist(),valid_counts=count.tolist(),
                         class_counts=class_count.tolist(),train_frames=len(records))
        assert class_count.tolist() == OLD_NORM["class_counts"] and (count>0).all()
        save(OUT/"normalization.json", self.norm)
        for i in range(len(records)):
            old_list[i] = np.concatenate((old_list[i],normalized(new_list[i],self.norm)),axis=1)
        self.terrain = torch.from_numpy(np.concatenate(old_list)).cuda()
        self.flat = torch.from_numpy(np.concatenate(flat_list)).cuda()
        self.y = torch.from_numpy(np.concatenate(label_list)).cuda()
        self.offset = torch.from_numpy(np.r_[0,np.cumsum(sizes)[:-1]]).cuda()
        self.length = torch.tensor(sizes,dtype=torch.long,device="cuda")
        self.active = np.flatnonzero(sizes)
        assert len(self.active) == OLD_NORM["frames_with_valid_support"]
        self.class_weights = torch.tensor(OLD_NORM["class_weights"],dtype=torch.float32,device="cuda")


def train_seed(seed, data, signature):
    run = OUT/"runs"/str(seed)
    run.mkdir(parents=True,exist_ok=True)
    if (run/"complete.json").is_file():
        done = read(run/"complete.json")
        assert done["inputs"] == signature
        for arm in ARMS:
            assert done["weights"][arm] == digest(run/(arm+".pt"))
        return
    with (HERE/"runs"/str(seed)/"steps.csv").open() as f:
        old_log = {(int(r["epoch"]),int(r["batch"])):r for r in csv.DictReader(f)}
    models = models_for_seed(seed)
    opt = torch.optim.AdamW([p for m in models.values() for p in m.parameters()],lr=.001,weight_decay=.001)
    previous, max_diff = 0, 0.
    last = run/"last.pt"
    if last.is_file():
        state = torch.load(last,map_location="cuda",weights_only=False)
        assert state["inputs"] == signature
        for arm,m in models.items():
            m.load_state_dict(state["models"][arm])
        opt.load_state_dict(state["optimizer"])
        previous, max_diff = state["epoch"], state["max_diff"]
    sf,steps = journal(run/"steps.csv",["epoch","batch","locations","lr",*ARMS,"original_joint_loss"],previous)
    ef,epochs = journal(run/"epochs.csv",["epoch","frames","locations","lr",*ARMS],previous)
    recent, end = deque(maxlen=5), deque(maxlen=5)
    batches = math.ceil(len(data.active)/PLAN["batch_frames"])
    for epoch in range(previous+1,PLAN["epochs"]+1):
        order = np.random.default_rng(np.random.SeedSequence([seed,epoch])).permutation(data.active)
        rng = torch.Generator(device="cuda").manual_seed(100000*seed+epoch)
        totals, denom = np.zeros(len(ARMS)), 0.
        for batch,start in enumerate(range(0,len(order),PLAN["batch_frames"]),1):
            f = ((epoch-1)*batches+batch-1)/(PLAN["epochs"]*batches-1)
            lr = .0001 + .0009*(1+math.cos(math.pi*f))/2
            for group in opt.param_groups:
                group["lr"] = lr
            image, terrain, y = data.batch(order[start:start+PLAN["batch_frames"]],rng)
            losses = torch.stack([F.cross_entropy(out,y,weight=data.class_weights) for out in logits(models,image,terrain)])
            opt.zero_grad(set_to_none=True)
            losses.sum().backward()
            opt.step()
            values = losses.detach().cpu().numpy()
            assert np.isfinite(values).all()
            mass = data.class_weights[y].sum().item()
            totals += values*mass
            denom += mass
            ref = old_log[epoch,batch]
            assert int(ref["locations"]) == len(y) and float(ref["lr"]) == lr
            diff = abs(float(values[0])-float(ref["joint"]))
            max_diff = max(max_diff,diff)
            if epoch == 1 and batch == 1:
                assert diff < 1e-5
            steps.writerow(dict(epoch=epoch,batch=batch,locations=len(y),lr=lr,**dict(zip(ARMS,values)),
                                original_joint_loss=ref["joint"]))
            recent.append([epoch,batch,*[f"{x:.5f}" for x in values]])
            if batch in (1,14,28):
                update("训练中",seed,epoch,batch,recent,end)
        means = (totals/denom).tolist()
        epochs.writerow(dict(epoch=epoch,frames=len(order),locations=len(order)*PLAN["locations_per_frame"],lr=lr,
                             **dict(zip(ARMS,means))))
        end.append([epoch,"全轮",*[f"{x:.5f}" for x in means]])
        write_state(last,dict(inputs=signature,epoch=epoch,models={k:m.state_dict() for k,m in models.items()},
                              optimizer=opt.state_dict(),max_diff=max_diff))
        save(OUT/"progress.json",dict(stage="训练中",seed=seed,epoch=epoch,total_epochs=PLAN["epochs"],batches=batches))
        update("训练中",seed,epoch,batches,recent,end)
        if epoch == 1 or epoch%10 == 0:
            print(seed,epoch,means,"baseline loss max delta",max_diff,flush=True)
    sf.close()
    ef.close()
    weights={}
    for arm,m in models.items():
        path = run/(arm+".pt")
        write_state(path,dict(seed=seed,arm=arm,epoch=PLAN["epochs"],inputs=signature,model=m.state_dict()))
        weights[arm]=digest(path)
    old = torch.load(HERE/"runs"/str(seed)/"joint.pt",map_location="cpu",weights_only=False)["model"]
    current = models["mixed"].state_dict()
    wd = max((v-current[k].cpu()).abs().max().item() for k,v in old.items())
    save(run/"complete.json",dict(seed=seed,epoch=PLAN["epochs"],inputs=signature,weights=weights,
              original_max_abs_parameter_delta=wd,original_max_abs_logged_batch_loss_delta=max_diff))


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    signature=seals()
    update("正在装载训练集")
    data = TrainingData(read(OUT/"feature_manifest.json"))
    signature["normalization.json"] = digest(OUT/"normalization.json")
    for s in SEEDS:
        train_seed(s,data,signature)
    save(OUT/"weights_lock.json",dict(selection="fixed epoch 80 before southern scoring",inputs=signature,
            runs={str(s):read(OUT/"runs"/str(s)/"complete.json")["weights"] for s in SEEDS}))
    update("训练完成")
    save(OUT/"progress.json",dict(stage="权重已锁定",epochs=80,seeds=SEEDS))


if __name__ == "__main__":
    main()
