"""Apply the review whitelist to the original full-resolution supervision and sensor loader."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
DS = OUT.parent
OLD = DS / "encoder_middle_fusion80"
QC = DS / "annotation_quality_control"
sys.path.insert(0, str(OLD))
from config import P, SEEDS, ARMS, arr_hash, digest, read, save_json, signature as original_signature
from input_data import FusionFrames
from train_semantic import epoch_draws as original_draws

def lines(path):
    return [json.loads(r) for r in path.read_text().splitlines()]

def run_dir(arm,seed):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError((arm,seed))
    return OUT/"runs"/arm/f"seed_{seed}"

def signature(arm,seed):
    return dict(original=original_signature(arm,seed),training_inputs=digest(OUT/"训练输入核验.json"),
                implementation={n:digest(OUT/n) for n in ("clean_data.py","prepare.py","fit_full.py")})

def epoch_draws(seed,epoch,size,protocol):
    assert size==1334
    old_order,old_aug=original_draws(seed,epoch,size-1,protocol)
    order=np.r_[old_order,size-1]
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,1334]))
    slot=rng.integers(size)
    order[-1],order[slot]=int(order[slot]),int(order[-1])
    aug=protocol["training"]["augmentation"]
    new_aug=([rng.uniform(*aug["contrast_range"]),rng.uniform(*aug["brightness_offset_range"])]
             if rng.random()<aug["probability"] else [1.,0.])
    assert np.array_equal(np.sort(order),np.arange(size))
    return order,np.concatenate([old_aug,np.asarray(new_aug,np.float32)[None]])

class CleanFrames(FusionFrames):
    def __init__(self,role,seed,arm):
        if role!="train":
            if role=="test":
                seal=read(OUT/"评测权重锁定.json")
                assert {(r["arm"],r["seed"]) for r in seal["models"]}=={(a,s) for a in ARMS for s in SEEDS}
            super().__init__(role,seed,arm)
            return
        proof=read(OUT/"训练输入核验.json")
        super().__init__(role,seed,arm,supervision=False)
        active=lines(QC/"当前训练清单.jsonl")
        assert digest(QC/"当前训练清单.jsonl")==proof["manifest"]
        assert [r["sample_id"] for r in self.rows]==[r["id"] for r in active[:-1]]
        extra=OUT/"S21_inputs.npz"
        assert digest(extra)==proof["S21"]["inputs_sha256"]
        with np.load(extra,allow_pickle=False) as f:
            for key,t in list(self.inputs.items()):
                name=f"history_logits_{seed}" if key=="history_logits" else key
                v=torch.from_numpy(f[name]).to(t.device)
                assert v.shape==(1,*t.shape[1:]) and v.dtype==t.dtype
                self.inputs[key]=torch.cat((t,v))
        self.rows=self.rows+[proof["S21"]["row"]]
        self.size=len(self.rows)
        assert self.size==1334 and [r["sample_id"] for r in self.rows]==[r["id"] for r in active]
        target=OUT/"clean_train_targets.npy"
        assert digest(target)==proof["targets_sha256"]
        self.labels=np.load(target,allow_pickle=False)
        assert self.labels.shape==(self.size,320,416) and self.labels.dtype==np.uint8
        self.counts=np.asarray([np.bincount(y.ravel(),minlength=256)[:4] for y in self.labels])
        assert self.counts.sum(0).tolist()==proof["valid_by_class"]
        self.class_mass=self.counts @ np.asarray(P["objective"]["class_weights"],np.float32).astype(np.float64)
        assert (self.class_mass>0).all()
        self.sem=torch.from_numpy(self.labels).cuda()
