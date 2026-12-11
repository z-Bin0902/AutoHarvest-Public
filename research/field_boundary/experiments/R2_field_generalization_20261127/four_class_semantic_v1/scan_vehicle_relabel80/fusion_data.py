"""Single camera, geometry and supervision loader used by both fusion placements."""
import copy
import sys
from itertools import chain
import numpy as np
import torch
from paths import HERE,DS,CLEAN,H,W,SEEDS,NAMES,digest,read,save
from geometry import COLUMNS
OLD=DS/"encoder_middle_fusion80"
sys.path.insert(0,str(OLD))
from config import P as ORIGINAL,signature as original_signature
from paired_model import PairedFrames
from train_semantic import epoch_draws as original_draws

P=copy.deepcopy(ORIGINAL);P["training"]["updates_per_epoch"]=171
ARMS=tuple(NAMES)
def run_dir(arm,seed):
    assert arm in ARMS and seed in SEEDS
    return HERE/"runs"/arm/f"seed_{seed}"
def signature(arm,seed):
    return dict(original=original_signature(arm,seed),inputs=digest(HERE/"训练输入核验.json"),
          implementation={p:digest(HERE/p) for p in ("paths.py","geometry.py","build_geometry.py","fusion_data.py",
                    "fusion_network.py","fit.py","prepare_labels.py","camera_add.py","preflight.py")})
def epoch_draws(seed,epoch,size,protocol):
    assert size==1361
    # Reproduce the accepted 1334-frame order and its exact photometric draws.
    sys.path.insert(0,str(CLEAN)) if str(CLEAN) not in sys.path else None
    from clean_data import epoch_draws as cleaned_draws
    old,old_aug=cleaned_draws(seed,epoch,1334,protocol)
    extra,extra_aug=original_draws(seed+117,epoch,size-1334,protocol)
    rng=np.random.default_rng(np.random.SeedSequence([seed,epoch,size]))
    add=np.zeros(size,bool);add[rng.choice(size,len(extra),replace=False)]=True
    order=np.empty(size,dtype=old.dtype);order[~add]=old;order[add]=1334+extra
    return order,np.concatenate([old_aug,extra_aug])

class Frames(PairedFrames):
    def __init__(self,role,seed,arm,preflight=False):
        assert role in ("train","validation","test") and seed in SEEDS and arm in ARMS
        if role=="test":
            seal=read(HERE/"评测权重锁定.json")
            assert {(e["arm"],e["seed"]) for e in seal["models"]}=={(a,s) for a in ARMS for s in SEEDS}
        super().__init__(role,seed,"A",supervision=False)
        if role=="train":
            extra=read(HERE/"补样相机核验.json")
            assert digest(HERE/"extra_camera.npz")==extra["archive_sha256"]
            with np.load(HERE/"extra_camera.npz") as f:
                for name,t in list(self.inputs.items()):
                    x=f[f"history_logits_{seed}" if name=="history_logits" else name]
                    self.inputs[name]=torch.cat([t,torch.from_numpy(x).to(t.device)])
            self.rows=self.rows+[dict(sample_id=e["sample_id"],session=e["session"],
                    camera_stamp_ns=e["current"]["stamp_ns"]) for e in extra["frames"]]
            target=HERE/"targets.npy";target_sha=read(HERE/"返标核验.json")["targets_sha256"]
        else:
            target=DS/"camera_history_current_lidar80/targets"/(role+".npy")
            target_sha=read(target.with_suffix(".json"))["sha256"]
        assert digest(target)==target_sha
        g=read(HERE/"几何输入核验.json")["splits"][role]
        assert [r["sample_id"] for r in self.rows]==[r["sample_id"] for r in g["rows"]]
        geo=HERE/(role+"_geometry.npy")
        proof_path=HERE/"训练输入核验.json"
        if not preflight:
            proof=read(proof_path)
            assert digest(HERE/"几何输入核验.json")==proof["geometry"] and proof["arrays"][role]==g["array_sha256"]
            assert digest(HERE/"返标核验.json")==proof["labels"] and digest(HERE/"补样相机核验.json")==proof["camera_add"]
        assert digest(geo)==g["array_sha256"]
        self.size=len(self.rows)
        self.inputs["geometry"]=torch.from_numpy(np.load(geo,mmap_mode="c",allow_pickle=False)).cuda()
        assert self.inputs["geometry"].shape==(self.size,len(COLUMNS),H,W)
        self.labels=np.load(target,allow_pickle=False)
        self.sem=torch.from_numpy(self.labels).cuda()
        self.counts=np.asarray([np.bincount(y.ravel(),minlength=256)[:4] for y in self.labels])
        self.class_mass=self.counts @ np.array(P["objective"]["class_weights"],np.float32).astype(np.float64)
        assert self.labels.shape==(self.size,H,W) and (self.class_mass>0).all()

