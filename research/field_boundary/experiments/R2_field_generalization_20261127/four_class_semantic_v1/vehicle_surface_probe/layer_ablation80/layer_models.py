"""Aligned input loading and joint heads used by both fitting and scoring."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from camera import CACHE as CAMERA_CACHE, load_grid
from probe import HERE, SEEDS, Probe, bind_inputs, digest, read, standardize, terrain_data

ARMS = ("mixed", "ground", "separated")
METHODS = {"camera":"仅相机", "mixed":"相机＋原混合粗糙度", "ground":"相机＋近地表起伏", "separated":"相机＋近地表起伏和上方结构"}
PLAN = read(OUT/"protocol.json")
OLD_NORM = read(HERE/"training_normalization.json")


def seals():
    old = bind_inputs()
    old["training_normalization.json"] = digest(HERE/"training_normalization.json")
    lock = read(HERE/"weights_lock.json")
    assert old == lock["inputs"]
    for seed in SEEDS:
        for arm in ("camera","joint"):
            assert digest(HERE/"runs"/str(seed)/(arm+".pt")) == lock["runs"][str(seed)][arm]
    audit = read(OUT/"feature_audit.json")
    assert audit["manifest_sha256"] == digest(OUT/"feature_manifest.json")
    assert audit["inputs"]["original_terrain.py"] == old["terrain.py"]
    for name in ("geometry.py","protocol.json"):
        assert audit["inputs"][name] == digest(OUT/name)
    return {**{name:digest(OUT/name) for name in ("protocol.json","geometry.py","feature_audit.json","train.py","layer_models.py")},
            "original_weights_lock":digest(HERE/"weights_lock.json"), "feature_manifest":audit["manifest_sha256"]}


def inputs(sid, manifest, role):
    feat = OUT/"features"/(sid+".npz")
    assert digest(feat) == manifest[sid]
    path = HERE/"terrain_cache"/(sid+".npz")
    flat, val = terrain_data(path)
    with np.load(feat, allow_pickle=False) as f:
        assert str(f["base_hash"]) == digest(path)
        np.testing.assert_array_equal(f["flat"], flat)
        extra = f["values"]
    meta = read(CAMERA_CACHE/"provenance"/(sid+".json"))
    assert meta["role"] == role and meta["sample_id"] == sid
    assert meta["grid_sha256"] == digest(CAMERA_CACHE/(sid+".npy"))
    return flat, standardize(val, OLD_NORM), extra, load_grid(sid)


def validity(a):
    return np.column_stack((a[:,1]>0, np.ones(len(a),bool), a[:,4]>0, a[:,4]>0, np.ones(len(a),bool)))


def normalized(a, norm):
    v = np.clip((a-np.asarray(norm["mean"],dtype="f4"))/np.asarray(norm["scale"],dtype="f4"),-8,8)
    v[~validity(a)] = 0
    v[:,[1,4]] = a[:,[1,4]]
    return v


class LayerProbe(Probe):
    def __init__(self):
        super().__init__("joint")
        self.extension = nn.Linear(3,32,bias=False)
        nn.init.zeros_(self.extension.weight)

    def forward(self, image, base, additional):
        projection = self.lidar[0](base) + self.extension(additional)
        encoded = self.lidar[2](self.lidar[1](projection))
        return self.head(torch.cat((self.camera(image), encoded), dim=-1))


def new_inputs(terrain):
    original = terrain[:,:13].contiguous()
    near = torch.cat((original[:,:8], terrain[:,13:14], original[:,9:12], terrain[:,14:15]),dim=1)
    upper = terrain[:,15:18].contiguous()
    availability_only = torch.cat((torch.zeros_like(upper[:,:2]),upper[:,2:]),dim=1)
    return original, near, availability_only, upper


def logits(models, image, terrain):
    original, near, availability, upper = new_inputs(terrain)
    return [models["mixed"](image,original), models["ground"](image,near,availability),
            models["separated"](image,near,upper)]


def models_for_seed(seed):
    result = {}
    for arm in ARMS:
        torch.manual_seed(seed)
        model = Probe("joint") if arm == "mixed" else LayerProbe()
        result[arm] = model.cuda()
    for name,p in result["mixed"].state_dict().items():
        assert all(torch.equal(p, result[arm].state_dict()[name]) for arm in ("ground","separated"))
    return result
