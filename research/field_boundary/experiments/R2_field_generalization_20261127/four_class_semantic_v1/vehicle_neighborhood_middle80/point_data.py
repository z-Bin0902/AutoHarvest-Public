"""Reuse the reference frames and targets; replace only the radar input representation."""
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F
from common3d import BASE, HERE, H, W, SEEDS, digest, read
from fusion_data import Frames as ReferenceFrames
from geometry import I

class PointBatch(NamedTuple):
    centers: torch.Tensor
    edges: torch.Tensor
    pixels: torch.Tensor
    fills: torch.Tensor

    def to(self, dtype):
        # Camera normalization is float32 while the real encoder forward runs in AMP.
        numeric = torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled() else dtype
        return PointBatch(self.centers.to(numeric), self.edges.to(numeric), self.pixels,
                          self.fills.to(numeric))

def prepare_fills(geometry):
    """Both fill sources use depth/50, as do the measured point centers."""
    src = geometry[:, I["local_depth"]:].float().clone()
    src[:, 0] *= .2
    src[:, 3] *= .2
    pooled = F.avg_pool2d(src, kernel_size=2, stride=2)
    for value, mask in ((0,1), (2,1), (3,4), (5,4), (6,4)):
        pooled[:,value] /= pooled[:,mask].clamp_min(.25)
    return pooled.half()

class PointFrames(ReferenceFrames):
    def __init__(self, role, seed, method):
        if role == "test":
            locked = read(HERE/"评测权重锁定.json")["models"]
            assert {m["seed"] for m in locked} == set(SEEDS)
        super().__init__(role, seed, method)
        info = read(HERE/(role+"_inputs.json"))
        assert [r["sample_id"] for r in self.rows] == info["ordered_ids"]
        old = self.inputs.pop("geometry")
        self.fills = torch.empty((self.size,7,H//2,W//2), dtype=torch.float16, device="cuda")
        for start in range(0,self.size,16):
            self.fills[start:start+16] = prepare_fills(old[start:start+16])
        del old
        torch.cuda.empty_cache()
        def array(name):
            path = HERE / role / (name+".npy")
            assert digest(path) == info["hashes"][name]
            return np.load(path, mmap_mode="c", allow_pickle=False)
        self.point_counts = array("lengths")
        self.centers = torch.from_numpy(array("centers")).cuda()
        self.edges = torch.from_numpy(array("edges")).cuda()
        self.pixels = torch.from_numpy(array("pixels")).cuda()
        assert self.centers.shape[:2] == self.edges.shape[:2] == self.pixels.shape
        assert int(self.point_counts.sum()) == info["points"]

    def batch(self, indices, augmentation=None):
        data = super().batch(indices, augmentation)
        ids = torch.as_tensor(indices, dtype=torch.long, device="cuda")
        n = int(self.point_counts[indices].max())
        data["geometry"] = PointBatch(self.centers[:,:n].index_select(0,ids),
            self.edges[:,:n].index_select(0,ids), self.pixels[:,:n].index_select(0,ids),
            self.fills.index_select(0,ids))
        return data
