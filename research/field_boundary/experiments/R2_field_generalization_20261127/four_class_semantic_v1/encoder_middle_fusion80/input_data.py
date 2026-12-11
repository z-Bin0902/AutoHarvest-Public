"""Read exactly the same verified camera sequence and current measured raster for F and M."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from config import ARMS, BASE, HERE, PREV, ROOT, SEEDS, arr_hash, digest, read
from paired_model import PairedFrames

PIXEL = ROOT / "pixel_early_fusion80"
RASTER = BASE / "lidar_raster"


def current_geometry(rows, role):
    index_path = PIXEL / "cache_index.json"
    assert digest(index_path) == read(PIXEL / "cache_complete.json")["aggregate_sha256"]
    index = read(index_path)
    channels = np.empty((len(rows), 4, 320, 416), dtype=np.float16)

    def fill(item):
        i, row = item
        sid = row["sample_id"]
        entry = index[sid]
        assert entry["role"] == role
        raster = np.load(RASTER / (sid + ".npy"), allow_pickle=False)
        assert raster.shape == (320,416,3) and raster.dtype == np.float16
        assert arr_hash(raster) == entry["raster_sha256"], sid
        mask = raster[:,:,0] > 0
        assert np.count_nonzero(mask) == entry["measured"] and entry["measured"] > 0, sid
        channels[i,:3] = raster.transpose(2,0,1)
        channels[i,3] = mask

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(fill, enumerate(rows)):
            pass
    return torch.from_numpy(channels).cuda()


class FusionFrames(PairedFrames):
    def __init__(self, role, seed, arm, supervision=True):
        if arm not in ARMS or seed not in SEEDS or role not in ("train","validation","test"):
            raise ValueError((role, seed, arm))
        if supervision:
            target = PREV / "targets" / f"{role}.npy"
            expected = read(target.with_suffix(".json"))["sha256"]
            if role == "test":
                seal = read(HERE / "评测权重锁定.json")
                expected_pairs = {(a,s) for s in SEEDS for a in ARMS}
                assert {(r["arm"],r["seed"]) for r in seal["models"]} == expected_pairs
                assert expected == read(PREV / "评分完成.json")["target_sha256"]
            assert digest(target) == expected
        # Prior arm A reads only camera tensors and optional supervision.
        super().__init__(role, seed, "A", supervision=supervision)
        self.inputs["geometry"] = current_geometry(self.rows, role)
