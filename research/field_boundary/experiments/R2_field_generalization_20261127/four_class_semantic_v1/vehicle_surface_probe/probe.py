"""Shared definitions for the current-frame optical and vehicle-surface probes."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from camera import token_xy

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
PLAN = json.loads((HERE / "protocol.json").read_text())
ARMS = PLAN["modalities"]
SEEDS = PLAN["seeds"]
COLS = ["range_m", "vehicle_z_m", "reflectivity", "density_per_m2", "reflectivity_mean",
        "reflectivity_std", "ground_z_m", "hag_m", "roughness_m", "ground_fit_rmse_m",
        "ground_support_cells", "ground_valid", "roughness_valid"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(path)


def role_inputs(role):
    assert role in PLAN["split"]
    path = PAPER / (role + ".jsonl")
    lock = read(PAPER / "split_lock.json")
    assert digest(path) == lock["manifest_sha256"][path.name]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len(set(r["sample_id"] for r in rows)) == PLAN["split"][role]
    path = PAPER / "camera_history_current_lidar80/targets" / (role + ".npy")
    assert digest(path) == read(path.with_suffix(".json"))["sha256"]
    targets = np.load(path, mmap_mode="r")
    assert targets.shape == (len(rows),320,416)
    return rows, targets


def interpolation_lut():
    indices = np.zeros((320*416,4),np.int64)
    weights = np.zeros((320*416,4),np.float32)
    valid = np.arange(416, 319*416)
    xy = np.clip(token_xy(valid),0,36)
    lo = np.floor(xy).astype(np.int64)
    hi = np.minimum(lo+1,36)
    x,y = lo.T
    xx,yy = hi.T
    dx,dy = (xy-lo).astype(np.float32).T
    indices[valid] = np.column_stack((37*y+x,37*y+xx,37*yy+x,37*yy+xx))
    weights[valid] = np.column_stack(((1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy))
    return torch.from_numpy(indices).cuda(), torch.from_numpy(weights).cuda()


def interpolate(grids, absolute_ids, weights):
    return (grids[absolute_ids] * weights.unsqueeze(-1)).sum(-2)


class Probe(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm = arm
        self.camera = nn.Sequential(nn.Linear(384,32), nn.LayerNorm(32), nn.GELU())
        self.lidar = nn.Sequential(nn.Linear(len(COLS),32), nn.LayerNorm(32), nn.GELU())
        self.head = nn.Sequential(nn.Linear(64,48), nn.GELU(), nn.Linear(48,4))

    def forward(self, image, terrain):
        blank = terrain.new_zeros((len(terrain),32))
        cam = self.camera(image) if self.arm != "lidar" else blank
        geo = self.lidar(terrain) if self.arm != "camera" else blank
        return self.head(torch.cat((cam,geo),dim=-1))


def terrain_data(path):
    with np.load(path, allow_pickle=False) as z:
        flat, val = z["flat"], z["features"]
        assert list(z["columns"]) == COLS
    assert val.shape == (len(flat),len(COLS)) and np.all(np.isfinite(val))
    assert np.all(np.diff(flat) > 0) and flat.min() >= 416 and flat.max() < 319*416
    return flat, val


def validity(val):
    ok = np.ones(val.shape, dtype=bool)
    ok[:,[6,7,9]] = val[:,11,None] > 0
    ok[:,8] = val[:,12] > 0
    return ok


def standardize(val, norm):
    value = np.clip((val - np.asarray(norm["mean"],np.float32)) / np.asarray(norm["scale"],np.float32),-8,8)
    value[~validity(val)] = 0
    value[:,11:] = val[:,11:]
    return value


def bind_inputs():
    # The audits include frozen manifests, calibration, backbone identity and input cache verification.
    files = ["protocol.json","camera.py","terrain.py","camera_audit.json","terrain_audit.json","probe.py","fit_probe.py"]
    return {name:digest(HERE/name) for name in files}
