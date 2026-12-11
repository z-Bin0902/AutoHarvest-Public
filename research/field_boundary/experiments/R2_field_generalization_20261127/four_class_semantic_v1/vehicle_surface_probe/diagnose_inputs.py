"""Align the validation probe predictions to measured pixels on the frozen working canvas."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np


HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
BASE = PAPER / "camera_history_current_lidar80"
H, W = 320, 416


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def rows(role):
    assert role in ("train", "validation")
    path = PAPER / (role + ".jsonl")
    assert digest(path) == read(PAPER / "split_lock.json")["manifest_sha256"][path.name]
    result = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(set(r["sample_id"] for r in result)) == len(result) == {"train":1333,"validation":370}[role]
    return result


def column_names(names):
    return [c.decode() if isinstance(c, bytes) else str(c) for c in names.tolist()]


def feature_data(sid):
    with np.load(HERE / "terrain_cache" / (sid + ".npz"), allow_pickle=False) as z:
        flat = z["flat"].astype(np.int64)
        x = z["features"]
        names = column_names(z["columns"])
    assert flat.ndim == 1 and flat.size and np.all((flat >= 0) & (flat < H*W))
    assert x.shape == (len(flat), len(names)) and len(names) == len(set(names))
    ix = np.argsort(flat)
    assert np.all(np.diff(flat[ix]) > 0)
    x = x[ix]
    return flat[ix], {k:x[:,i] for i,k in enumerate(names)}


def targets():
    target = BASE / "targets/validation.npy"
    assert digest(target) == read(target.with_suffix(".json"))["sha256"]
    mask = np.load(target, mmap_mode="r")
    assert mask.shape == (370,H,W)
    return mask


def inputs(sid, mask):
    flat, features = feature_data(sid)
    with np.load(HERE / "preds" / (sid + ".npz"), allow_pickle=False) as z:
        order = np.argsort(z["flat"])
        np.testing.assert_array_equal(flat, z["flat"][order])
        preds = {k:z[k][order] for k in ("camera", "lidar", "joint")}
        y = z["target"][order]
    assert all(np.isin(v, [0,1,2,3]).all() and v.shape == flat.shape for v in preds.values())
    np.testing.assert_array_equal(y, mask.reshape(-1)[flat])
    assert np.isin(y,[0,1,2,3,255]).all()
    return flat, features, y, preds
