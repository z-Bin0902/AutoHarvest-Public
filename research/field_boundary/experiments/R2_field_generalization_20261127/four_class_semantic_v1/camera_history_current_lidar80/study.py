"""Paths, invariants and I/O shared by the paired current-LiDAR experiment."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "training80"
OLD = ROOT / "motion_semantic_prior80"
sys.path.insert(0, str(BASE))
from files import contract, digest, manifest, read, save_json, utc, write_csv

SPEC = read(HERE / "protocol.json")
P, LOCK = contract()
RELEASE = (ROOT / P["data"]["sample_root"]).resolve()
WORKING = (ROOT / P["data"]["working_cache_root"]).resolve()
CAMERA = HERE / "camera"
POST = HERE / "posterior"
SEEDS = tuple(SPEC["seeds"])
ROLES = tuple(SPEC["splits"])
H, W = 320, 416


def rows(role):
    return manifest(role, P, LOCK)


def run_dir(arm, seed):
    assert arm in ("A", "B") and seed in SEEDS
    return HERE / "runs" / arm / f"seed_{seed}"


def logits_file(seed, role):
    return POST / f"previous_logits_{seed}_{role}.npy"


def arr_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def save_array(path, array):
    tmp = path.with_suffix(".part.npy")
    np.save(tmp, array, allow_pickle=False)
    os.replace(tmp, path)


def camera_rows(role):
    return [json.loads(line) for line in (CAMERA / f"{role}.jsonl").read_text().splitlines()]


def select_previous(current, candidates):
    header_window = SPEC["max_header_age_ms"] * 1_000_000
    receipt_window = SPEC["max_receipt_age_ms"] * 1_000_000
    eligible = [r for r in candidates
                if 0 < current["stamp_ns"] - r["stamp_ns"] <= header_window
                and 0 < current["receipt_ns"] - r["receipt_ns"] <= receipt_window]
    return min(eligible, key=lambda r: (-r["stamp_ns"], r["receipt_ns"], r["db"], r["id"]), default=None)


def canvas(rgb):
    import cv2
    assert rgb.shape == (1240, 1624, 3) and rgb.dtype == np.uint8
    result = np.zeros((H, W, 3), np.uint8)
    result[1:-1] = cv2.resize(rgb, (W, H - 2), interpolation=cv2.INTER_AREA)
    return result
