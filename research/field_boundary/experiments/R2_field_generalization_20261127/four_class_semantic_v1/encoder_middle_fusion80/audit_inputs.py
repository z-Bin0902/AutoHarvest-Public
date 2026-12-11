"""Certify archived sensor bytes and compare the actual tensors seen by F and M on all frames."""
import gc
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

from config import ARMS, BASE, CAMERA, HERE, LOCK, P, PREV, ROOT, SEEDS, arr_hash, camera_rows, digest, logits_file, read, rows, save_json, utc
from input_data import FusionFrames, PIXEL
from train_semantic import epoch_draws


def verify_archive():
    source_files = [ROOT/"split_lock.json", ROOT/"training_protocol.json", PIXEL/"cache_complete.json",
                    PIXEL/"cache_index.json", PREV/"camera_audit.json", PREV/"posterior_audit.json",
                    PREV/"输入核验.json", HERE/"config.py", HERE/"input_data.py", HERE/"audit_inputs.py",
                    HERE/"protocol.json", PREV/"paired_model.py", PREV/"study.py",
                    BASE/"files.py", BASE/"train_semantic.py"]
    for filename, expected in read(PREV/"输入核验.json")["code"].items():
        path = PREV/filename
        assert digest(path) == expected
        source_files.append(path)
    px = read(PIXEL/"cache_complete.json")
    assert digest(PIXEL/"cache_index.json") == px["aggregate_sha256"]
    for name, expected in px["source"].items():
        path = {"semantic_data.py":BASE/"semantic_data.py", "split_lock.json":ROOT/"split_lock.json"}.get(name, PIXEL/name)
        assert digest(path) == expected
        source_files.append(path)
    cam, prior = read(PREV/"camera_audit.json"), read(PREV/"posterior_audit.json")
    assert prior["camera_audit"] == digest(PREV/"camera_audit.json")
    teachers = {}
    for seed in SEEDS:
        folder = BASE/"rgb"/f"seed_{seed}"
        info = read(folder/"complete.json")
        sha = digest(folder/"final_weights.pt")
        assert info["epochs"] == 80 and info["updates"] == 13360 and sha == info["final_sha256"]
        teachers[seed] = sha
    per_role = {}
    for role in ("train","validation","test"):
        rr = rows(role)
        cr = camera_rows(role)
        compact = read(CAMERA/f"{role}_frames.json")
        assert len(rr) == len(compact) == len(cr)
        for r,c,raw in zip(rr, compact, cr):
            assert all(r[k] == c[k] == raw[k] for k in ("sample_id","session","family"))
            assert c["camera_stamp_ns"] == raw["current"]["stamp_ns"] == r["camera_stamp_ns"]
            assert c["camera_receipt_ns"] == raw["current"]["receipt_ns"]
            prv = raw["previous"]
            assert c["previous_camera_stamp_ns"] == (prv["stamp_ns"] if prv else None)
            if prv:
                assert 0 < c["camera_stamp_ns"]-prv["stamp_ns"] <= 150_000_000
                assert 0 < c["camera_receipt_ns"]-prv["receipt_ns"] <= 350_000_000
        manifest_sha = digest(ROOT / (role+".jsonl"))
        camera = cam["splits"][role]
        assert manifest_sha == LOCK["manifest_sha256"][role+".jsonl"] == camera["manifest_sha256"]
        for name, expected in camera["files"].items():
            assert digest(CAMERA/name) == expected
        available = np.load(CAMERA/f"{role}_available.npy", allow_pickle=False)
        assert available.dtype == bool and np.array_equal(available, [x["previous"] is not None for x in cr])
        role_seeds = {}
        for seed in SEEDS:
            cache = logits_file(seed,role)
            provenance = cache.with_suffix(".json")
            info = read(provenance)
            expected = prior["seeds"][str(seed)][role]
            assert digest(provenance) == expected["provenance"]
            assert (info["role"],info["epoch"],info["seed"]) == (role,80,seed)
            assert info["manifest_sha256"] == manifest_sha and info["teacher_sha256"] == teachers[seed]
            assert info["source_rgb_sha256"] == camera["files"][f"{role}_previous.npy"]
            sha = digest(cache)
            assert sha == expected["sha256"] == info["sha256"]
            assert [r["sample_id"] for r in rr] == [x["id"] for x in info["rows"]]
            role_seeds[seed] = dict(logits_sha256=sha, provenance_sha256=expected["provenance"])
        targets = PREV/"targets"/f"{role}.npy"
        target_meta = read(targets.with_suffix(".json"))
        if role != "test":
            assert digest(targets) == target_meta["sha256"]
            expected = LOCK["splits"][role]["working_resolution_label_counts"]["pixels_by_id"]
            assert target_meta["class_pixels"]+[target_meta["ignored"]] == expected
        else:
            assert target_meta["sha256"] == read(PREV/"评分完成.json")["target_sha256"]
        per_role[role] = dict(frames=len(rr), history=int(available.sum()), manifest_sha256=manifest_sha,
                              camera_files=camera["files"], compact_sha256=digest(CAMERA/f"{role}_frames.json"),
                              targets_expected=target_meta["sha256"], targets_read=role!="test", posterior=role_seeds)
    return dict(dependencies={str(p.relative_to(ROOT)):digest(p) for p in source_files}, teachers=teachers,
                inputs=per_role, raster_index_sha256=px["aggregate_sha256"])


def check_pair(role, seed):
    supervised = role != "test"
    f, m = [FusionFrames(role, seed, arm, supervision=supervised) for arm in ARMS]
    count = f.size
    assert f.rows == m.rows and count == LOCK["splits"][role]["frames"]
    keys = {"rgb","history_logits","has_history","geometry"}
    assert set(f.inputs) == set(m.inputs) == keys
    if supervised:
        assert np.array_equal(f.counts,m.counts) and np.array_equal(f.class_mass,m.class_mass)
        assert np.array_equal(f.counts.sum(axis=0), read(PREV/"targets"/f"{role}.json")["class_pixels"])
    if role == "train":
        order, augmentation = epoch_draws(seed, 1, count, P)
    else:
        order, augmentation = np.arange(count), None
    expected_keys = keys | ({"sem"} if supervised else set())
    measured = 0
    for start in range(0,count,8):
        ids = order[start:start+8]
        a,b = f.batch(ids,augmentation), m.batch(ids,augmentation)
        assert set(a) == set(b) == expected_keys
        for k in sorted(a):
            assert torch.equal(a[k],b[k]), (seed,role,start,k)
        g = a["geometry"]
        assert g.shape == (len(ids),4,320,416) and g.dtype == torch.float16
        assert not g[:,:,[0,-1]].any() and torch.isfinite(g).all() and g.min()>=0 and g.max()<=1
        assert torch.equal(g[:,3], (g[:,0]>0).to(g.dtype))
        assert not (g[:,:3] * (1-g[:,3:4])).any()
        assert not a["history_logits"][~a["has_history"]].any()
        assert torch.isfinite(a["history_logits"]).all()
        measured += int(g[:,3].sum(dtype=torch.int64))
        if supervised:
            assert torch.all((a["sem"]<4) | (a["sem"]==255))
            assert (a["sem"][:,[0,-1]]==255).all()
    entry = dict(frames=count, actual_batches=(count+7)//8, compared=sorted(expected_keys), whole_arrays_equal=True,
                 augmented=augmentation is not None, eligible_history=int(f.inputs["has_history"].sum()),
                 measured_pixels=measured, order_sha256=arr_hash(order))
    if augmentation is not None:
        entry["augmentation_sha256"] = arr_hash(augmentation)
    return entry


def main():
    torch.set_num_threads(2)
    def deny_north_targets(event,args):
        if event=="open" and isinstance(args[0],(bytes,str,os.PathLike)):
            path=Path(os.fsdecode(args[0]))
            if path == PREV/"targets"/"test.npy" or path.name == "semantic.png":
                raise PermissionError(f"Sensor input check must not open {path}")
    sys.addaudithook(deny_north_targets)
    proof = verify_archive()
    pairs = {}
    for role in ("train","validation","test"):
        expected_pixels = sum(x["measured"] for x in read(PIXEL/"cache_index.json").values() if x["role"]==role)
        pairs[role] = {}
        for seed in SEEDS:
            pair = check_pair(role,seed)
            assert expected_pixels == pair["measured_pixels"]
            pairs[role][seed] = pair
            gc.collect()
            torch.cuda.empty_cache()
            print(role,seed,pair["frames"],"paired tensors verified", flush=True)
    save_json(HERE/"input_proof.json",dict(**proof,paired=pairs,utc=utc(),torch_version=torch.__version__,
              input_channels=["clipped optical depth / 50","(clipped LiDAR z + 5)/10","log reflected intensity","measured-return mask"],
              no_test_label_array_read=True))


if __name__ == "__main__":
    main()
