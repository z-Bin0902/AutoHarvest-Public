"""Prove camera-only inference, full-frame shared inputs, identical initializations and fallback."""
import gc
import os
import sys
from pathlib import Path

import numpy as np
import torch

from study import (BASE, CAMERA, HERE, LOCK, P, ROLES, ROOT, SEEDS, SPEC, arr_hash,
                   camera_rows, digest, logits_file, read, rows, save_json, utc)
from paired_model import PairedFrames, PairedNet, native_logits, resize, teacher_model
from camera_only import segment
from prepare_camera import camera_message
from train_semantic import epoch_draws


def verify_files():
    camera = read(HERE / "camera_audit.json")["splits"]
    posterior = read(HERE / "posterior_audit.json")["seeds"]
    for role in ROLES:
        records = camera_rows(role)
        compact = []
        for a in records:
            compact.append(dict(sample_id=a["sample_id"], session=a["session"], family=a["family"],
                                camera_stamp_ns=a["current"]["stamp_ns"], camera_receipt_ns=a["current"]["receipt_ns"],
                                previous_camera_stamp_ns=a["previous"]["stamp_ns"] if a["previous"] else None))
        save_json(CAMERA / f"{role}_frames.json", compact)
        for name, value in camera[role]["files"].items():
            assert digest(CAMERA / name) == value
        has = np.load(CAMERA / f"{role}_available.npy")
        assert np.array_equal(has, [x["previous"] is not None for x in records])
        assert [x["sample_id"] for x in records] == [x["sample_id"] for x in rows(role)]
        for seed in SEEDS:
            path = logits_file(seed, role)
            assert digest(path) == posterior[str(seed)][role]["sha256"]
            meta = read(path.with_suffix(".json"))["rows"]
            array = np.load(path, mmap_mode="r")
            assert all(item["id"] == a["sample_id"] and item["logits_sha256"] == arr_hash(logits)
                       for item, a, logits in zip(meta, records, array))
            assert np.isfinite(array).all() and np.all(array[~has] == 0)
        for field, sha in read(HERE / "points" / f"{role}.json")["files"].items():
            assert digest(HERE / "points" / f"{role}_{field}.npy") == sha
        if role != "test":
            assert digest(HERE / "targets" / f"{role}.npy") == read(HERE / "targets" / f"{role}.json")["sha256"]


def input_equality(role, seed):
    labeled = role != "test"
    a = PairedFrames(role, seed, "A", supervision=labeled)
    b = PairedFrames(role, seed, "B", supervision=labeled)
    assert a.rows == b.rows and a.size == SPEC["splits"][role]
    assert set(a.inputs) == {"rgb", "history_logits", "has_history"}
    assert set(b.inputs) - set(a.inputs) == {"point", "point_to_patch", "patch_to_point"}
    assert all(torch.equal(t, b.inputs[k]) for k,t in a.inputs.items())
    if labeled:
        assert torch.equal(a.sem, b.sem)
        assert not (a.labels[:, [0,-1]] != 255).any()
    take = np.arange(8)
    _, aug = epoch_draws(seed, 1, a.size, P)
    x, y = a.batch(take, aug), b.batch(take, aug)
    assert all(torch.equal(v, y[k]) for k,v in x.items())
    return dict(role=role, seed=seed, matched=a.size, history=int(a.inputs["has_history"].sum()),
                camera_inputs=sorted(a.inputs), label_verified=labeled)


@torch.inference_mode()
def standalone():
    records = camera_rows("train")
    ix = next(i for i, a in enumerate(records) if a["action"] == "recovered")
    a = records[ix]
    cur, rgb = camera_message(Path(a["current"]["db"]), a["current"]["id"])
    prev, past = camera_message(Path(a["previous"]["db"]), a["previous"]["id"])
    assert cur == a["current"] and prev == a["previous"] and a["current_raw_equals_release"]
    seed = SEEDS[0]
    student, teacher = PairedNet("A", seed).cuda().eval(), teacher_model(seed)
    from_cache = PairedFrames("train", seed, "A", supervision=False).batch(np.array([ix]))
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        cache_result = student(from_cache).softmax(1)
        current_result = resize(native_logits(student.current, from_cache["rgb"], {})).softmax(1)
    # With only the two decoded images, the timestamps and the models in memory, fail on
    # every attempted project-data read, including probability caches, labels, poses and point files.
    active = [True]
    attempted = []
    def deny_project_reads(event, args):
        if active[0] and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            value = os.fsdecode(args[0])
            if str(ROOT.parents[4]) in value or value.startswith(("/media/router/", "/data/Lidar_Camera_Data")):
                attempted.append(value)
                raise PermissionError("camera-only inference attempted external data I/O: " + value)
    sys.addaudithook(deny_project_reads)
    try:
        actual, selected = segment(student, teacher, cur, rgb, [(prev, past)])
        missing, no_ref = segment(student, teacher, cur, rgb, [])
        late = dict(prev, receipt_ns=cur["receipt_ns"] + 1)
        rejected, late_ref = segment(student, teacher, cur, rgb, [(late, past)])
    finally:
        active[0] = False
    assert selected == prev and no_ref is None and late_ref is None and not attempted
    assert torch.equal(missing, current_result) and torch.equal(rejected, current_result)
    assert torch.equal(actual[:, :, [0,-1]], current_result[:, :, [0,-1]])
    maxerr = float((actual - cache_result).abs().max())
    assert actual.shape == (1,4,320,416) and torch.isfinite(actual).all() and maxerr < .01
    return dict(id=a["sample_id"], seed=seed, source_frames=[cur,prev], only_inputs=["current raw RGB","previous raw RGB",
                "camera timestamps and receipt ordering"], project_file_read_attempts=attempted,
                max_probability_error_vs_cached_batch=maxerr, same_argmax_fraction=float((actual.argmax(1)==cache_result.argmax(1)).float().mean()),
                missing_and_late_equal_current=True, padding_equal_current=True)


@torch.inference_mode()
def initial_pair(seed):
    a, b = PairedNet("A", seed), PairedNet("B", seed)
    shared = a.current.common_initialization()
    assert shared == b.current.common_initialization() == read(BASE / "rgb" / f"seed_{seed}" / "run.json")["initial_common"]
    gate = a.gate_initialization()
    assert gate == b.gate_initialization() and torch.equal(a.content, b.content)
    batch = PairedFrames("validation", seed, "B", supervision=False).batch(np.arange(2))
    a.cuda().eval()
    b.cuda().eval()
    b.current.decoder.sparse.strength.zero_()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        pred_a, pred_b = a(batch), b(batch)
    assert torch.equal(pred_a, pred_b)
    return dict(shared=shared, gate=gate, content_pixels=int(a.content.sum()), B_zero_point_residual_equals_A=True)


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    verify_files()
    paired = []
    for s in SEEDS:
        for r in ROLES:
            paired.append(input_equality(r, s))
        gc.collect()
        torch.cuda.empty_cache()
    proof = standalone()
    initials = {s: initial_pair(s) for s in SEEDS}
    assert not (HERE / "targets" / "test.npy").exists()
    save_json(HERE / "输入核验.json", dict(utc=utc(), frozen_manifests=LOCK["manifest_sha256"], paired=paired,
              camera_only=proof, initial=initials, code={n:digest(HERE/n) for n in
              ("study.py","prepare_camera.py","prepare_inputs.py","prepare_posterior.py","paired_model.py","camera_only.py","preflight.py","protocol.json")}))
    print("Verified camera-only inference and matched source, prior, content, initialization and training targets.", flush=True)


if __name__ == "__main__":
    main()
