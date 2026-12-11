"""Seal all six southern selections before releasing northern labels and predictions."""
import csv
import fcntl
import math

import numpy as np
import torch

from study import (CAMERA, H, HERE, LOCK, P, ROOT, SEEDS, W, arr_hash, digest,
                   logits_file, read, rows, run_dir, save_json, utc, write_csv)
from contract_pair import signature
from paired_model import PairedFrames, PairedNet
from prepare_inputs import targets
from train_semantic import EPOCH_COLUMNS, epoch_draws, epoch_csv_row, evaluate, metric

SEAL = HERE / "评测权重锁定.json"
METRICS = ("miou", "iou_0", "iou_1", "iou_2", "iou_3")
PREDICTION_FILE = HERE / "北区预测_2411.npz"


def check_journals(folder, history, seed):
    with (folder / "steps.csv").open(newline="") as file:
        steps = csv.DictReader(file)
        for epoch in range(1, 81):
            for batch in range(1, 168):
                entry = next(steps)
                expected = (epoch, batch, (epoch - 1)*167 + batch, min(8, 1333 - (batch-1)*8), min(1333, batch*8))
                keys = ("epoch", "batch", "update", "frames_in_batch", "frames_this_epoch")
                assert tuple(int(entry[k]) for k in keys) == expected
                assert math.isfinite(float(entry["batch_loss"]))
        assert next(steps, None) is None
    with (folder / "epochs.csv").open(newline="") as file:
        entries = list(csv.DictReader(file))
    assert len(history) == len(entries) == 80
    for epoch, (record, entry) in enumerate(zip(history, entries), 1):
        assert record["epoch"] == epoch and record["updates"] == epoch * 167
        assert record["train_frames"] == 1333 and record["validation"]["frames"] == 370
        expected = epoch_csv_row(record)
        assert all(entry[key] == str(expected[key]) for key in EPOCH_COLUMNS)
        order, augmentation = epoch_draws(seed, epoch, 1333, P)
        assert (arr_hash(order), arr_hash(augmentation)) == (record["order_sha256"], record["augmentation_sha256"])
        val = record["validation"]
        iou, miou = metric(np.asarray(val["confusion"], dtype=np.int64))
        assert iou == val["iou"] and miou == val["miou"]


def selection(arm, seed):
    folder = run_dir(arm, seed)
    done = read(folder / "complete.json")
    assert (done["method"], done["seed"], done["epochs"], done["updates"]) == (arm, seed, 80, 13360)
    assert done["signature"] == signature(arm, seed)
    assert digest(folder / "final_weights.pt") == done["final_sha256"]
    history = read(folder / "history.json")["epochs"]
    check_journals(folder, history, seed)
    # Python max retains the first maximum in the verified chronological order.
    best = max(history, key=lambda row: row["validation"]["miou"])
    assert (best["epoch"], best["validation"]["miou"]) == (done["best_epoch"], done["best_miou"])
    ck = folder / "best_validation.pt"
    assert digest(ck) == done["best_sha256"]
    state = torch.load(ck, map_location="cpu", weights_only=True)
    assert (state["method"], state["seed"], state["epoch"], state["miou"], state["signature"]) == (
        arm, seed, best["epoch"], done["best_miou"], done["signature"])
    result = dict(arm=arm, seed=seed, epoch=best["epoch"], south_miou=done["best_miou"],
                  sha256=done["best_sha256"], file=str(ck.relative_to(HERE)),
                  history_sha256=digest(folder/"history.json"), steps_sha256=digest(folder/"steps.csv"),
                  epochs_sha256=digest(folder/"epochs.csv"), complete_sha256=digest(folder/"complete.json"))
    return result, done, best["validation"]


def north_input_proof():
    role = "test"
    frozen = rows(role)
    compact = read(CAMERA / "test_frames.json")
    assert len(frozen) == 160
    for a, b in zip(frozen, compact, strict=True):
        assert all(a[k] == b[k] for k in ("sample_id", "session", "family", "camera_stamp_ns"))
    cam = read(HERE / "camera_audit.json")["splits"][role]["files"]
    for field in ("test_rgb.npy", "test_available.npy", "test.jsonl"):
        assert digest(CAMERA / field) == cam[field]
    prior = read(HERE / "posterior_audit.json")["seeds"]
    for seed in SEEDS:
        assert digest(logits_file(seed, role)) == prior[str(seed)][role]["sha256"]
    for name, sha in read(HERE / "points" / "test.json")["files"].items():
        assert digest(HERE / "points" / f"test_{name}.npy") == sha
    return dict(rows=digest(CAMERA/"test_frames.json"), camera=digest(HERE/"camera_audit.json"),
                posterior=digest(HERE/"posterior_audit.json"), points=digest(HERE/"points"/"test.json"))


def freeze():
    entries, selected_south = [], {}
    for seed in SEEDS:
        paired = []
        for arm in ("A", "B"):
            entry, done, south = selection(arm, seed)
            entries.append(entry)
            paired.append(done)
            selected_south[(arm, seed)] = south
        a, b = paired
        assert a["initial_common"] == b["initial_common"] and a["initial_gate"] == b["initial_gate"]
        for role in ("train", "validation"):
            af = a["signature"]["inputs"][role]
            bf = b["signature"]["inputs"][role]
            assert all(bf[k] == v for k, v in af.items())
    payload = dict(models=entries, manifest_sha256=LOCK["manifest_sha256"], protocol=digest(HERE/"protocol.json"),
                   north_camera_and_point_inputs=north_input_proof(), scoring_script=digest(HERE/"score.py"),
                   selector="earliest maximum unrounded pooled southern whole-image four-class mIoU")
    if SEAL.exists():
        saved = read(SEAL)
        assert {k:v for k,v in saved.items() if k != "utc"} == payload, "A different checkpoint set is already sealed."
    else:
        assert not (HERE / "targets" / "test.npy").exists(), "Northern target cache predates this seal."
        save_json(SEAL, dict(**payload, utc=utc()))
    return read(SEAL), selected_south


def evaluate_one(entry, role, weights, predictions):
    arm, seed = entry["arm"], entry["seed"]
    ck = HERE / entry["file"]
    assert digest(ck) == entry["sha256"]
    state = torch.load(ck, map_location="cpu", weights_only=True)
    model = PairedNet(arm, seed)
    model.load_state_dict(state["model"])
    model.cuda().eval()
    frames = PairedFrames(role, seed, arm)
    capture = role == "test" and seed == 2411
    if capture:
        batches = []
        def remember(module, inputs, output):
            batches.append(output.argmax(1).to(torch.uint8).cpu().numpy())
        hook = model.register_forward_hook(remember)
    try:
        result = evaluate(model, frames, 8, weights)
    finally:
        if capture:
            hook.remove()
    if capture:
        masks = np.concatenate(batches)
        assert masks.shape == (160,H,W) and masks.dtype == np.uint8 and masks.max() <= 3
        ids = np.asarray([r["sample_id"] for r in frames.rows])
        assert np.array_equal(predictions.setdefault("sample_id", ids), ids)
        matrix = np.zeros((4,4), np.int64)
        for label, mask in zip(frames.labels, masks):
            valid = label < 4
            matrix += np.bincount((4*label[valid] + mask[valid]), minlength=16).reshape(4,4)
        assert matrix.tolist() == result["confusion"]
        predictions[arm] = masks
    return result


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    seal, expected_south = freeze()
    sealed_sha = digest(SEAL)
    weights = torch.tensor(P["objective"]["class_weights"], device="cuda", dtype=torch.float32)
    scores, confusions, predictions = [], [], {}
    for role in ("validation", "test"):
        if role == "test":
            assert len(scores) == 6 and digest(SEAL) == sealed_sha
            targets("test")
        class_support = None
        for entry in seal["models"]:
            arm, seed = entry["arm"], entry["seed"]
            val = evaluate_one(entry, role, weights, predictions)
            if role == "validation":
                original = expected_south[(arm, seed)]
                assert val["confusion"] == original["confusion"] and abs(val["loss"] - original["loss"]) < 1.e-5
            matrix = np.asarray(val["confusion"])
            support = matrix.sum(1)
            if class_support is None:
                class_support = support
            assert np.array_equal(class_support, support)
            scores.append(dict(role=role, arm=arm, seed=seed, epoch=entry["epoch"], frames=val["frames"],
                               valid_pixels=int(matrix.sum()), **dict(zip(METRICS, [val["miou"], *val["iou"]]))))
            confusions.append(dict(role=role, arm=arm, seed=seed, epoch=entry["epoch"], weights_sha256=entry["sha256"], **val))
            print(role, arm, seed, val["miou"], flush=True)
    assert digest(SEAL) == sealed_sha and set(predictions) == {"sample_id", "A", "B"}
    tmp = PREDICTION_FILE.with_suffix(".part.npz")
    np.savez_compressed(tmp, **predictions)
    tmp.replace(PREDICTION_FILE)
    lookup = {(r["role"], r["arm"], r["seed"]):r for r in scores}
    paired = []
    for role in ("validation", "test"):
        for seed in SEEDS:
            a, b = (lookup[(role,arm,seed)] for arm in ("A","B"))
            paired.append(dict(role=role, seed=seed, **{k + "_pp":100*(b[k]-a[k]) for k in METRICS}))
    score_file = HERE/"南北区逐种子成绩.csv"
    paired_file = HERE/"同种子配对差值.csv"
    matrix_file = HERE/"分区混淆矩阵.json"
    write_csv(score_file, list(scores[0]), scores)
    write_csv(paired_file, list(paired[0]), paired)
    save_json(matrix_file, dict(rows="ground truth", columns="prediction", ignore=255, runs=confusions,
                                seal_sha256=sealed_sha))
    save_json(HERE/"评分完成.json", dict(utc=utc(), seal_sha256=sealed_sha, successful_updates=6*13360,
              target_sha256=digest(HERE/"targets"/"test.npy"), files={p.name:digest(p) for p in
              (score_file, paired_file, matrix_file, PREDICTION_FILE)}))


if __name__ == "__main__":
    with (HERE/".score.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
