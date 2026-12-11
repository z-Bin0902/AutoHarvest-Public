"""Seal all six southern selections before releasing northern labels and predictions."""
import fcntl

import numpy as np
import torch

from config import HERE, PREV, ROOT, P, SEEDS, ARMS, digest, read, run_dir, save_json, signature, utc
from study import H, W, LOCK, rows, write_csv
from models import FusionNet
from input_data import FusionFrames
from train_semantic import evaluate, metric
from score import check_journals

SEAL = HERE / "评测权重锁定.json"
METRICS = ("miou", "iou_0", "iou_1", "iou_2", "iou_3")
PREDICTION_FILE = HERE / "北区预测_2411.npz"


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


def freeze():
    entries, selected_south = [], {}
    for seed in SEEDS:
        paired = []
        for arm in ARMS:
            entry, done, south = selection(arm, seed)
            entries.append(entry)
            paired.append(done)
            selected_south[(arm, seed)] = south
        front, middle = paired
        assert front["initial_common"] == middle["initial_common"] and front["initial_gate"] == middle["initial_gate"]
        assert front["trainable_parameters"] == middle["trainable_parameters"]
        assert {k:v for k,v in front["signature"].items() if k != "arm"} == {
            k:v for k,v in middle["signature"].items() if k != "arm"}
        expected_order = []
        for arm in ARMS:
            history = read(run_dir(arm, seed) / "history.json")["epochs"]
            expected_order.append([(v["order_sha256"],v["augmentation_sha256"]) for v in history])
        assert expected_order[0] == expected_order[1]
    payload = dict(models=entries, manifest_sha256=LOCK["manifest_sha256"], protocol=digest(HERE/"protocol.json"),
                   input_proof_sha256=digest(HERE/"input_proof.json"), scoring_script=digest(HERE/"score_new.py"),
                   selector="earliest maximum unrounded pooled southern whole-image four-class mIoU")
    if SEAL.exists():
        saved = read(SEAL)
        assert {k:v for k,v in saved.items() if k != "utc"} == payload, "A different checkpoint set is already sealed."
    else:
        save_json(SEAL, dict(**payload, utc=utc()))
    return read(SEAL), selected_south


def evaluate_one(entry, role, weights, predictions):
    arm, seed = entry["arm"], entry["seed"]
    ck = HERE / entry["file"]
    assert digest(ck) == entry["sha256"]
    state = torch.load(ck, map_location="cpu", weights_only=True)
    model = FusionNet(arm, seed)
    assert sum(w.numel() for w in model.radar.parameters()) == 6272
    model.load_state_dict(state["model"])
    model.cuda().eval()
    frames = FusionFrames(role, seed, arm)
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
            target_sha256 = digest(PREV / "targets" / "test.npy")
            assert target_sha256 == read(PREV / "评分完成.json")["target_sha256"]
        class_support = None
        for entry in seal["models"]:
            arm, seed = entry["arm"], entry["seed"]
            val = evaluate_one(entry, role, weights, predictions)
            if role == "validation":
                original = expected_south[(arm, seed)]
                assert val["confusion"] == original["confusion"] and abs(val["loss"] - original["loss"]) < 1.e-5
            matrix = np.asarray(val["confusion"])
            assert np.array_equal(sum(np.asarray(m) for m in val["session_confusion"].values()), matrix)
            checked_iou, checked_miou = metric(matrix)
            assert checked_iou == val["iou"] and checked_miou == val["miou"]
            assert val["frames"] == LOCK["splits"][role]["frames"]
            support = matrix.sum(1)
            if class_support is None:
                class_support = support
            assert np.array_equal(class_support, support)
            scores.append(dict(role=role, arm=arm, seed=seed, epoch=entry["epoch"], frames=val["frames"],
                               valid_pixels=int(matrix.sum()), **dict(zip(METRICS, [val["miou"], *val["iou"]]))))
            confusions.append(dict(role=role, arm=arm, seed=seed, epoch=entry["epoch"], weights_sha256=entry["sha256"], **val))
            print(role, arm, seed, val["miou"], flush=True)
    assert digest(SEAL) == sealed_sha and set(predictions) == {"sample_id", *ARMS}
    tmp = PREDICTION_FILE.with_suffix(".part.npz")
    np.savez_compressed(tmp, **predictions)
    tmp.replace(PREDICTION_FILE)
    lookup = {(r["role"], r["arm"], r["seed"]):r for r in scores}
    paired = []
    for role in ("validation", "test"):
        for seed in SEEDS:
            front, middle = (lookup[(role,arm,seed)] for arm in ARMS)
            paired.append(dict(role=role, seed=seed, **{k + "_pp":100*(middle[k]-front[k]) for k in METRICS}))
    score_file = HERE/"南北区逐种子成绩.csv"
    paired_file = HERE/"同种子配对差值.csv"
    matrix_file = HERE/"分区混淆矩阵.json"
    write_csv(score_file, list(scores[0]), scores)
    write_csv(paired_file, list(paired[0]), paired)
    save_json(matrix_file, dict(rows="ground truth", columns="prediction", ignore=255, runs=confusions,
                                seal_sha256=sealed_sha))
    save_json(HERE/"评分完成.json", dict(utc=utc(), seal_sha256=sealed_sha, successful_updates=6*13360,
              target_sha256=target_sha256, files={p.name:digest(p) for p in
              (score_file, paired_file, matrix_file, PREDICTION_FILE)}))


if __name__ == "__main__":
    with (HERE/".score.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
