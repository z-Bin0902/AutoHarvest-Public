"""Compare the nine locked probe heads on southern measured pixels at equal road recall."""
import math
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))

from camera import load_grid
from probe import (ARMS, HERE, SEEDS, Probe, bind_inputs, digest, interpolate, interpolation_lut,
                   read, role_inputs, save, standardize, terrain_data)
from score_probe import confusion, metrics

RECALLS = (0.80, 0.90, 0.95)


def locked_models():
    lock = read(HERE / "weights_lock.json")
    expected = bind_inputs()
    expected["training_normalization.json"] = digest(HERE / "training_normalization.json")
    assert expected == lock["inputs"]
    models = {}
    for seed in SEEDS:
        for arm in ARMS:
            path = HERE / "runs" / str(seed) / (arm + ".pt")
            assert digest(path) == lock["runs"][str(seed)][arm]
            state = torch.load(path, map_location="cpu", weights_only=False)
            assert (state["epoch"], state["seed"], state["arm"], state["inputs"]) == (80, seed, arm, expected)
            model = Probe(arm)
            model.load_state_dict(state["model"], strict=True)
            models[seed, arm] = model.cuda().eval()
    return models


def operating_point(sorted_by_truth, required):
    roads = sorted_by_truth[1]
    threshold = roads[len(roads) - required]
    predicted_road = [len(a) - int(np.searchsorted(a, threshold, side="left")) for a in sorted_by_truth]
    tp = predicted_road[1]
    assert tp >= required and int((roads > threshold).sum()) < required
    return dict(threshold=float(threshold), required_tp=int(required), road_tp=tp,
                road_recall=tp / len(roads), blocked_as_road=predicted_road[3],
                blocked_as_road_rate=predicted_road[3] / len(sorted_by_truth[3]),
                road_precision=tp / sum(predicted_road), predicted_road_by_truth=predicted_road)


def road_auc(roads, blocked):
    below = np.searchsorted(blocked, roads, side="left").sum(dtype=np.int64)
    up_to = np.searchsorted(blocked, roads, side="right").sum(dtype=np.int64)
    return float((below + up_to) / (2 * len(blocked) * len(roads)))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    models = locked_models()
    norm = read(HERE / "training_normalization.json")
    archive = read(HERE / "scores.json")
    assert archive["weight_lock_sha256"] == digest(HERE / "weights_lock.json")
    rows, target_masks = role_inputs("validation")
    lookup, weight = interpolation_lut()
    matrices = {key: np.zeros((4, 4), np.int64) for key in models}
    margins = {key: [] for key in models}
    labels, dual_mask = [], []
    for i, row in enumerate(rows):
        sid = row["sample_id"]
        flat, val = terrain_data(HERE / "terrain_cache" / (sid + ".npz"))
        target = target_masks[i].ravel()[flat]
        keep = target < 4
        y = target[keep]
        labels.append(y)
        dual_mask.append(np.full(len(y), np.any(y == 1) and np.any(y == 3)))
        idx = torch.from_numpy(flat.astype(np.int64)).cuda()
        grid = torch.from_numpy(np.array(load_grid(sid).reshape(-1, 384))).cuda()
        terrain = torch.from_numpy(standardize(val, norm)).cuda()
        stored = np.load(HERE / "preds" / (sid + ".npz"), allow_pickle=False)
        with stored:
            np.testing.assert_array_equal(stored["flat"], flat)
            np.testing.assert_array_equal(stored["target"], target)
            ref = {arm: stored[arm] for arm in ARMS}
        frame_scores = {key: np.empty(len(flat), dtype=np.float32) for key in models}
        frame_pred = {key: np.empty(len(flat), dtype=np.uint8) for key in models}
        for start in range(0, len(flat), 4096):
            chunk = slice(start, start + 4096)
            inds = idx[chunk]
            image = interpolate(grid, lookup[inds], weight[inds])
            logits = torch.stack([model(image, terrain[chunk]) for model in models.values()])
            pred = logits.argmax(2).to(torch.uint8).cpu().numpy()
            score = (logits[:, :, 1] - logits[:, :, [0, 2, 3]].amax(2)).cpu().numpy()
            for n, key in enumerate(models):
                frame_pred[key][chunk] = pred[n]
                frame_scores[key][chunk] = score[n]
        for key in models:
            if key[0] == 2411:
                np.testing.assert_array_equal(frame_pred[key], ref[key[1]])
            matrices[key] += confusion(y, frame_pred[key][keep])
            margin = frame_scores[key][keep]
            assert np.isfinite(margin).all()
            ids = frame_pred[key][keep] == 1
            assert (margin[ids] >= 0).all() and (margin[~ids] <= 0).all()
            margins[key].append(margin)
        if (i + 1) % 50 == 0 or i + 1 == len(rows):
            print("southern frames", i + 1, "/", len(rows), flush=True)
    for (seed, arm), cm in matrices.items():
        np.testing.assert_array_equal(cm, archive["runs"][str(seed)][arm]["all"]["confusion"])
    truth, dual = np.concatenate(labels), np.concatenate(dual_mask)
    matched = {}
    for scope, support in (("all", slice(None)), ("dual", dual)):
        y = truth[support]
        old_scope = "all" if scope == "all" else "both_classes_same_frame"
        scores = {}
        for key, chunks in margins.items():
            seed, arm = key
            vals = np.concatenate(chunks)[support]
            by_truth = [np.sort(vals[y == i]) for i in range(4)]
            default = metrics(np.array(archive["runs"][str(seed)][arm][old_scope]["confusion"]))
            assert [len(v) for v in by_truth] == default["support"]
            thresholds = {f"{r:.2f}": math.ceil(len(by_truth[1]) * r) for r in RECALLS}
            thresholds["camera_default_recall"] = archive["runs"][str(seed)]["camera"][old_scope]["road_tp"]
            points = {name: operating_point(by_truth, n) for name, n in thresholds.items()}
            scores.setdefault(str(seed), {})[arm] = dict(default=default, operating_points=points,
                road_vs_blocked_auc=road_auc(by_truth[1], by_truth[3]), zero_margins=int((vals == 0).sum()))
        matched[scope] = dict(support=np.bincount(y, minlength=4).tolist(), runs=scores)
    result = dict(seeds=SEEDS, north_used=False, weight_lock_sha256=digest(HERE / "weights_lock.json"),
        baseline_scores_sha256=digest(HERE / "scores.json"), frames=len(rows),
        score="road logit minus the largest of the three other logits",
        decision="road when score >= chosen threshold; all ties included",
        scope="Retrospective southern operating curves, fitted and measured on the same scope; no new weights.",
        validation_checks=dict(all_nine_default_confusions_reproduced=True, seed2411_all_pixel_predictions_reproduced=True),
        cohorts=matched)
    save(OUT / "road_operating_points.json", result)
    print("Reproduced all nine original confusion matrices and seed 2411 pixel predictions.", flush=True)


if __name__ == "__main__":
    main()
