"""Frozen October inference on the November manifests, with separately identified readouts."""
import argparse
import itertools
import time

import numpy as np
import torch
import torch.nn.functional as F

from legacy_paths import HERE, PAPER, GRAPH_CACHE, sha, rows, read, save, checkpoint
from seal import make_seal
from fusion_models import FusionModel, projection_grid
from point_inputs import load_points

GROUP_SIZE = 4


def wait_file(path):
    while not path.exists():
        time.sleep(2)


def matrix(target, pred):
    ok = target < 4
    assert target.shape == pred.shape and np.all(pred[ok] < 4)
    return np.bincount(4 * target[ok].astype(np.int64) + pred[ok],
                       minlength=16).reshape(4, 4).tolist()


def gpu(array):
    return torch.from_numpy(np.ascontiguousarray(array)).cuda()


def fused_predictions(model, image, sample):
    n = len(sample["xyz"])
    h, w = sample["shape"]
    grid, valid = projection_grid(sample["pixel"], sample["visible"], w, h, sample["box"])
    np.testing.assert_array_equal(valid, sample["visible"])
    grid, valid_gpu = gpu(grid), gpu(valid)
    path = GRAPH_CACHE / (sample["sample_id"] + ".npz")
    wait_file(path)
    with np.load(path, allow_pickle=False) as archive:
        assert int(archive["n"]) == n
        indices = archive["indices"]
        levels = {"coords": 4, "groups": 3, "neighbors": 4, "interp": 3, "weights": 3}
        arrays = {k: [archive[f"{k}_{level}"] for level in range(count)] for k, count in levels.items()}
    np.testing.assert_array_equal(arrays["coords"][0][:, :4, 2], sample["xyz"][indices[:, :4], 2])
    probs = np.zeros((n, 4), np.float64)
    votes = np.bincount(indices.reshape(-1), minlength=n)
    assert np.all(votes > 0)
    for i in range(0, len(indices), GROUP_SIZE):
        batch = slice(i, i + GROUP_SIZE)
        ix = indices[batch]
        ids = gpu(ix.astype(np.int64))
        graph = {key: [gpu(a[batch]).long() if a.dtype.kind in "iu" else gpu(a[batch]) for a in values]
                 for key, values in arrays.items()}
        point_feat, point_logit = model.point_forward(graph)
        logits = model.fuse(image.expand(len(ix), -1, -1, -1), point_feat, point_logit,
                            grid[ids], valid_gpu[ids])
        # Sum each source point's class probabilities over all of its original graph votes.
        np.add.at(probs, ix.reshape(-1), logits.softmax(-1).cpu().numpy().reshape(-1, 4))
    probs /= votes[:, None]
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1), 1, atol=1e-5)
    return probs.argmax(1).astype(np.uint8), grid


def infer_frame(model, features, times, sample, target):
    image, rgb_logits = model.image_forward(gpu(features), gpu(times))
    fused, grid = fused_predictions(model, image, sample)
    left, top, w, h = sample["box"]
    content = rgb_logits[:, :, top:top + h, left:left + w]
    rgb = np.zeros(target.shape, np.uint8)
    rgb[1:-1] = F.interpolate(content, (318, 416), mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
    # The old RGB auxiliary head also admits a prediction at each projected laser return.
    rgb_points = F.grid_sample(rgb_logits, grid[None, :, None], align_corners=False,
                               mode="bilinear").argmax(1)[0, :, 0].cpu().numpy().astype(np.uint8)
    ids = sample["visible_pixel_ids"]
    x, y = sample["work_xy"][ids].T
    assert len(np.unique(y * 416 + x)) == len(ids)
    overlay = rgb.copy()
    overlay[y, x] = fused[ids]
    # All pixels with a laser prediction are chosen using geometry alone. Only scoring reads labels.
    ptruth = sample["labels"]
    assert np.all(sample["visible"][ptruth < 4])
    np.testing.assert_array_equal(target, sample["work_labels"])
    return {"point_fused": matrix(ptruth, fused), "point_rgb": matrix(ptruth, rgb_points),
            "full_rgb": matrix(target, rgb), "full_overlay": matrix(target, overlay),
            "supported_fused": matrix(target[y, x], fused[ids]), "supported_rgb": matrix(target[y, x], rgb[y, x])}


def history_agrees(cached, marker):
    index = read(marker)
    if not index["complete"]:
        return cached["status"] == "incomplete_five_frames" and cached["reason"].endswith(index["reason"])
    if cached["status"] != "scored":
        return False
    stamps = np.array([frame["stamp_ns"] for frame in index["frames"]], dtype=np.int64)
    relative = ((stamps - stamps[-1]).astype(np.float64) / 1e9).astype(np.float32)
    return cached["time_offsets_s"] == relative.tolist()


def evaluate(variant, role, seal, cap=None):
    from image_features import load_sequence, IncompleteClip

    records = rows(role)
    target_folder = PAPER / "camera_history_current_lidar80/targets"
    target_path = target_folder / (role + ".npy")
    assert sha(target_path) == read(target_path.with_suffix(".json"))["sha256"]
    targets = np.load(target_path, mmap_mode="r")
    assert targets.shape == (len(records), 320, 416)
    model = FusionModel(temporal=variant == "temporal")
    ckpt = torch.load(checkpoint(variant), map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == seal["models"][variant]["epoch"]
    model.load_state_dict(ckpt["model"], strict=True)
    model.cuda().eval()
    output_dir = HERE / "frames" / variant / role
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, record in enumerate(itertools.islice(records, cap)):
        sid = record["sample_id"]
        output = output_dir / (sid + ".json")
        marker = HERE / "image_cache" / ("current" if variant == "single" else "temporal") / (sid + ".json")
        wait_file(marker)
        if output.is_file():
            cached = read(output)
            assert cached["weights_sha256"] == seal["models"][variant]["sha256"] and cached["sample_id"] == sid
            if history_agrees(cached, marker):
                continue
        result = {"sample_id": sid, "session": record["session"], "variant": variant, "role": role,
                  "weights_sha256": seal["models"][variant]["sha256"]}
        try:
            features, relative = load_sequence(sid, temporal=variant == "temporal")
        except IncompleteClip as error:
            assert variant == "temporal"
            result.update(status="incomplete_five_frames", reason=str(error))
        else:
            assert len(relative) == (5 if variant == "temporal" else 1) and relative[-1] == 0
            if variant == "temporal":
                assert np.all(np.diff(relative) > 0)
            sample = load_points(record)
            confusions = infer_frame(model, features, relative, sample, targets[i])
            result.update(status="scored", time_offsets_s=relative.tolist(), confusion=confusions,
                          selected_points=len(sample["xyz"]), visible_points=int(sample["visible"].sum()))
        save(output, result)
        if (i + 1) % 20 == 0 or i in (0, len(records)-1):
            print(f"{variant} {role} {i+1}/{len(records)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["single", "temporal", "both"], default="both")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    seal = read(HERE / "权重锁定.json")
    assert make_seal() == seal
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    variants = ("single", "temporal") if args.variant == "both" else (args.variant,)
    with torch.inference_mode():
        for variant in variants:
            for role in ("validation", "test"):
                evaluate(variant, role, seal, args.limit)
