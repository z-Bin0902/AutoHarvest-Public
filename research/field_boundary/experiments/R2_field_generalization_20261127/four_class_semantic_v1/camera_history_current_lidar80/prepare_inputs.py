"""Rebuild the current-sweep-only point fields and independently certify the targets."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import sys

import cv2
import numpy as np

from study import (H, W, HERE, LOCK, RELEASE, ROLES, ROOT, WORKING, digest,
                   read, rows, save_array, save_json, utc)

sys.path.insert(0, str(ROOT.parent / "code"))
from prepare_cache import nearest_graph

POINTS = HERE / "points"
TARGETS = HERE / "targets"
CHANNELS = [3, 4, 5, 6, 7, 8, 10, 11, 13, 14, 15]


def current_points(row):
    directory = RELEASE / row["frame_dir"]
    with np.load(directory / "fusion.npz", allow_pickle=False) as source:
        uv = (source["uv"] + .5) * [416 / 1624, 318 / 1240] - .5 + [0, 1]
        chosen, point_to_patch, patch_to_point = nearest_graph(uv, source["source_index"])
        differences = source["scan_delta"][chosen] / np.array([3, 1, 64], np.float32)
        features = np.column_stack((
            np.clip(source["xyz"][chosen] / 25., -2., 2.), source["range_m"][chosen] / 50.,
            np.log1p(np.maximum(0., source["intensity"][chosen])) / np.log(257.),
            np.clip(differences[:, :, [0, 2]], -3, 3).reshape(len(chosen), 4),
            source["scan_valid"][chosen])).astype(np.float16)
    with np.load(WORKING / row["cache_file"], allow_pickle=False) as archived:
        assert np.array_equal(features, archived["point"][:, CHANNELS]), row["sample_id"]
        assert np.array_equal(point_to_patch, archived["point_to_patch"])
        assert np.array_equal(patch_to_point, archived["patch_to_point"])
    assert features.shape == (len(chosen), 11) and np.isfinite(features).all()
    return features, point_to_patch, patch_to_point, read(directory / "record.json")["motion_method"]


def targets(role):
    if role == "test":
        locked = read(HERE / "评测权重锁定.json")
        assert len(locked["models"]) == 6
    rr = rows(role)
    def load(row):
        semantic = cv2.imread(str(RELEASE / row["frame_dir"] / "semantic.png"), cv2.IMREAD_UNCHANGED)
        assert semantic.shape == (1240, 1624) and semantic.dtype == np.uint8
        label = np.full((H, W), 255, np.uint8)
        label[1:-1] = cv2.resize(semantic, (W, H - 2), interpolation=cv2.INTER_NEAREST_EXACT)
        with np.load(WORKING / row["cache_file"], allow_pickle=False) as z:
            assert np.array_equal(label, z["sem"]), row["sample_id"]
        return label
    with ThreadPoolExecutor(max_workers=4) as pool:
        labels = np.stack(list(pool.map(load, rr)))
    counts = sum(np.bincount(im.ravel(), minlength=256) for im in labels)
    assert not counts[4:255].any()
    if role != "test":
        assert counts[[0, 1, 2, 3, 255]].tolist() == LOCK["splits"][role]["working_resolution_label_counts"]["pixels_by_id"]
    TARGETS.mkdir(exist_ok=True)
    path = TARGETS / f"{role}.npy"
    save_array(path, labels)
    save_json(path.with_suffix(".json"), dict(frames=len(rr), class_pixels=counts[:4].tolist(),
              ignored=int(counts[255]), sha256=digest(path), utc=utc()))


def main():
    cv2.setNumThreads(1)
    POINTS.mkdir(exist_ok=True)
    for role in ROLES:
        rr = rows(role)
        with ThreadPoolExecutor(max_workers=4) as pool:
            packs = list(pool.map(current_points, rr))
        lengths = np.array([len(p[0]) for p in packs], np.int32)
        manifest = {}
        for name, array in (("length", lengths), ("patch_to_point", np.stack([p[2] for p in packs]))):
            path = POINTS / f"{role}_{name}.npy"
            save_array(path, array)
            manifest[name] = digest(path)
        for index, name, fill in [(0, "point", 0), (1, "point_to_patch", -1)]:
            array = np.full((len(rr), lengths.max(), packs[0][index].shape[-1]), fill, packs[0][index].dtype)
            for i, p in enumerate(packs):
                array[i, :lengths[i]] = p[index]
            path = POINTS / f"{role}_{name}.npy"
            save_array(path, array)
            manifest[name] = digest(path)
        save_json(POINTS / f"{role}.json", dict(files=manifest, total=int(lengths.sum()),
                  motion_methods=dict(Counter(p[3] for p in packs)), release_comparison="bitwise equal", frames=len(rr)))
        if role != "test":
            targets(role)
        print("current points certified", role, len(rr), int(lengths.sum()), flush=True)


if __name__ == "__main__":
    main()
