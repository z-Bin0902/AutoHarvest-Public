"""Validation distributions matched by measured range and training-set density tertiles."""
import argparse

import numpy as np

from diagnose_inputs import HERE, digest, read, rows, save, targets, inputs

PLAN_PATH = HERE / "diagnose_plan.json"
PLAN = read(PLAN_PATH)
FEATURES = PLAN["continuous_features"]
PAIRS = [("road", "blocked"), ("road_camera_road", "blocked_camera_road"),
         ("blocked_camera_road", "blocked_camera_blocked")]


def train_density():
    parts = []
    for r in rows("train"):
        with np.load(HERE / "terrain_cache" / (r["sample_id"] + ".npz"), allow_pickle=False) as z:
            d = z["density"]
            assert np.isfinite(d).all() and (d >= 0).all() and d.shape == z["flat"].shape
            parts.append(d)
    values = np.concatenate(parts)
    edges = np.quantile(values, [1/3, 2/3]).tolist()
    assert edges[0] < edges[1]
    return {"training_frames": len(parts), "training_measured_pixels": len(values),
            "density_tertiles_per_m2": edges, "distance_edges_m": [10, 20],
            "plan_sha256": digest(PLAN_PATH)}


def collect(edges):
    dtype = [("stratum", "u1"), ("is_dual", "?"), ("target", "u1"), ("camera", "u1")]
    dtype += [(k, "f4") for k in FEATURES]
    targets_all = targets()
    data, counts = [], []
    for i, row in enumerate(rows("validation")):
        sid = row["sample_id"]
        flat, geom, y, pred = inputs(sid, targets_all[i])
        has = [(y == k).sum().item() for k in [1, 3]]
        dual = min(has) > 0
        keep = (y == 1) | (y == 3)
        selected = np.empty(int(keep.sum()), dtype=dtype)
        dist, density = geom["range_m"], geom["density_per_m2"]
        assert np.all(np.isfinite(dist) & (dist >= 0) & np.isfinite(density) & (density >= 0))
        selected["stratum"] = (np.searchsorted([10, 20], dist[keep], side="right") * 3
                               + np.searchsorted(edges, density[keep], side="right"))
        selected["is_dual"], selected["target"], selected["camera"] = dual, y[keep], pred["camera"][keep]
        for feature, config in FEATURES.items():
            values = geom[feature][keep].copy()
            assert np.isfinite(values).all()
            if config["valid"]:
                values[geom[config["valid"]][keep] == 0] = np.nan
            selected[feature] = values
        data.append(selected)
        error = (y == 3) & (pred["camera"] == 1)
        counts.append(dict(sample_id=sid, session=row["session"], dual=bool(dual), support=len(flat),
                           road=has[0], blocked=has[1], camera_blocked_as_road=int(error.sum()),
                           lidar_correct_on_these=int(((pred["lidar"] == 3) & error).sum()),
                           joint_correct_on_these=int(((pred["joint"] == 3) & error).sum())))
    return np.concatenate(data), counts


def groups(y, cam):
    return {"road": y == 1, "blocked": y == 3, "road_camera_road": (y == 1) & (cam == 1),
            "blocked_camera_road": (y == 3) & (cam == 1), "blocked_camera_blocked": (y == 3) & (cam == 3)}


def overlap(a, b, width):
    if not len(a) or not len(b):
        return None
    lower = np.searchsorted(a, b, side="left")
    upper = np.searchsorted(a, b, side="right")
    rank = (lower.sum(dtype="float64") + upper.sum(dtype="float64")) / (2*len(a)*len(b))
    af = np.floor(a.astype("float64") / width).astype(np.int64)
    bf = np.floor(b.astype("float64") / width).astype(np.int64)
    bottom, top = min(af[0], bf[0]), max(af[-1], bf[-1])
    ap = np.bincount(af-bottom, minlength=top-bottom+1) / len(a)
    bp = np.bincount(bf-bottom, minlength=top-bottom+1) / len(b)
    return {"histogram_overlap": float(np.minimum(ap, bp).sum()),
            "prob_second_larger_half_ties": float(rank),
            "weight": min(len(a), len(b))}


def describe(data):
    grouped = groups(data["target"], data["camera"])
    results = {}
    for feature, config in FEATURES.items():
        arrays, details = {}, {}
        for name, select in grouped.items():
            a = data[feature][select]
            n = len(a)
            a = np.sort(a[np.isfinite(a)])
            arrays[name] = a
            record = {"eligible": n, "valid": len(a), "q25": None, "median": None, "q75": None, "iqr": None}
            if len(a):
                q1, q2, q3 = np.quantile(a, [.25, .5, .75])
                record.update(q25=float(q1), median=float(q2), q75=float(q3), iqr=float(q3-q1))
            details[name] = record
        pairs = {a+"__"+b: overlap(arrays[a], arrays[b], config["histogram_width"]) for a, b in PAIRS}
        results[feature] = {"groups": details, "pairs": pairs}
    return results


def stratified(data):
    table = {str(i): describe(data[data["stratum"] == i]) for i in range(9)}
    adjusted = {}
    for k in FEATURES:
        adjusted[k] = {}
        for a, b in PAIRS:
            name = a + "__" + b
            available = [v[k]["pairs"][name] for v in table.values() if v[k]["pairs"][name]]
            weight = sum(v["weight"] for v in available)
            merged = {"common_strata": len(available), "matched_count_per_group": weight}
            for metric in ("histogram_overlap", "prob_second_larger_half_ties"):
                merged[metric] = sum(v["weight"] * v[metric] for v in available) / weight if weight else None
            adjusted[k][name] = merged
    return {"all_points": describe(data), "by_stratum": table, "matched": adjusted}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--density-only", action="store_true")
    args = parser.parse_args()
    density_file = HERE / "diagnose_density.json"
    if args.density_only or not density_file.exists():
        save(density_file, train_density())
    if args.density_only:
        return
    density = read(density_file)
    assert density["plan_sha256"] == digest(PLAN_PATH)
    data, counts = collect(density["density_tertiles_per_m2"])
    out = {"density": density, "range_density_index": "3 × 距离档编号 + 密度档编号，编号 0/1/2 从小到大。",
           "groups": {"road": "真道路", "blocked": "真不可通行", "road_camera_road": "真道路判道路",
                      "blocked_camera_road": "真不可通行判道路", "blocked_camera_blocked": "真不可通行判不可通行"},
           "pair_order": "键 A__B 中概率为随机 B 数值大于 A 的概率，平局计半。",
           "per_frame": counts, "cohorts": {}}
    for key, keep in [("all", slice(None)), ("dual", data["is_dual"])]:
        selected = counts if key == "all" else [r for r in counts if r["dual"]]
        sums = {k: sum(r[k] for r in selected) for k in ("support","road","blocked","camera_blocked_as_road",
                                                          "lidar_correct_on_these","joint_correct_on_these")}
        out["cohorts"][key] = {"frame_count": len(selected), "counts": sums, **stratified(data[keep])}
        print(key, len(selected), sums, flush=True)
    save(HERE / "diagnose_distributions.json", out)


if __name__ == "__main__":
    main()
