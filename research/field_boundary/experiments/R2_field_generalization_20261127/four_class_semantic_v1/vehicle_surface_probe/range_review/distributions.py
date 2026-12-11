"""Exact physical ranges, tail percentiles and overlap on frozen southern measured locations."""
from pathlib import Path
import sys

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))

from diagnose_inputs import HERE, W, digest, inputs, read, rows, save, targets
from diagnose_surfaces import FEATURES, overlap

PRIMARY = {k: v["histogram_width"] for k, v in FEATURES.items()}
PRIMARY["reflectivity_std"] = 5.0
VALID = {"ground_z_m": "ground_valid", "hag_m": "ground_valid", "ground_fit_rmse_m": "ground_valid",
         "roughness_m": "roughness_valid"}
FIELDS = (*PRIMARY, "range_m", "vehicle_z_m", "density_per_m2", "ground_z_m",
          "ground_fit_rmse_m", "ground_support_cells")
GROUPS = ("crop", "road", "harvested", "blocked", "road_camera_road",
          "blocked_camera_road", "blocked_camera_blocked")
QA, QB = "road_camera_road", "blocked_camera_road"
PAIRS = (("road", "blocked"), (QA, QB), ("road", "harvested"), ("harvested", "crop"))
P = np.array([0, 1, 5, 25, 50, 75, 95, 99, 100])
NAMES = ("min", "p01", "p05", "p25", "p50", "p75", "p95", "p99", "max")


def collect():
    records = rows("validation")
    labels = targets()
    edges = read(HERE / "diagnose_density.json")["density_tertiles_per_m2"]
    dtype = [(k, "f4") for k in FIELDS]
    dtype += [("y", "u1"), ("cam", "u1"), ("dual", "?"), ("interior", "?"), ("stratum", "u1"),
              ("frame", "u2"), ("flat", "i4")]
    kernel = np.ones((7, 7), dtype=np.uint8)
    parts = []
    for i, rec in enumerate(records):
        flat, geom, y, preds = inputs(rec["sample_id"], labels[i])
        keep = y < 4
        part = np.empty(int(keep.sum()), dtype=dtype)
        part["frame"], part["flat"], part["y"], part["cam"] = i, flat[keep], y[keep], preds["camera"][keep]
        part["dual"] = (y == 1).any() and (y == 3).any()
        interior = np.zeros(labels[i].shape, dtype=bool)
        for cls in range(4):
            interior |= cv2.erode((labels[i] == cls).astype(np.uint8), kernel,
                                  borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        part["interior"] = interior.ravel()[flat[keep]]
        part["stratum"] = (3 * np.searchsorted([10., 20.], geom["range_m"][keep], side="right") +
                           np.searchsorted(edges, geom["density_per_m2"][keep], side="right"))
        for k in FIELDS:
            vals = geom[k][keep]
            assert np.isfinite(vals).all()
            if k in VALID:
                flag = geom[VALID[k]][keep]
                assert np.isin(flag, [0, 1]).all() and np.all(vals[flag == 0] == 0)
                vals[flag == 0] = np.nan
            part[k] = vals
        parts.append(part)
    return np.concatenate(parts), records


def masks(data):
    y, cam = data["y"], data["cam"]
    return dict(zip(GROUPS, (y == 0, y == 1, y == 2, y == 3, (y == 1) & (cam == 1),
                             (y == 3) & (cam == 1), (y == 3) & (cam == 3))))


def describe(sorted_data, total):
    n = len(sorted_data)
    result = dict(eligible=total, valid=n, unavailable=total-n)
    if not n:
        return {**result, **dict.fromkeys(NAMES), "mean": None, "sd": None}
    # Linear empirical quantiles, using the original measurement scale.
    idx = P / 100 * (n - 1)
    low, high = np.floor(idx).astype(int), np.ceil(idx).astype(int)
    lo = sorted_data[low].astype("f8")
    vals = lo + (sorted_data[high].astype("f8") - lo) * (idx - low)
    return {**result, **dict(zip(NAMES, vals.tolist())),
            "mean": float(np.mean(sorted_data, dtype="f8")), "sd": float(np.std(sorted_data, dtype="f8"))}


def witness(data, indices, records):
    examples = []
    for idx in indices:
        row = data[idx]
        rec = records[row["frame"]]
        y, x = divmod(int(row["flat"]), W)
        examples.append(dict(sample_id=rec["sample_id"], session=rec["session"], x=x, y=y,
                             range_m=float(row["range_m"])))
    return dict(min=examples[0], max=examples[1])


def ecdf(arrays, details, discrete):
    focus = ("road", "blocked", QA, QB)
    plots = {}
    for key in ("full", "central"):
        if key == "full":
            lo, hi = min(details[g]["min"] for g in focus), max(details[g]["max"] for g in focus)
        else:
            lo, hi = details[QA]["p05"], details[QA]["p95"]
        base = np.arange(np.ceil(lo), np.floor(hi) + 1) if discrete else np.linspace(lo, hi, 601)
        grid = np.unique(np.r_[lo, base, hi, [details[g][q] for g in focus for q in NAMES
                                                          if lo <= details[g][q] <= hi]])
        plots[key] = dict(x=grid.tolist(), cdf={g: (arrays[g].searchsorted(grid, side="right") /
                                                    len(arrays[g])).tolist() for g in focus})
    return plots


def summarize(data, records, fields, with_witness=False, with_ecdf=False):
    groups = masks(data)
    summary, distribution_curves = {}, {}
    for k in fields:
        values = data[k]
        finite = np.isfinite(values)
        details, arrays = {}, {}
        for g, group in groups.items():
            ix = np.flatnonzero(group & finite)
            raw = values[ix]
            arrays[g] = arr = np.sort(raw)
            obj = describe(arr, int(group.sum()))
            if with_witness and len(raw):
                obj["extrema_examples"] = witness(data, ix[[np.argmin(raw), np.argmax(raw)]], records)
            details[g] = obj
        feature = {"groups": details}
        if k in PRIMARY:
            pair_stats = {}
            for a, b in PAIRS:
                first, second = arrays[a], arrays[b]
                if not len(first) or not len(second):
                    pair_stats[a + "__" + b] = None
                    continue
                pair = overlap(first, second, PRIMARY[k])
                lo, hi = details[a]["p05"], details[a]["p95"]
                n_in = int(np.searchsorted(second, hi, side="right") - np.searchsorted(second, lo, side="left"))
                pair.update(second_in_first_p05_p95=n_in, fraction_second_in_first_p05_p95=n_in / len(second))
                pair_stats[a + "__" + b] = pair
            feature["pairs"] = pair_stats
            if with_ecdf:
                distribution_curves[k] = ecdf(arrays, details, discrete=k == "reflectivity")
        summary[k] = feature
    return summary, distribution_curves


def matched(by_stratum):
    result = {}
    for k in PRIMARY:
        result[k] = {}
        for first, second in PAIRS:
            key = first + "__" + second
            rows = [z[k]["pairs"][key] for z in by_stratum.values() if z[k]["pairs"][key]]
            weight = sum(r["weight"] for r in rows)
            result[k][key] = dict(common_strata=len(rows), matched_count_per_group=weight,
                **{name: sum(r["weight"] * r[name] for r in rows) / weight if weight else None
                   for name in ("histogram_overlap", "prob_second_larger_half_ties", "fraction_second_in_first_p05_p95")})
    return result


def verify(summary, reference, matched_rows):
    for feat in FEATURES:
        previous = reference["all_points"][feat]["groups"]
        for name, old in previous.items():
            new = summary[feat]["groups"][name]
            assert new["eligible"] == old["eligible"] and new["valid"] == old["valid"]
            np.testing.assert_allclose([new[k] for k in ("p25", "p50", "p75")],
                                       [old[k] for k in ("q25", "median", "q75")], rtol=1e-6, atol=1e-7)
        for pair, res in matched_rows[feat].items():
            if pair not in reference["matched"][feat]:
                continue
            for metric in ("histogram_overlap", "prob_second_larger_half_ties"):
                np.testing.assert_allclose(res[metric], reference["matched"][feat][pair][metric], atol=1e-12)


def main():
    data, records = collect()
    totals = read(HERE / "scores.json")["runs"]["2411"]["camera"]["all"]
    assert np.bincount(data["y"], minlength=4).tolist() == totals["support"]
    assert len(data) == totals["total"]
    old_path = HERE / "diagnose_distributions.json"
    old = read(old_path)
    frames = np.unique(data["frame"])
    out = dict(frames=len(records), frames_with_support=len(frames), support=totals["support"],
               southern_measured_labeled=len(data), conditional_seed=2411, north_used=False,
               units="Raw feature cache before training standardization or clipping; flags exclude failed fits.",
               percentiles=P.tolist(), class_order=["crop", "road", "harvested", "blocked"],
               histogram_width=PRIMARY, source_archive_sha256=digest(old_path), cohorts={}, sessions={})
    curves = {}
    for cohort, select in (("all", slice(None)), ("dual", data["dual"])):
        selected = data[select]
        summary, curves[cohort] = summarize(selected, records, FIELDS, with_witness=True, with_ecdf=True)
        strata = {str(i): summarize(selected[selected["stratum"] == i], records, PRIMARY)[0] for i in range(9)}
        adjusted = matched(strata)
        verify(summary, old["cohorts"][cohort], adjusted)
        out["cohorts"][cohort] = dict(summary=summary, strata=strata, matched=adjusted,
                                      frames_with_support=int(len(np.unique(selected["frame"]))))
        print(cohort, len(selected), "ranges and legacy quartiles verified", flush=True)
    names = np.array([r["session"] for r in records])
    for name in np.unique(names):
        session_frames = np.flatnonzero(names == name)
        take = np.isin(data["frame"], session_frames)
        result, _ = summarize(data[take], records, PRIMARY)
        out["sessions"][str(name)] = dict(frames=len(session_frames), summary=result)
    out["annotation_zones"] = {}
    for name, zone in (("interior", data["interior"]), ("edge", ~data["interior"])):
        result, _ = summarize(data[zone], records, PRIMARY)
        out["annotation_zones"][name] = result
    for feat in PRIMARY:
        for g in GROUPS:
            valid = sum(z[feat]["groups"][g]["valid"] for z in out["annotation_zones"].values())
            assert valid == out["cohorts"]["all"]["summary"][feat]["groups"][g]["valid"]
    save(OUT / "feature_ranges.json", out)
    save(OUT / "feature_cdf.json", curves)
    print("southern points", len(data), "sessions", len(out["sessions"]), flush=True)


if __name__ == "__main__":
    main()
