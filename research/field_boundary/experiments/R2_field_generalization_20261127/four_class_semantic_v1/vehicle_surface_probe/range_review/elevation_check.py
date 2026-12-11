"""Southern road and harvested roughness by range and estimated elevation relative to the tracks."""
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))

from diagnose_inputs import HERE, digest, read, rows, save, targets
from terrain import (COL, ORIGIN, RELEASE, ROT, STATS_RADIUS, STEP, choose_pixels, features_from_points,
                     fetch_sum, moments, neighborhoods, plane_from_moments)

CLASSES = {"road": 1, "harvested": 2}
RANGES = ("under10", "10to20", "20plus")
QUANTILES = (0., .05, .5, .95, 1.)
FIELDS = [("cls", "u1"), ("frame", "u2"), ("distance", "f4"), ("rough", "f4"),
          ("body_ground", "f4"), ("level_ground", "f4"), ("level_point", "f4"),
          ("hag", "f4"), ("mixed", "?"), ("known_share", "f8"), ("matched_raw", "f8"), ("flattened", "f8")]


def fit_neighborhood(xyz, z, cells, near, selected):
    x, y = xyz[selected, :2].T
    values = moments(x, y, z[selected])
    groups = cells[selected]
    s = [fetch_sum(np.bincount(groups, weights=v, minlength=len(near)), near) for v in values]
    _, _, _, rms, ok, _, _ = plane_from_moments(s, min_n=12)
    return rms, ok, s[0]


def frame_data(i, row, mask):
    sid = row["sample_id"]
    record = read(RELEASE / row["frame_dir"] / "record.json")
    assert record["sample_id"] == sid and record["camera_stamp_ns"] == row["camera_stamp_ns"]
    with np.load(HERE / "terrain_cache" / (sid + ".npz"), allow_pickle=False) as cache:
        flat, ids, cached = cache["flat"], cache["source_index"], cache["features"]
        assert list(cache["columns"]) == COL
    with np.load(RELEASE / row["frame_dir"] / "fusion.npz", allow_pickle=False) as f:
        source, uv, pts, depth, refl, dist = [f[k] for k in ("source_index", "uv", "xyz", "depth_m", "intensity", "range_m")]
        pose = bool(f["gravity_valid"])
        assert pose == bool(f["pose_valid"]) == record["has_gravity"] == ("T_world_lidar" in f)
        if pose:
            rotation = f["T_world_lidar"][:3, :3]
            np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=1e-6)
            up = rotation[2] @ ROT.T
            assert up[2] > 0
    actual_flat, idx = choose_pixels(source, uv, depth, pts[:,2], refl)
    np.testing.assert_array_equal(actual_flat, flat)
    np.testing.assert_array_equal(source[idx], ids)
    cols = {name: j for j, name in enumerate(COL)}
    truth = mask.ravel()[flat]
    eligible = np.isin(truth, list(CLASSES.values())) & (cached[:,cols["roughness_valid"]] > 0)
    result = np.empty(int(eligible.sum()), dtype=FIELDS)
    if not len(result):
        return result, pose, np.zeros(3)
    full = features_from_points(pts, refl, dist, np.arange(len(pts)))
    np.testing.assert_array_equal(full[idx], cached)
    xyz = pts.astype("f8") @ ROT.T + ORIGIN
    xy = np.floor(xyz[:, :2] / STEP).astype("i4")
    occupied, cells = np.unique(xy, axis=0, return_inverse=True)
    cells = cells.reshape(-1)
    near, _ = neighborhoods(occupied, STATS_RADIUS)
    rep_cells = cells[idx]
    chosen = idx[eligible]
    c = cells[chosen]
    x, y, z = xyz.T
    rms, ok, n = fit_neighborhood(xyz, z, cells, near, slice(None))
    assert ok[c].all()
    np.testing.assert_array_equal(rms[c].astype("f4"), cached[eligible, cols["roughness_m"]])
    max_delta = []
    for altered in (z + 1, z - 1, z + 0.10*x - 0.05*y):
        adjusted, new_ok, _ = fit_neighborhood(xyz, altered, cells, near, slice(None))
        np.testing.assert_array_equal(new_ok[c], ok[c])
        max_delta.append(float(np.max(np.abs(adjusted[c] - rms[c]))))

    g_valid = full[:,cols["ground_valid"]] > 0
    g = full[:,cols["ground_z_m"]].astype("f8")
    raw_matched, ok_matched, nm = fit_neighborhood(xyz, z, cells, near, g_valid)
    reduced, ok_reduced, n_reduced = fit_neighborhood(xyz, z - g, cells, near, g_valid)
    np.testing.assert_array_equal(ok_reduced, ok_matched)
    np.testing.assert_array_equal(n_reduced, nm)
    same = (nm[c] == n[c]) & ok_matched[c]
    np.testing.assert_allclose(raw_matched[c][same], rms[c][same], atol=1e-7, rtol=0)
    result["frame"], result["cls"] = i, truth[eligible]
    result["rough"], result["distance"] = cached[eligible,cols["roughness_m"]], dist[chosen]
    result["body_ground"] = np.where(g_valid[chosen], g[chosen], np.nan)
    result["hag"] = np.where(g_valid[chosen], full[chosen,cols["hag_m"]], np.nan)
    result["level_ground"], result["level_point"] = np.nan, np.nan
    if pose:
        ground_xyz = xyz[chosen].copy()
        ground_xyz[:,2] = g[chosen]
        result["level_ground"] = np.where(g_valid[chosen], ground_xyz @ up, np.nan)
        result["level_point"] = xyz[chosen] @ up
        # Cross-check against a direct transformation of the LiDAR-frame positions around the track origin.
        origin_in_lidar = -ROT.T @ ORIGIN
        np.testing.assert_allclose(result["level_point"], (pts[chosen] - origin_in_lidar) @ rotation[2],
                                   rtol=1e-6, atol=1e-6)
    result["known_share"] = nm[c] / n[c]
    result["matched_raw"] = np.where(ok_matched[c], raw_matched[c], np.nan)
    result["flattened"] = np.where(ok_matched[c], reduced[c], np.nan)
    for value in CLASSES.values():
        mixed_rep = (truth != value) & (truth < 4)
        count = fetch_sum(np.bincount(rep_cells[mixed_rep], minlength=len(near)), near)
        which = result["cls"] == value
        result["mixed"][which] = count[c[which]] > 0
    return result, pose, np.array(max_delta)


def quantiles(v):
    v = v[np.isfinite(v)]
    return [float(a) for a in np.quantile(v, QUANTILES)] if len(v) else [None]*len(QUANTILES)


def describe(d, threshold):
    h = d["level_ground"]
    tail = d["rough"] >= threshold
    return dict(n=len(d), frames=len(np.unique(d["frame"])), n_above_all_class_p95=int(tail.sum()),
                mixed=int(d["mixed"].sum()), mixed_in_tail=int(d["mixed"][tail].sum()),
                n_level_ground=int(np.isfinite(h).sum()), roughness_m=quantiles(d["rough"]),
                level_ground_m=quantiles(h), range_m=quantiles(d["distance"]))


def flatten_check(d):
    result = {}
    for name, coverage in (("all_returns", 1.), ("at_least_80pct", .8)):
        usable = (d["known_share"] >= coverage) & np.isfinite(d["matched_raw"])
        v = d[usable]
        result[name] = dict(n=len(v), frames=len(np.unique(v["frame"])), raw_m=quantiles(v["matched_raw"]),
                            after_ground_subtraction_m=quantiles(v["flattened"]),
                            paired_after_minus_raw_m=quantiles(v["flattened"] - v["matched_raw"]))
    return result


def group_stats(d, threshold):
    h = d["level_ground"]
    near, far = d["distance"] < 10, d["distance"] >= 20
    middle = ~near & ~far
    valid = np.isfinite(h)
    at_level = valid & (np.abs(h) <= .20)
    height_parts = {"below": h < -.20, "level": at_level, "above": h > .20, "unknown": ~valid}
    scopes = {"all": np.ones(len(d), bool), "height_known": valid, "height_unknown": ~valid, "level": at_level,
              "ground_fit_missing": ~np.isfinite(d["body_ground"]),
              "attitude_missing": ~np.isfinite(d["level_point"]),
              "known_excluding_far_and_off_level": valid & ~(far & ~at_level),
              "under20": ~far, "near_and_level": near & at_level,
              "far_and_off_level": far & valid & ~at_level}
    for key, mask in zip(RANGES, (near, middle, far)):
        scopes[key] = mask
        for name, height_group in height_parts.items():
            scopes[key + "_" + name] = mask & height_group
    for name, height_group in height_parts.items():
        scopes["height_" + name] = height_group
    stats = {scope: describe(d[pick], threshold) for scope, pick in scopes.items()}
    assert sum(stats[rr + "_" + hh]["n"] for rr in RANGES for hh in height_parts) == len(d)
    assert sum(stats[rr + "_" + hh]["n_above_all_class_p95"] for rr in RANGES for hh in height_parts) == stats["all"]["n_above_all_class_p95"]
    sensitivity = {}
    for tol in (.10, .20, .30, .50):
        close = valid & (np.abs(h) <= tol)
        result = {"all_distances_at_level": describe(d[close], threshold)}
        for cut in (10, 15, 20, 25, 30):
            excluded = valid & (d["distance"] >= cut) & ~close
            result[str(cut)] = dict(excluded=describe(d[excluded], threshold),
                                    retained=describe(d[valid & ~excluded], threshold))
        sensitivity[str(tol)] = result
    alt = {k: flatten_check(d[scopes[k]]) for k in ("all", "level", "under10", "10to20", "20plus", "far_and_off_level")}
    return dict(scopes=stats, sensitivity=sensitivity, subtract_local_ground=alt)


def matched_classes(data):
    # Every common frame/range/elevation cell contributes the same mass to each class.
    known = data[np.isfinite(data["level_ground"])]
    r = np.searchsorted([10., 20.], known["distance"], side="right")
    h = np.where(known["level_ground"] < -.20, 0, np.where(known["level_ground"] > .20, 2, 1))
    cell = known["frame"].astype("i4") * 9 + 3*r + h
    result = {}
    for key, sel in (("known", np.ones(len(known), bool)), ("at_level", h == 1),
                     ("near_at_level", (r == 0) & (h == 1)), ("middle_at_level", (r == 1) & (h == 1)),
                     ("far_at_level", (r == 2) & (h == 1))):
        selected = known[sel]
        ids = cell[sel]
        size = int(ids.max(initial=-1)) + 1
        counts = {k:np.bincount(ids[selected["cls"] == value], minlength=size) for k, value in CLASSES.items()}
        mass = np.minimum(counts["road"], counts["harvested"])
        common = np.flatnonzero(mass)
        info = dict(common_frames=len(np.unique(common//9)), common_cells=len(common),
                    matched_mass_each=int(mass.sum()), classes={})
        for k, value in CLASSES.items():
            take = (selected["cls"] == value) & (mass[ids] > 0)
            if not np.any(take):
                info["classes"][k] = dict(observed_points=0, unweighted_common_m=[None]*5,
                                          weighted_roughness_m=[None]*5)
                continue
            g = ids[take]
            weights = mass[g].astype("f8") / counts[k][g]
            np.testing.assert_allclose(np.bincount(g, weights=weights, minlength=size), mass, atol=1e-6)
            v = selected["rough"][take]
            order = np.argsort(v)
            cdf = np.cumsum(weights[order])
            probs = np.array(QUANTILES) * cdf[-1]
            ix = np.searchsorted(cdf, probs, side="left")
            info["classes"][k] = dict(observed_points=len(v), unweighted_common_m=quantiles(v),
                                       weighted_roughness_m=v[order[ix]].astype("f8").tolist())
        result[key] = info
    return result


def main():
    records, masks = rows("validation"), targets()
    parts, poses = [], []
    max_errors = np.zeros(3)
    for i, row in enumerate(records):
        part, pose, err = frame_data(i, row, masks[i])
        parts.append(part)
        poses.append(pose)
        max_errors = np.maximum(err, max_errors)
        if (i+1) % 50 == 0 or i+1 == len(records):
            print("southern frames", i+1, "/", len(records), flush=True)
    data = np.concatenate(parts)
    assert max(max_errors) < 1e-6
    old = read(OUT / "feature_ranges.json")["cohorts"]["all"]["summary"]["roughness_m"]["groups"]
    audit = read(OUT / "road_neighborhood.json")
    out = dict(validation_frames=len(records), frames_with_pose=int(sum(poses)), sample_order=["min","p05","p50","p95","max"],
               terrain_source_sha256=digest(HERE / "terrain.py"), validation_manifest_sha256=digest(HERE.parent / "validation.jsonl"),
               definition="Local vertical RMS about least-squares z=ax+by+c in the original vehicle grid. Southern manually labeled road and harvested representatives with valid roughness only.",
               height_reference="ENU up through vehicle track-contact midpoint in the same frame. Estimated local ground transformed using the archived rotation world_from_lidar @ lidar_from_vehicle, with track origin subtracted. Missing ground or pose stays unknown.",
               distance_reference="Archived LiDAR slant range at firing. Main thresholds: >=20m far, near <10m, at level |estimated ground height| <=0.20m.",
               rms_invariance_max_abs_error_m=dict(zip(("plus_1m","minus_1m","plus_0.10x_minus_0.05y"), max_errors.tolist())),
               flatten_test="Using identical valid native returns for both fits, subtract the estimated surface at each native position before locally refitting its plane. Full native coverage is primary; 80% coverage is a sensitivity check.",
               classes={})
    for name, label in CLASSES.items():
        d = data[data["cls"] == label]
        summary = group_stats(d, old[name]["p95"])
        baseline = summary["scopes"]["all"]
        assert baseline["n"] == old[name]["valid"]
        np.testing.assert_allclose(baseline["roughness_m"], [old[name][q] for q in out["sample_order"]])
        if name == "road":
            assert (baseline["n_above_all_class_p95"], baseline["mixed_in_tail"], baseline["mixed"]) == (
                audit["road_tail_points"], audit["with_other_class_in_tail"], audit["with_other_class"])
        out["classes"][name] = summary
    out["matched_frame_range_elevation"] = matched_classes(data)
    out["matched_definition"] = "For each frame, range bin and signed estimated ground elevation bin with both labels present, weight each class to the lesser class count in that cell. Report inverse empirical CDF percentiles on the resulting identical cell weights."
    save(OUT / "elevation_check.json", out)
    print("Verified full-range reference, class counts, neighborhood mixing and controlled vertical shifts.", flush=True)


if __name__ == "__main__":
    main()
