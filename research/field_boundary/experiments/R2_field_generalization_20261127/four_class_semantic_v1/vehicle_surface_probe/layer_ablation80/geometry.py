"""Prepare label-free, separated ground and above-ground features on the frozen native returns."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from diagnose_inputs import HERE, digest, read, rows, save
from terrain import (COL, ORIGIN, RELEASE, ROT, STATS_RADIUS, STEP, choose_pixels, features_from_points,
                     fetch_sum, moments, neighborhoods, plane_from_moments, save_npz)

PLAN = read(OUT / "protocol.json")
NAMES = ["near_ground_rms_m", "near_ground_valid", "above_fraction", "above_mean_hag_m", "reference_valid"]
CACHE = OUT / "features"


def layers(xyz, base, selected):
    grid = np.floor(xyz[:, :2] / STEP).astype("i4")
    occupied, groups = np.unique(grid, axis=0, return_inverse=True)
    groups = groups.reshape(-1)
    neighbors, _ = neighborhoods(occupied, STATS_RADIUS)
    c = groups[selected]
    valid = base[:,COL.index("ground_valid")] > 0
    h = base[:,COL.index("hag_m")]
    band = PLAN["ground_band_m"]
    near = valid & (np.abs(h) <= band)
    high = valid & (h > band)

    def neighborhood_sum(ids, values=None):
        cell = np.bincount(ids, weights=values, minlength=len(occupied))
        return fetch_sum(cell, neighbors)

    total = neighborhood_sum(groups)
    known = neighborhood_sum(groups[valid])
    upper = neighborhood_sum(groups[high])
    sum_height = neighborhood_sum(groups[high], h[high])
    use = ((known >= PLAN["minimum_ground_referenced_returns"]) &
           (known >= PLAN["minimum_ground_referenced_fraction"] * total))
    ids = groups[near]
    moment_sums = [neighborhood_sum(ids, val) for val in moments(*xyz[near].T)]
    _, _, _, rough, rough_ok, _, _ = plane_from_moments(moment_sums, min_n=12)
    rough_ok &= use
    result = np.column_stack((np.where(rough_ok, rough, 0), rough_ok,
                              np.where(use, upper / np.maximum(1, known), 0),
                              np.where(use, sum_height / np.maximum(1, upper), 0), use))[c].astype("f4")
    assert np.isfinite(result).all() and np.all((result[:,2] >= 0) & (result[:,2] <= 1))
    assert (result[result[:,1] == 0,0] == 0).all() and (result[result[:,4] == 0,2:4] == 0).all()
    assert np.all(result[:,1] <= result[:,4]) and np.all((result[:,2] > 0) == (result[:,3] > 0))
    return result


def prepare(job):
    role, row, version = job
    sid = row["sample_id"]
    src = RELEASE / row["frame_dir"] / "fusion.npz"
    original = HERE / "terrain_cache" / (sid + ".npz")
    dest = CACHE / (sid + ".npz")
    source_hash, base_hash = digest(src), digest(original)
    with np.load(original, allow_pickle=False) as ref:
        flat, ids, cached = ref["flat"], ref["source_index"], ref["features"]
        assert list(ref["columns"]) == COL
    if dest.is_file():
        with np.load(dest, allow_pickle=False) as f:
            assert [str(f[k]) for k in ("version","source_hash","base_hash")] == [version, source_hash, base_hash]
            np.testing.assert_array_equal(f["flat"], flat)
            vals = f["values"]
    else:
        with np.load(src, allow_pickle=False) as f:
            source, uv, xyz, depth, refl, dist = [f[k] for k in ("source_index","uv","xyz","depth_m","intensity","range_m")]
        expected, index = choose_pixels(source, uv, depth, xyz[:,2], refl)
        np.testing.assert_array_equal(flat, expected)
        np.testing.assert_array_equal(ids, source[index])
        every = features_from_points(xyz, refl, dist, np.arange(len(xyz)))
        np.testing.assert_array_equal(every[index], cached)
        vals = layers(xyz.astype("f8") @ ROT.T + ORIGIN, every, index)
        save_npz(dest, dict(flat=flat, values=vals, version=np.array(version), source_hash=np.array(source_hash),
                            base_hash=np.array(base_hash)))
        with np.load(dest, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["values"], vals)
    assert vals.shape == (len(flat),len(NAMES)) and np.isfinite(vals).all()
    return role, sid, digest(dest), base_hash, [len(flat), int(vals[:,1].sum()), int(vals[:,4].sum()), int((vals[:,2] > 0).sum())]


def main():
    CACHE.mkdir(exist_ok=True)
    hashes = {name: digest(OUT / name) for name in ("geometry.py","protocol.json")}
    hashes["original_terrain.py"] = digest(HERE/"terrain.py")
    version = sha256(" ".join(hashes.values()).encode()).hexdigest()
    jobs = [(role,r,version) for role in PLAN["split"] for r in rows(role)]
    results = {"train": np.zeros(4,"i8"), "validation": np.zeros(4,"i8")}
    manifest, original_manifest = {}, sha256()
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i,(role,sid,checksum,old_hash,counts) in enumerate(pool.map(prepare,jobs,chunksize=2),1):
            manifest[sid] = checksum
            original_manifest.update(f"{sid} {old_hash}\n".encode())
            results[role] += counts
            if i % 100 == 0 or i == len(jobs):
                print("prepared",i,len(jobs),flush=True)
                save(OUT/"progress.json",dict(stage="几何特征计算",frames=i,total=len(jobs)))
    assert original_manifest.hexdigest() == read(HERE/"terrain_audit.json")["file_set_sha256"]
    assert len(manifest) == sum(PLAN["split"].values())
    save(OUT/"feature_manifest.json",manifest)
    save(OUT/"feature_audit.json",dict(inputs=hashes, manifest_sha256=digest(OUT/"feature_manifest.json"), columns=NAMES,
        frames=PLAN["split"], counts_order=["measured","near_ground_valid","reference_valid","above_observed"],
        counts={k:v.tolist() for k,v in results.items()}, original_terrain_identity=True, north_used=False,
        inputs_for_features=["current visible XYZ","current reflectivity/range for original cache equivalence","vehicle extrinsics"],
        labels_used=False))


if __name__ == "__main__":
    main()
