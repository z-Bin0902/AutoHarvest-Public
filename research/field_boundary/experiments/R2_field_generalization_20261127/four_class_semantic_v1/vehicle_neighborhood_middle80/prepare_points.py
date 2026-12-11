"""Build measured 3-D neighborhoods without RGB, class masks or predictions."""
import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial import cKDTree
from common3d import HERE, BASE, H, W, K, EDGE_NAMES, REGION_NAMES, digest, read, save
from paths import frame, jobs
from geometry import COLUMNS, I, light, limit, scan_line, terrain, work_xy

CACHE = HERE / "measured_neighborhoods"
ARRAYS = ("centers", "edges", "pixels")
AUX = ("flat", "source", "measured")

def build_signature():
    sources = [HERE / "prepare_points.py", HERE / "common3d.py", BASE / "geometry.py",
               BASE / "几何输入核验.json", terrain.GEOM_FILE, terrain.SENSOR_FILE,
               BASE.parent / "vehicle_surface_probe" / "terrain.py"]
    return hashlib.sha256("".join(digest(p) for p in sources).encode()).hexdigest()

def quantile_sorted(values, counts, q):
    position = (counts - 1) * q
    lo = np.floor(position).astype(np.int64)
    hi = np.ceil(position).astype(np.int64)
    rows = np.arange(len(counts))
    return values[rows, lo] + (values[rows, hi] - values[rows, lo]) * (position - lo)

def describe(vehicle, selected, nn, valid, scan, slant, reflect):
    """Local attributes depend on relative coordinates. The center is in every support."""
    delta = vehicle[nn] - vehicle[selected, None, :]
    dx, dy, dz = delta.transpose(2, 0, 1)
    n = valid.sum(1)
    assert np.all(n >= 1)
    ordered_z = np.sort(np.where(valid, dz, np.inf), axis=1)
    low = ordered_z[:, 0]
    high = ordered_z[np.arange(len(n)), n - 1]
    spread = quantile_sorted(ordered_z, n, .9) - quantile_sorted(ordered_z, n, .1)
    mean = (dz * valid).sum(1) / n
    sd = np.sqrt((((dz - mean[:, None]) ** 2) * valid).sum(1) / n)
    moments = terrain.moments(dx, dy, dz)
    ax, ay, _, _, plane, _, _ = terrain.plane_from_moments(
        [n] + [(v * valid).sum(1) for v in moments[1:]], min_n=12)
    plane &= np.any(valid & (scan[nn] != scan[selected, None]), axis=1)
    region_ok = n >= 3
    region = np.column_stack([np.where(region_ok, v, 0) for v in (low, high, spread, sd)] +
        [np.where(plane, np.arctan(ax) / (np.pi / 2), 0),
         np.where(plane, np.arctan(ay) / (np.pi / 2), 0), region_ok]).astype(np.float16)

    # Sample distinct true neighbors spanning the accepted distances, excluding self.
    other = valid & (nn != selected[:, None])
    count = other.sum(1)
    take = np.minimum(K, count)
    slot = np.arange(K)[None, :]
    present = slot < take[:, None]
    rank = (slot * np.maximum(count - 1, 0)[:, None]) // np.maximum(take - 1, 1)[:, None]
    order = np.argsort(~other, axis=1, kind="stable")
    col = np.take_along_axis(order, np.where(present, rank, 0), axis=1)
    neighbor = np.take_along_axis(nn, col, axis=1)
    rows = np.arange(len(n))[:, None]
    x, y, z = dx[rows,col], dy[rows,col], dz[rows,col]
    residual = np.where(plane[:,None], z-ax[:,None]*x-ay[:,None]*y, 0)
    edge = np.stack((x, y, z, reflect[neighbor] - reflect[selected,None],
                     slant[neighbor] - slant[selected,None], residual,
                     scan[neighbor] == scan[selected,None], present), axis=-1)
    edge = np.where(present[:,:,None], edge, 0).astype(np.float16)
    assert np.all((edge[:, :, -1] != 0).sum(1) == take)
    return region, edge, plane, n

def build_one(args):
    role, row, signature = args
    sid = row["sample_id"]
    folder = frame(row)
    out = CACHE / (sid + ".npz")
    meta_path = CACHE / (sid + ".json")
    if meta_path.exists() and out.exists():
        meta = read(meta_path)
        if meta["signature"] == signature and digest(out) == meta["sha256"]:
            return meta
    proof = read(BASE / "几何缓存" / (sid + ".json"))
    surface_file = BASE / "几何缓存" / (sid + ".npz")
    assert proof["role"] == role and proof["sample_id"] == sid
    assert digest(surface_file) == proof["sha256"]
    assert digest(folder/"fusion.npz") == proof["source_fusion_sha256"]
    assert digest(folder/"raw_points.npz") == proof["raw_sha256"]
    with np.load(surface_file, allow_pickle=False) as f:
        flat, raw_source, measured = (f[k] for k in AUX)
    with np.load(folder/"fusion.npz", allow_pickle=False) as f:
        source, uv, xyz, depth, refl, ranges = (f[k] for k in terrain.SOURCE_KEYS)
        archived_delta, archived_valid = f["scan_delta"], f["scan_valid"]
    with np.load(folder/"raw_points.npz", allow_pickle=False) as f:
        raw = f["points"]
    cells, pick = terrain.choose_pixels(source, uv, depth, xyz[:, 2], refl)
    np.testing.assert_array_equal(flat, cells)
    np.testing.assert_array_equal(raw_source, source[pick])
    vehicle = xyz.astype(np.float64) @ terrain.ROT.T + terrain.ORIGIN
    line, barrier, scan = scan_line(raw, source, vehicle, ranges, refl, uv, archived_delta, archived_valid)
    np.testing.assert_array_equal(measured[:,4:14], line[pick].astype(np.float16))
    reflect = light(refl)
    centers = np.zeros((len(pick), 32), np.float16)
    centers[:, :25] = measured
    edges = np.zeros((len(pick), K, len(EDGE_NAMES)), np.float16)
    tree = cKDTree(vehicle)
    shifted_checked = False
    for start in range(0, len(pick), 1536):
        ids = pick[start:start+1536]
        distance, nn = tree.query(vehicle[ids], k=32, distance_upper_bound=1.)
        good = np.isfinite(distance)
        nn = np.minimum(nn, len(vehicle)-1)
        # Keep the identical range and discontinuity rules of the reference cache.
        good &= np.abs(ranges[nn] - ranges[ids,None]) <= limit(np.minimum(ranges[nn], ranges[ids,None]))
        for part in (.25,.5,.75):
            q = uv[ids,None,:] + part*(uv[nn] - uv[ids,None,:])
            xy = work_xy(q.reshape(-1,2)).reshape(*nn.shape, 2)
            good &= (barrier[np.clip(xy[:,:,1],0,H-1), np.clip(xy[:,:,0],0,W-1)] == 0) | (nn == ids[:,None])
        # Extremely rare exact XYZ duplicates can displace self in a nearest-32 query.
        empty = ~good.any(1)
        if empty.any():
            nn[empty,0] = ids[empty]
            good[empty,0] = True
        region, edge, plane, n = describe(vehicle, ids, nn, good, scan, ranges, reflect)
        np.testing.assert_array_equal(plane, measured[start:start+len(ids), I["plane_valid"]] > 0)
        centers[start:start+len(ids), 25:] = region
        edges[start:start+len(ids)] = edge
        if start == 0:
            test_ids = slice(0, min(128, len(ids)))
            shifted = vehicle + np.array([0.,0.,3.])
            region2, edge2, _, _ = describe(shifted, ids[test_ids], nn[test_ids], good[test_ids], scan, ranges, reflect)
            np.testing.assert_allclose(region2, region[test_ids], rtol=0, atol=2e-6)
            np.testing.assert_allclose(edge2, edge[test_ids], rtol=0, atol=2e-6)
            shifted_checked = True
    assert np.isfinite(centers).all() and np.isfinite(edges).all() and shifted_checked
    assert len(np.unique(flat)) == len(flat) and measured[:,3].all()
    tmp = out.with_suffix(".part.npz")
    np.savez(tmp, centers=centers, edges=edges, pixels=flat)
    tmp.replace(out)
    meta = dict(sample_id=sid, role=role, signature=signature, sha256=digest(out),
                points=len(flat), true_edges=int(edges[:,:,-1].sum(dtype=np.int64)),
                valid_regions=int(centers[:,-1].sum(dtype=np.int64)), baseline_cache=proof["sha256"],
                vertical_shift_m=3., checked_anchors=min(128, len(pick)))
    save(meta_path, meta)
    return meta

def pack(role, records, sig):
    target = HERE / role
    target.mkdir(exist_ok=True)
    count = np.array([r["points"] for r in records], np.int32)
    p = int(max(count))
    shapes = {"centers":(p,32), "edges":(p,K,len(EDGE_NAMES)), "pixels":(p,)}
    arrays = {}
    temporary = {}
    for name, shape in shapes.items():
        temporary[name] = target / (name + ".building.npy")
        arrays[name] = np.lib.format.open_memmap(temporary[name], mode="w+",
            dtype=np.int32 if name == "pixels" else np.float16, shape=(len(records), *shape))
    for i,r in enumerate(records):
        size = count[i]
        with np.load(CACHE/(r["sample_id"]+".npz"),allow_pickle=False) as archive:
            for name, a in arrays.items():
                a[i,:size] = archive[name]
                if name == "pixels":
                    a[i,size:] = H * W + np.arange(p - size)
                else:
                    a[i,size:] = 0
    for name in shapes:
        arrays[name].flush()
        del arrays[name]
        temporary[name].replace(target/(name+".npy"))
    count_file = target/"lengths.part.npy"
    np.save(count_file, count)
    count_file.replace(target/"lengths.npy")
    return dict(signature=sig, frames=len(records), points=int(count.sum()),
                true_edges=sum(r["true_edges"] for r in records),
                valid_regions=sum(r["valid_regions"] for r in records),
                checked_shift_anchors=sum(r["checked_anchors"] for r in records),
                ordered_ids=[r["sample_id"] for r in records],
                hashes={n:digest(target/(n+".npy")) for n in (*shapes,"lengths")})

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roles", nargs="+", choices=("train","validation","test"), default=["train","validation"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    sig = build_signature()
    CACHE.mkdir(exist_ok=True)
    groups = jobs()
    for role in args.roles:
        dest = HERE/(role+"_inputs.json")
        if dest.exists():
            old = read(dest)
            if old["signature"] == sig and all(digest(HERE/role/(k+".npy")) == v for k,v in old["hashes"].items()):
                continue
        tasks = [(role,row,sig) for row in groups[role]]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            records = []
            for i,m in enumerate(pool.map(build_one, tasks, chunksize=3),1):
                records.append(m)
                if i%50 == 0 or i == len(tasks):
                    print(role,i,len(tasks),flush=True)
        save(dest, pack(role, records, sig))

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
    main()
