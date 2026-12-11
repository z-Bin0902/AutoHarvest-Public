"""CPU geometry with bounded patches; no camera information or pose input."""
import numpy as np
from scipy.spatial import cKDTree
from pkg_harvester_localization.harvest_map import self_mask


def select_input(xyz, geometry):
    if geometry["self_filter"]["frame"] != "lidar_origin_vehicle_flu":
        raise ValueError("unsupported self-filter coordinate frame")
    finite = np.isfinite(xyz).all(axis=1)
    distance = np.linalg.norm(xyz, axis=1)
    lo, hi = geometry["range_m"]
    valid = finite & (distance >= lo) & (distance <= hi)
    # Existing function rotates only a temporary copy for the confirmed box.
    # Neither published points nor model XYZ receive another mount rotation.
    machine = np.zeros(len(xyz), dtype=bool)
    machine[valid] = self_mask(xyz[valid], geometry)
    return valid & ~machine, machine


def voxelize(xyz, grid):
    if grid <= 0 or not np.isfinite(grid):
        raise ValueError("grid size must be finite and positive")
    cells = np.floor(np.asarray(xyz, dtype=np.float64) / grid).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    sums = np.column_stack([np.bincount(inverse, weights=xyz[:, k], minlength=len(counts))
                            for k in range(3)])
    return (sums / counts[:, None]).astype(np.float32), inverse


def patch_indices(points, covered, number, rng):
    available = np.flatnonzero(~covered)
    if not len(available):
        return None
    if len(points) < number:
        ids = np.concatenate([np.arange(len(points)), rng.choice(len(points), number-len(points))])
    else:
        center = points[available[0]]
        ids = cKDTree(points).query(center, k=number, workers=1)[1]
    return np.asarray(ids, dtype=np.int64)[rng.permutation(number)]


def network_inputs(points, ratios, neighbors):
    points = np.asarray(points, dtype=np.float32).copy()
    points[:, :2] -= points.mean(axis=0)[:2]
    features = points.copy()
    coords, nearby, pools, upsample = [], [], [], []
    for ratio in ratios:
        if len(points) < neighbors or len(points) // ratio < 1:
            raise ValueError("too few points for configured hierarchy")
        ids = cKDTree(points).query(points, k=neighbors, workers=1)[1].astype(np.int64)
        sub = points[:len(points)//ratio].copy()
        interp = cKDTree(sub).query(points, k=1, workers=1)[1].astype(np.int64)[:, None]
        coords.append(points); nearby.append(ids); pools.append(ids[:len(sub)])
        upsample.append(interp); points = sub
    return dict(features=features, coords=coords, neighbor_indices=nearby,
                sub_idx=pools, interp_idx=upsample)
