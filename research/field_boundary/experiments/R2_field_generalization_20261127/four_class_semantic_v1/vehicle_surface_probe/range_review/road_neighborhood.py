"""Trace the high-roughness tail of labeled road pixels back to the actual 1 m neighborhoods."""
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))

from diagnose_inputs import HERE, W, read, rows, save, targets
from terrain import ORIGIN, RELEASE, ROT, STATS_RADIUS, STEP, choose_pixels, fetch_sum, neighborhoods


def trace_example(xyz, membership, cells_near, counts, sid, flat, cached_value):
    native = xyz[np.isin(membership, cells_near[cells_near >= 0])]
    x, y, z = native.T
    design = np.column_stack((x, y, np.ones(len(x))))
    coeff = np.linalg.lstsq(design, z, rcond=None)[0]
    residual = z - design @ coeff
    rms = float(np.sqrt(np.mean(residual**2)))
    np.testing.assert_allclose(rms, cached_value, rtol=1e-6, atol=1e-8)
    return dict(sample_id=sid, working_xy=[int(flat % W), int(flat // W)], native_visible_returns=len(native),
        representative_label_counts=counts.astype(int).tolist(),
        vehicle_z_m=np.quantile(z, [0, .05, .50, .95, 1]).tolist(),
        fitted_vertical_residual_m=np.quantile(residual, [0, .05, .50, .95, 1]).tolist(),
        raw_plane_rms_m=rms, archived_roughness_m=float(cached_value))


def main():
    all_data = read(OUT / "feature_ranges.json")["cohorts"]["all"]["summary"]["roughness_m"]["groups"]["road"]
    example = all_data["extrema_examples"]["max"]
    masks = targets()
    values, mixed_rows, witness = [], [], None
    for i, row in enumerate(rows("validation")):
        sid = row["sample_id"]
        with np.load(HERE / "terrain_cache" / (sid + ".npz"), allow_pickle=False) as cache:
            flat, selected_ids = cache["flat"], cache["source_index"]
            road = (masks[i].ravel()[flat] == 1) & cache["roughness_valid"]
            rms = cache["roughness"][road]
        if not len(rms):
            continue
        with np.load(RELEASE / row["frame_dir"] / "fusion.npz", allow_pickle=False) as points:
            source, uv, local, depth, refl = [points[k] for k in ("source_index", "uv", "xyz", "depth_m", "intensity")]
        repro_flat, indices = choose_pixels(source, uv, depth, local[:, 2], refl)
        np.testing.assert_array_equal(repro_flat, flat)
        np.testing.assert_array_equal(source[indices], selected_ids)
        xyz = local.astype(np.float64) @ ROT.T + ORIGIN
        cells, membership = np.unique(np.floor(xyz[:, :2] / STEP).astype(np.int32), axis=0, return_inverse=True)
        membership = membership.reshape(-1)
        near, _ = neighborhoods(cells, STATS_RADIUS)
        representative_cells = membership[indices]
        center_cells = representative_cells[road]
        labels = masks[i].ravel()[flat]
        counts = np.stack([fetch_sum(np.bincount(representative_cells[labels == cls], minlength=len(cells)), near)
                           for cls in (0, 1, 2, 3, 255)], axis=1)
        assert (counts[center_cells, 1] >= 1).all()
        mixed = counts[center_cells][:, [0, 2, 3]].sum(1) > 0
        values.append(rms)
        mixed_rows.append(mixed)
        if sid == example["sample_id"]:
            flat_id = example["y"] * W + example["x"]
            ix = np.flatnonzero(flat[road] == flat_id).item()
            g = center_cells[ix]
            witness = trace_example(xyz, membership, near[g], counts[g], sid, flat_id, rms[ix])
    v, mixed = np.concatenate(values), np.concatenate(mixed_rows)
    assert len(v) == all_data["valid"] and witness is not None
    np.testing.assert_allclose(np.quantile(v, .95), all_data["p95"])
    tail = v >= all_data["p95"]
    result = dict(valid_labeled_road=len(v), roughness_p95_m=all_data["p95"], road_tail_points=int(tail.sum()),
        with_other_class=int(mixed.sum()), with_other_class_in_tail=int((mixed & tail).sum()), witness=witness,
        label_order=["未收割作物", "道路", "已收区", "不可通行区", "未标注"],
        quantile_order=["min", "p05", "p50", "p95", "max"],
        method="All labeled southern road representatives with valid RMS. Neighbors use exactly the native metric grid and 1 m disk. Only z-buffer representatives receive labels; other native returns still enter RMS. A missing other-class label does not imply single-class terrain.",
        groups={})
    for name, sel in (("other_label_observed", mixed), ("only_road_among_labeled", ~mixed)):
        result["groups"][name] = dict(n=int(sel.sum()), roughness_quantiles_m=np.quantile(v[sel], [0, .05, .50, .95, 1]).tolist(),
                                     at_or_above_overall_road_p95=int((sel & tail).sum()))
    save(OUT / "road_neighborhood.json", result)
    print("reconstructed neighborhoods for", len(v), "road locations; maximum checked", flush=True)


if __name__ == "__main__":
    main()
