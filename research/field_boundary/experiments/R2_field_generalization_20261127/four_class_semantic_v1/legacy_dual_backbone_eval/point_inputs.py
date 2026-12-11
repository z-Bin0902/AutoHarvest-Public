"""Adapt frozen R2 scans to the October DINOv2/PointTransformer-Lite interface.

All selected returns enter the point encoder, including occluded / off-camera returns.
Image visibility, working-grid representatives, and graph building are label independent.
Point evaluation uses R2's native safe labels. Pixel evaluation uses the paper's
unchanged 416x320 image mask. A missing return does not carry a pixel prediction.
"""
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
PROTOCOL = json.loads((PAPER / "training_protocol.json").read_text())
RELEASE = (PAPER / PROTOCOL["data"]["sample_root"]).resolve()
WORKING = (PAPER / PROTOCOL["data"]["working_cache_root"]).resolve()
DATA = RELEASE.parent
WS = DATA / "ws_AutoHar_v2.0"
EXPANDED = (DATA / "multimodal_training_20261019_i6p36e30" /
            "comparisons_5frame_20261020" / "expanded_training_20261020")
CONFIG = json.loads((WS / "src/pkg_harvester_walk_runtime/config/sensors.json").read_text())["navigation"]
SENSOR_SHAPE = (1240, 1624)
WORK_SHAPE = (320, 416)
# Archived common.boxed(..., size=518) uses (left, top, resized width, resized height).
BOX = (0, (518 - round(1240 * 518 / 1624)) // 2, 518, round(1240 * 518 / 1624))
sys.path.insert(0, str(WS / "src/pkg_harvester_localization"))


def _selected_scan(frame, rec):
    from pkg_harvester_localization.harvest_map import self_mask

    with np.load(frame / "raw_points.npz", allow_pickle=False) as source:
        raw = source["points"].ravel()
    # Match CameraColorizer._scan_indices, including its source dtype and self-filter.
    raw_xyzi = np.column_stack([raw[key] for key in ("x", "y", "z", "intensity")])
    raw_xyz = raw_xyzi[:, :3]
    r = np.linalg.norm(raw_xyz, axis=1)
    ok = np.isfinite(raw_xyzi).all(1) & np.isfinite(raw["timestamp"])
    low, high = CONFIG["range_m"]
    ok &= (r >= low) & (r <= high) & ~self_mask(raw_xyz, CONFIG)
    ids = np.flatnonzero(ok)
    if len(ids) != rec["selected_points"] or len(raw) != rec["raw_points"]:
        raise ValueError(f"Raw scan selection disagrees with release for {frame.name}")
    xyz = raw_xyz[ids]
    if rec["motion_method"] == "recorded_GNSS_IMU_direct":
        xyz = _deskew(frame, rec["camera_stamp_ns"], raw["timestamp"][ids], xyz)
    elif rec["motion_method"] == "archived_fused_GNSS_IMU":
        src = DATA / "multimodal_release_review_20261019_j9jklvmv/full_dataset/samples" / frame.name
        with np.load(src / "alignment_metadata.npz", allow_pickle=False) as alignment:
            np.testing.assert_array_equal(ids, alignment["source_point_index"])
        with np.load(src / "point_features.npz", allow_pickle=False) as features:
            xyz = features["xyz"]
    elif rec["motion_method"] != "static_R2":
        raise ValueError(f"Unknown released motion method {rec['motion_method']}")
    return ids, np.ascontiguousarray(xyz, dtype=np.float32)


def _deskew(frame, camera_stamp, acquisition_time, xyz):
    from pkg_harvester_localization.harvest_geometry import PoseTimeline

    # The R2 exporter uses saved_timeline() then camera-time LiDAR coordinates.
    with np.load(frame / "navigation.npz", allow_pickle=False) as nav:
        names = nav["gnss_fields"].tolist()
        rows = [dict(stamp_ns=int(stamp), **dict(zip(names, values)))
                for stamp, values in zip(nav["gnss_stamp_ns"], nav["gnss_values"])]
        for row in rows:
            row["heading_deg"] = (row["heading_deg"] - CONFIG["gnss_heading_offset_deg"]) % 360
        timeline = PoseTimeline(nav["imu_stamp_ns"], nav["imu_quat_xyzw"], rows, CONFIG)
    ant, rot = timeline.poses(np.rint(acquisition_time * 1e9).astype(np.int64))
    world = ant + rot.apply(timeline.pIL - timeline.pIA + timeline.RIL.apply(xyz))
    # This exact transform was emitted by the exporter from the paired camera timestamp.
    with np.load(frame / "fusion.npz", allow_pickle=False) as fusion:
        camera = fusion["T_world_lidar"]
    cam_ant, cam_rot = timeline.poses(np.array([camera_stamp], dtype=np.int64))
    np.testing.assert_allclose(cam_ant[0] + cam_rot.apply(timeline.pIL - timeline.pIA)[0],
                               camera[:3, 3], rtol=0, atol=1e-7)
    np.testing.assert_allclose((cam_rot * timeline.RIL).as_matrix()[0], camera[:3, :3],
                               rtol=0, atol=1e-7)
    return (world - camera[:3, 3]) @ camera[:3, :3]


def _aligned_projection(frame, ids, xyz, roi):
    with np.load(frame / "fusion.npz", allow_pickle=False) as z:
        source = z["source_index"]
        rows = np.searchsorted(ids, source)
        np.testing.assert_array_equal(ids[rows], source)
        # Detect frame/axis/unit/motion mismatches even before projections are used.
        np.testing.assert_allclose(xyz[rows], z["xyz"], atol=5e-6, rtol=0)
        pixel = z["pixel"].astype(np.int32)
        in_roi = pixel[:, 1] < roi
        rows, pixel = rows[in_roi], pixel[in_roi]
        uv = z["uv"][in_roi]
        depth = z["depth_m"][in_roi]
        weak = z["weak_label"][in_roi]
    h, w = SENSOR_SHAPE
    assert (pixel >= 0).all() and (pixel[:, 0] < w).all() and (pixel[:, 1] < h).all()
    assert np.isfinite(uv).all() and (depth > 0).all()
    visible = np.zeros(len(ids), bool)
    visible[rows] = True
    native_pixel = np.full((len(ids), 2), -1, np.int32)
    native_pixel[rows] = pixel
    labels = np.full(len(ids), 255, np.uint8)
    labels[rows] = weak

    # Same projection and z-buffer tie-break as training80/semantic_data.lidar_image.
    wxy = np.floor((uv + .5) * [416 / w, 318 / h]).astype(np.int32)
    wxy[:, 1] += 1
    in_work = ((wxy[:, 0] >= 0) & (wxy[:, 0] < 416) &
               (wxy[:, 1] >= 1) & (wxy[:, 1] < 319))
    r = rows[in_work]
    wxy = wxy[in_work]
    flat = wxy[:, 1] * 416 + wxy[:, 0]
    order = np.lexsort((ids[r], depth[in_work], flat))
    first = np.r_[True, np.diff(flat[order]) != 0] if len(order) else np.zeros(0, bool)
    nearest = r[order[first]]
    work_xy = np.full_like(native_pixel, -1)
    work_xy[r] = wxy
    return native_pixel, visible, labels, work_xy, nearest


def load_points(row_or_frame_dir):
    """Return all candidate XYZ, native image alignment and the frozen evaluation masks."""
    if isinstance(row_or_frame_dir, dict):
        frame = RELEASE / row_or_frame_dir["frame_dir"]
        sid = row_or_frame_dir["sample_id"]
        cache = WORKING / row_or_frame_dir["cache_file"]
    else:
        frame = Path(row_or_frame_dir)
        if not frame.is_absolute():
            frame = RELEASE / frame
        sid = frame.name
        cache = WORKING / (sid + ".npz")
    rec = json.loads((frame / "record.json").read_text())
    if rec["sample_id"] != sid:
        raise ValueError(f"Frame directory {frame} has unexpected sample ID")
    if isinstance(row_or_frame_dir, dict):
        for key in ("camera_stamp_ns", "lidar_stamp_ns", "family", "session"):
            if row_or_frame_dir[key] != rec[key]:
                raise ValueError(f"{sid} has different {key} in manifest and release")
    ids, xyz = _selected_scan(frame, rec)
    roi = int(rec["label_roi_bottom"])
    assert 0 < roi <= SENSOR_SHAPE[0]
    pixel, visible, labels, work_xy, nearest = _aligned_projection(frame, ids, xyz, roi)
    with np.load(cache, allow_pickle=False) as z:
        work_labels = z["sem"]
    assert work_labels.shape == WORK_SHAPE and np.isin(work_labels, (0, 1, 2, 3, 255)).all()
    assert np.all(work_labels[[0, -1]] == 255) and np.isin(labels, (0, 1, 2, 3, 255)).all()
    x, y = work_xy[nearest].T
    pixel_ids = nearest[work_labels[y, x] != 255]
    return dict(sample_id=sid, xyz=xyz, pixel=pixel, visible=visible, labels=labels,
                source_ids=ids, shape=SENSOR_SHAPE, box=BOX, work_xy=work_xy,
                visible_pixel_ids=nearest, pixel_ids=pixel_ids, work_labels=work_labels,
                roi_bottom=roi, motion_method=rec["motion_method"])


@lru_cache(maxsize=1)
def _historical_modules():
    sys.path.insert(0, str(EXPANDED))
    import point_engine
    import point_models
    assert Path(point_engine.__file__).resolve().parent == EXPANDED
    assert Path(point_models.__file__).resolve().parent == EXPANDED
    return point_engine, point_models


def iter_chunks(n, sid):
    """Original fixed permutation, including repeated IDs in the last padded chunk."""
    engine, _ = _historical_modules()
    yield from engine.chunks(n, sid, size=4096)


def make_graph(xyz_chunk):
    """Original XYZ-only XY-centering, FPS, exact KNN16 and three-point propagation."""
    _, models = _historical_modules()
    if xyz_chunk.shape != (4096, 3):
        raise ValueError(f"Expected one 4096-point graph, got {xyz_chunk.shape}")
    return models.geometry(xyz_chunk)


def iter_graphs(sample):
    """Yield (candidate row indices, original unbatched NumPy graph)."""
    xyz = sample["xyz"]
    for ids in iter_chunks(len(xyz), sample["sample_id"]):
        yield ids, make_graph(xyz[ids])
