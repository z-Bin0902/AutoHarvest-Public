"""Count raw scan records and disjoint depth sources on the frozen training grid."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

OUT = Path(__file__).resolve().parent
DS = OUT.parents[1]
LOCAL = DS / "pixel_early_fusion80"
HIST = DS / "history_depth_fusion80"
W, H = 416, 318
ROLES = {"train": "训练", "validation": "南区验证", "test": "北区测试"}
EXAMPLES = {"train": "0546_20261007_orig_0267_f003617",
            "validation": "AH_20261111_124250_919537493_BJ_011",
            "test": "AH_20261117_145208_848315095_BJ_090"}


def read(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def array_hash(array):
    return sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def header_shape(path, member):
    with ZipFile(path) as archive, archive.open(member + ".npy") as stream:
        version = np.lib.format.read_magic(stream)
        reader = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, _, _ = reader(stream)
        return shape


def layers(sid, index, previous):
    raster = np.load(DS / "training80/lidar_raster" / (sid + ".npy"), allow_pickle=False)
    fill = np.load(LOCAL / "estimated_depth" / (sid + ".npy"), allow_pickle=False)
    assert array_hash(raster) == index["raster_sha256"] and array_hash(fill) == index["estimate_sha256"]
    path = HIST / "history_pixels" / (sid + ".npz")
    assert file_hash(path) == previous["sha256"]
    history = np.zeros_like(fill)
    with np.load(path, allow_pickle=False) as pack:
        accepted = pack["visual"] != 2
        cell, value = pack["cell"][accepted], pack["depth"][accepted]
        assert len(np.unique(cell)) == len(cell) and np.all(value > 0)
        history.ravel()[cell] = value
    assert not any(a[[0, -1]].any() for a in (raster, fill, history))
    depths = [a[1:-1].astype(np.float32) * 50 for a in (raster[:, :, 0], fill, history)]
    assert all(x.shape == (H, W) for x in depths)
    m, l, h = (v > 0 for v in depths)
    assert not ((m & l) | (m & h) | (l & h)).any()
    n = [int(a.sum()) for a in (m, l, h)]
    assert n == [previous[k] for k in ("measured", "local", "kept")]
    assert n[:2] == [index["measured"], index["estimated"]]
    return depths, n


def main():
    protocol = read(DS / "training_protocol.json")
    source = (DS / protocol["data"]["sample_root"]).resolve()
    lock = read(DS / "split_lock.json")
    indices = []
    for folder in (LOCAL, HIST):
        path = folder / "cache_index.json"
        assert file_hash(path) == read(folder / "cache_complete.json")["aggregate_sha256"]
        indices.append(read(path))
    local, history = indices
    frozen = read(OUT.parent / "深度进入训练的核验.json")["roles"]
    rows, summary = [], {}
    for role in ROLES:
        manifest = DS / (role + ".jsonl")
        assert file_hash(manifest) == lock["manifest_sha256"][manifest.name]
        totals = Counter()
        for line in manifest.read_text().splitlines():
            row = json.loads(line)
            sid = row["sample_id"]
            folder = source / row["frame_dir"]
            rec = read(folder / "record.json")
            raw = int(np.prod(header_shape(folder / "raw_points.npz", "points")))
            visible = int(header_shape(folder / "fusion.npz", "source_index")[0])
            assert raw == rec["raw_points"] and visible == rec["visible_points"]
            assert row["lidar_stamp_ns"] == rec["lidar_stamp_ns"] and sid == rec["sample_id"]
            assert local[sid]["role"] == history[sid]["role"] == role
            _, (measured, single, past) = layers(sid, local[sid], history[sid])
            assert raw >= rec["selected_points"] >= visible >= measured > 0
            values = dict(raw=raw, selected=rec["selected_points"], visible=visible, measured=measured,
                          local=single, after_local=measured+single, history=past, after_history=measured+single+past)
            assert values["after_history"] <= W * H
            rows.append(dict(role=role, sample=sid, session=row["session"], **values))
            totals.update(values)
            totals["frames"] += 1
            totals["frames_with_history"] += int(past > 0)
        assert totals["frames"] == frozen[role]["frames"]
        for key in ("measured", "local", "history"):
            assert totals[key] == frozen[role][key]["pixels"]
        summary[role] = dict(totals, content=totals["frames"]*W*H)
        print(role, summary[role], flush=True)
    assert len(rows) == len({r["sample"] for r in rows}) == len(local) == len(history) == 1863
    result = dict(definition="原始点数取当前扫描记录数。补前与补后按416×318画面逐帧计算，每个有深度的像素计一次。",
                  examples=EXAMPLES, summary=summary, frames=rows)
    path = OUT / "点数核对.json"
    path.with_suffix(".tmp").write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
