"""Audit the ROS return indicator on all frozen scans and replay the F/M raster readout."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
RELEASE = (PAPER / json.loads((PAPER / "training_protocol.json").read_text())["data"]["sample_root"]).resolve()
LOCK = json.loads((PAPER / "split_lock.json").read_text())
INDEX_FILE = PAPER / "pixel_early_fusion80/cache_index.json"
INDEX = json.loads(INDEX_FILE.read_text())
assert hashlib.sha256(INDEX_FILE.read_bytes()).hexdigest() == json.loads(
    (PAPER / "pixel_early_fusion80/cache_complete.json").read_text())["aggregate_sha256"]


def histogram(values):
    keys, counts = np.unique(values, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(keys, counts)}


def examine(job):
    role, row = job
    sid = row["sample_id"]
    folder = RELEASE / row["frame_dir"]
    record = json.loads((folder / "record.json").read_text())
    assert record["sample_id"] == sid and record["family"] == row["family"]
    with np.load(folder / "raw_points.npz", allow_pickle=False) as f:
        raw = f["points"].ravel()
    assert len(raw) == record["raw_points"]
    fields = tuple(raw.dtype.names)
    with np.load(folder / "fusion.npz", allow_pickle=False) as f:
        source = f["source_index"].reshape(-1)
        uv, depth = f["uv"].astype(np.float64), f["depth_m"].astype(np.float32).reshape(-1)
        z, intensity = f["xyz"][:, 2].astype(np.float32), f["intensity"].astype(np.float32).reshape(-1)
    assert np.array_equal(intensity, raw["intensity"][source]) and len(source) == record["visible_points"]
    assert np.all(np.diff(source) > 0) and source.min() >= 0 and source.max() < len(raw)
    xy = np.floor((uv + 0.5) * [416 / 1624, 318 / 1240]).astype(np.int64)
    xy[:, 1] += 1
    keep = np.flatnonzero((xy[:, 0] >= 0) & (xy[:, 0] < 416) & (xy[:, 1] >= 1) &
                          (xy[:, 1] < 319) & (depth > 0) & np.isfinite(depth) &
                          np.isfinite(z) & np.isfinite(intensity))
    cells = xy[keep, 1] * 416 + xy[keep, 0]
    order = np.lexsort((source[keep], depth[keep], cells))
    sorted_cells = cells[order]
    unique = np.r_[True, sorted_cells[1:] != sorted_cells[:-1]]
    sel = keep[order[unique]]
    raster = np.zeros((320 * 416, 3), np.float16)
    raster[sorted_cells[unique]] = np.column_stack((
        np.clip(depth[sel] / 50., 0., 1.), (np.clip(z[sel], -5., 5.) + 5.) / 10.,
        np.clip(np.log1p(np.maximum(intensity[sel], 0.)) / np.log(257.), 0., 1.)))
    ref = INDEX[sid]
    assert ref["role"] == role and len(sel) == ref["measured"]
    assert hashlib.sha256(raster).hexdigest() == ref["raster_sha256"], sid
    assert np.count_nonzero(raster[:, 0] > 0) == len(sel)
    dtype_and_offset = tuple((n, raw.dtype.fields[n][0].str, raw.dtype.fields[n][1]) for n in fields)
    raw_hist = {key:histogram(raw[key]) for key in fields if "return" in key.lower() or "echo" in key.lower()}
    raw_hist.update({key:histogram(raw[key]) for key in ("flags", "elongation") if key in fields})
    return dict(sid=sid, role=role, session=record["session"], raw_points=len(raw),
                visible_points=len(source), measured_cells=len(sel), schema=(dtype_and_offset,raw.dtype.itemsize),
                native_return_flags=raw_hist, visible_return_flags=histogram(raw["is_2nd_return"][source]),
                raster_winner_return_flags=histogram(raw["is_2nd_return"][source[sel]]))


def aggregate(records):
    result=dict(frames=len(records))
    for key in ("raw_points","visible_points","measured_cells"):
        result[key]=sum(r[key] for r in records)
    for key in ("visible_return_flags","raster_winner_return_flags"):
        total=Counter()
        for r in records: total.update(r[key])
        result[key]=dict(total)
    total=defaultdict(Counter)
    for r in records:
        for k,h in r["native_return_flags"].items(): total[k].update(h)
    result["native_fields_value_counts"]={k:dict(v) for k,v in total.items()}
    result["frames_with_any_nonzero_is_2nd_return"]=sum(any(int(x)!=0 for x in r["native_return_flags"]["is_2nd_return"]) for r in records)
    result["measured_fraction_all_320x416_pixels"]=result["measured_cells"]/(320*416*len(records))
    return result


if __name__=="__main__":
    jobs=[]
    for role in ("train","validation","test"):
        p=PAPER/(role+".jsonl")
        assert hashlib.sha256(p.read_bytes()).hexdigest()==LOCK["manifest_sha256"][p.name]
        rr=[json.loads(s) for s in p.read_text().splitlines()]
        assert len(rr)==LOCK["splits"][role]["frames"]
        jobs.extend((role,r) for r in rr)
    assert len({r["sample_id"] for _,r in jobs})==len(jobs)==1863
    with ThreadPoolExecutor(max_workers=6) as pool:
        records=[]
        for i,r in enumerate(pool.map(examine,jobs),1):
            records.append(r)
            if i % 250 == 0: print(i, flush=True)
    schemas=Counter(r["schema"] for r in records)
    output=dict(
        scope="The 1,863 frozen segmentation frames. Counts are ROS points, camera-visible points, or unique measured working pixels, as indicated.",
        manifests=LOCK["manifest_sha256"], raster_bytes_exact_against_frozen_index=len(records),
        return_probe="All native fields containing return or echo were inventoried. Also record flags and elongation, which do not count echoes.",
        raw_point_schemas=[dict(fields=[dict(name=n,dtype=t,offset=b) for n,t,b in layout],
                                point_step_bytes=step,frames=count) for (layout,step),count in schemas.items()],
        all=aggregate(records),validation_and_test=aggregate([r for r in records if r["role"]!="train"]),
        by_role={role:aggregate([r for r in records if r["role"]==role]) for role in ("train","validation","test")},
        by_recording={s:aggregate([r for r in records if r["session"]==s]) for s in sorted({r["session"] for r in records})})
    path=HERE/"return_audit.json"
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(output,indent=2,ensure_ascii=False)+"\n");tmp.replace(path)
    print("finished",output["all"]["native_fields_value_counts"]["is_2nd_return"],flush=True)
