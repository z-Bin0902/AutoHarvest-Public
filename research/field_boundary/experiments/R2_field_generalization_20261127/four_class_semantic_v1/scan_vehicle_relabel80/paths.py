"""Paths and data checks used on the training machine and the shared volume."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DS = HERE.parent
DATA = next(p for p in HERE.parents if (p / "field_boundary_fusion_R2_20261127").is_dir())
RELEASE = DATA / "field_boundary_fusion_R2_20261127"
QC = DS / "annotation_quality_control"
CLEAN = DS / "clean_fusion_full80"
SUP = DS / "vehicle_surface_probe/area_subtypes80/sensor_cache/samples"
DESK = DATA.parent / "Desktop/AutoHar_训练集重标_1335-1361"
SEEDS = (2411, 7351, 9817)
NAMES = {"F":"像素前融合","M":"编码器中融合"}
CLASSES = ["未收割作物","道路","已收区","不可通行区"]
H, W = 320, 416

def read(p):
    return json.loads(p.read_bytes())

def rows(p):
    return [json.loads(line) for line in p.read_text().splitlines()]

def save(p, obj):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1)+"\n", encoding="utf8")
    tmp.replace(p)

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()

def pixel_sha(a):
    return hashlib.sha256(a.tobytes(order="C")).hexdigest()

def frame(row):
    return RELEASE / row["frame_dir"] if "frame_dir" in row else SUP / row["sample_id"]

def jobs():
    lock = read(DS/"split_lock.json")
    groups = {}
    for role in ("train","validation","test"):
        f = DS/(role+".jsonl")
        assert digest(f)==lock["manifest_sha256"][f.name]
        groups[role] = rows(f)
    extra = rows(QC/"当前训练清单.jsonl")[-1:] + rows(QC/"待重标排除清单.jsonl")
    handoff={x["id"]:int(x["camera_stamp_ns"]) for x in read(DESK/"交接清单.json")}
    for entry in extra:
        rec = read(SUP/entry["id"]/"record.json")
        stamp=int(entry["stamp"]) if "stamp" in entry else handoff[entry["id"]]
        assert rec["session"]==entry["session"] and rec["camera_stamp_ns"]==stamp
        groups["train"].append({k:rec[k] for k in ("sample_id","session","family","camera_stamp_ns","lidar_stamp_ns")})
    assert [len(v) for v in groups.values()]==[1361,370,160]
    for key in ("sample_id","session","family","camera_stamp_ns","lidar_stamp_ns"):
        used = set()
        for role, rr in groups.items():
            current={r[key] for r in rr}
            assert used.isdisjoint(current), (role,key)
            used |= current
        if key != "session":
            assert len({r[key] for r in groups["train"][-28:]})==28
    for key in ("sample_id","camera_stamp_ns","lidar_stamp_ns","family"):
        assert {r[key] for r in groups["train"][:-28]}.isdisjoint(r[key] for r in groups["train"][-28:])
    return groups

