"""Separate recording arrival delay, sensor header spacing and motion compensation mode."""
import json
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
RELEASE = PAPER / json.loads((PAPER / "training_protocol.json").read_text())["data"]["sample_root"]


def measure(role):
    header_gaps, arrivals, methods = [], [], Counter()
    for line in (PAPER / (role + ".jsonl")).read_text().splitlines():
        row = json.loads(line)
        rec = json.loads((RELEASE / row["frame_dir"] / "record.json").read_text())
        assert all(row[k] == rec[k] for k in ("sample_id", "camera_stamp_ns", "lidar_stamp_ns"))
        header_gaps.append(abs(row["lidar_stamp_ns"] - row["camera_stamp_ns"]) / 1e6)
        methods[rec["motion_method"]] += 1
        if role != "train":
            sensors = rec["source"]
            arrivals.append((sensors["lidar"]["receipt_ns"] - sensors["camera"]["receipt_ns"]) / 1e6)
    result = {"frames": len(header_gaps), "median_absolute_header_gap_ms": median(header_gaps),
              "motion_methods": dict(methods)}
    if arrivals:
        result.update(lidar_arrived_later=sum(dt > 0 for dt in arrivals), median_lidar_minus_camera_receipt_ms=median(arrivals))
    return result


if __name__ == "__main__":
    results = {role: measure(role) for role in ("train", "validation", "test")}
    results["units"] = "毫秒。帧头差表示配对扫描和图像的头时刻间隔；接收差为雷达消息接收时刻减去相机消息接收时刻。两者均不等于补偿后的物理对齐误差。"
    (HERE / "alignment_timing.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
