"""Stratify the frozen southern holdout by measured optical depth in metres."""
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "history_depth_fusion80"
sys.path.insert(0, str(STUDY))
import south_depth_check as audit


def summary(reference, prediction, mask):
    available = mask & (prediction > 0)
    error = np.abs(reference[available] - prediction[available]).astype(np.float64)
    return {
        "hidden": int(mask.sum()),
        "estimated": len(error),
        "coverage": len(error) / int(mask.sum()) if mask.any() else None,
        "mae_m": float(error.mean()) if len(error) else None,
        "p50_m": float(np.median(error)) if len(error) else None,
        "p90_m": float(np.percentile(error, 90)) if len(error) else None,
        "p95_m": float(np.percentile(error, 95)) if len(error) else None,
        "min_m": float(error.min()) if len(error) else None,
        "max_m": float(error.max()) if len(error) else None,
        "over_1m": int((error > 1).sum()),
    }


def main():
    locked = audit.read(STUDY / "南区遮点深度对照.json")
    settings = audit.read(audit.prior.SPEC)
    y, x = np.indices((audit.H, audit.W))
    reference, local, combined = [], [], []
    for i, (row, old) in enumerate(zip(audit.sampled_rows(), locked["frames"])):
        assert row["sample_id"] == old["id"]
        folder = audit.fusion.OUT / row["frame_dir"]
        record = audit.read(folder / "record.json")
        raster = np.load(audit.prior.raster_path(row), allow_pickle=False)
        truth = raster[:, :, 0].astype(np.float32) * 50
        hidden = (x // 4 + 2 * ((y - 1) // 4) + i) % 4 == 0
        target = hidden & (truth > 0) & (truth < 49.9)
        assert int(target.sum()) == old["hidden"]
        raster[hidden] = 0
        single = audit.local_depth(raster, settings).astype(np.float32) * 50
        both = single.copy()
        camera, current, previous = audit.sources(record)
        tc = camera["stamp_ns"]
        try:
            nav, _ = audit.navigation(folder / "navigation.npz", tc, camera["receipt_ns"])
            motion = audit.PastMotion(nav, tc)
            _, depth, firing, _ = audit.collect(record, camera, current, motion)
            holes = ((single == 0) & target).ravel()
            cells, values, _, _, _ = audit.agreed(depth, firing, holes, tc)
            flags, _ = audit.image_check(cells, values, camera, previous, motion)
            both.ravel()[cells[flags != 2]] = values[flags != 2]
        except audit.rec.PoseSupportError:
            pass
        assert int(np.count_nonzero(both[target]) - np.count_nonzero(single[target])) == old["kept"]
        reference.append(truth[target])
        local.append(single[target])
        combined.append(both[target])
    assert len(reference) == len(locked["frames"]) == 26
    truth = np.concatenate(reference)
    assert len(truth) == locked["hidden"]
    results = {}
    for method, parts in [("local_only", local), ("local_plus_checked", combined)]:
        prediction = np.concatenate(parts)
        total = summary(truth, prediction, np.ones(len(truth), bool))
        check = locked["scores"][method]
        assert total["estimated"] == check["n"] and total["over_1m"] == check["over_1m"]
        assert abs(total["mae_m"] - check["mae_m"]) < 1e-6
        bins = [{"lower_m": lo, "upper_m": hi, **summary(truth, prediction, (truth >= lo) & (truth < hi))}
                for lo, hi in [(0, 10), (10, 20), (20, 49.9)]]
        assert sum(v["hidden"] for v in bins) == total["hidden"]
        results[method] = {"overall": total, "by_depth": bins}
    out = {
        "scope": "南区8段录制26帧，沿用4×4分块遮住当前实测点的冻结试验。分档用相机光轴实测深度，左闭右开。覆盖率分母为本档遮住的点。误差统计仅包含得到估值的位置。",
        "source_limit": "与冻结试验相同，历史录包的 rosbag2_23.db3 分片报告损坏。已逐帧核对历史补回数和总误差统计。天然无回波位置缺少独立深度真值。",
        "methods": {"local_only": "当前扫描局部补深度", "local_plus_checked": "当前扫描局部补深度，空处再用经过运动补偿和图像一致性检查的历史点"},
        "original": "../history_depth_fusion80/南区遮点深度对照.json",
        "frame_ids": [f["id"] for f in locked["frames"]],
        "results": results,
    }
    output = HERE / "南区深度按距离复核.json"
    output.write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
