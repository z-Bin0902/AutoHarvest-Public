"""Check the five indexed studies and their sealed checkpoints against the archived runs."""
import csv
import re
from pathlib import Path
from urllib.parse import unquote

from study import BASE, HERE, LOCK, OLD, ROOT, digest, read, save_json, utc


def main():
    for key, rec in LOCK["source_files"].items():
        assert digest(ROOT / rec["relative_path"]) == rec["sha256"], key
    for name, expected in LOCK["manifest_sha256"].items():
        assert digest(ROOT / name) == expected
    index = ROOT.parent.parent / "实验索引.html"
    links = re.findall('href="([^"]+)"', index.read_text())
    assert all((index.parent / unquote(link)).exists() for link in links)
    point = ROOT / "point_sampling_reliability80"
    pixel = ROOT / "pixel_early_fusion80"
    depth = ROOT / "history_depth_fusion80"
    locks = [
        (BASE / "北区选模锁定.json", "selected"), (OLD / "评测权重锁定.json", "models"),
        (point / "weights_locked.json", "models"), (pixel / "评测权重锁定.json", "models"),
        (depth / "评测权重锁定.json", "models")]
    verified = []
    known = {}
    for seal, key in locks:
        archived = read(seal)[key]
        for item in archived:
            method = item.get("method", item.get("arm"))
            seed_dir = f"seed_{item['seed']}"
            if "file" in item:
                ck = ROOT / item["file"]
            elif method == "history":
                ck = depth / "runs" / seed_dir / "best_validation.pt"
            elif method in ("measured","local_fill"):
                ck = pixel / "runs" / method / seed_dir / "best_validation.pt"
            else:
                ck = BASE / method / seed_dir / "best_validation.pt"
            if ck not in known:
                known[ck] = digest(ck)
            sha = item.get("sha256", item.get("weights_sha256"))
            assert known[ck] == sha
            done = read(ck.parent / "complete.json")
            assert done["best_sha256"] == sha and done["best_epoch"] == item["epoch"]
        verified.append(dict(lock=str(seal.relative_to(ROOT)), sha256=digest(seal), entries=len(archived)))
    scores = OLD / "北区配对结果.csv"
    with scores.open(encoding="utf-8-sig") as f:
        ref = next(row for row in csv.DictReader(f) if row["方法"] == "前帧原位复制" and not row["对照"]
                   and row["区域"] == "whole" and row["指标"] == "mIoU")
    scores_files = [BASE / "北区测试汇总.csv", scores, point / "南北区逐指标与配对差值.csv",
                    pixel / "四类分割指标汇总.csv", depth / "南北区逐种子成绩.csv"]
    save_json(HERE / "归档核验.json", dict(utc=utc(), verified_index_links=len(links), frozen=LOCK["manifest_sha256"],
              releases=LOCK["source_files"], locks=verified, unique_sealed_checkpoints=len(known),
              score_files={str(f.relative_to(ROOT)):digest(f) for f in scores_files}, old_copy_north=ref,
              decisions={"training80":"无同位置纯相机前帧概率门。RGB 第80轮可作固定教师。",
                         "motion_semantic_prior80":"历史写入依赖雷达和导航；copy仅作历史参考。",
                         "point_sampling_reliability80":"基于原历史几何支持。",
                         "pixel_early_fusion80":"像素级点云或单帧深度通道，无本轮相机历史。",
                         "history_depth_fusion80":"历史扫描与导航补深度，无本轮相机历史。"},
              reusable_student_runs=0))
    print("sealed model files", len(known), "old copy mean", ref["均值"], flush=True)


if __name__ == "__main__":
    main()
