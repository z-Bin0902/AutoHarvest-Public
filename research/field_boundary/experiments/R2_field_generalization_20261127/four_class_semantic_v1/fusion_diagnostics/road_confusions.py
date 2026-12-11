"""Road errors on the frozen southern and northern sets, with a same-pixel F/M check."""
from pathlib import Path
import hashlib
import json

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "legacy_dual_backbone_eval"
STUDIES = {"A_B": "camera_history_current_lidar80", "F_M": "encoder_middle_fusion80"}
SEEDS = [2411, 7351, 9817]
CLASSES = ["未收割作物", "道路", "已收区", "不可通行区"]
OTHER = [0, 2, 3]
ROLES = {"validation": 370, "test": 160}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def road(cm):
    cm = np.asarray(cm)
    assert cm.shape == (4, 4) and np.all(cm >= 0)
    row = cm[1]
    col = cm[:, 1]
    actual = int(row.sum())
    predicted = int(col.sum())
    tp = int(cm[1, 1])
    fp = predicted - tp
    return dict(all_valid=int(cm.sum()), true_road=actual, predicted_road=predicted, tp=tp,
                fn=actual - tp, fp=fp, road_to_all_classes=row.tolist(), all_classes_to_road=col.tolist(),
                actual_by_class=cm.sum(1).tolist(),
                recall=tp / actual, precision=tp / predicted, iou=tp / (actual + fp),
                fn_by_destination_per_true_road=[int(row[i]) / actual for i in OTHER],
                fp_by_source_per_source_class=[int(col[i]) / int(cm[i].sum()) for i in OTHER],
                fraction_of_fp_by_source=[int(col[i]) / fp for i in OTHER])


def averages(runs):
    # Arithmetic mean of three runs on the SAME pixels, not a pooled 3x data set.
    return {k: np.mean([r[k] for r in runs], axis=0).tolist() for k in runs[0]}


def delta(first, second):
    return {k: (np.array(second[k]) - first[k]).tolist() for k in first}


def legacy(role, manifest, summary):
    published = summary["results"][role]["results"]["single"]["scores"]
    pooled = {k: np.zeros((4, 4), np.int64) for k in published}
    for sid in manifest:
        frame = read(OLD / "frames/single" / role / (sid + ".json"))
        assert frame["status"] == "scored" and frame["sample_id"] == sid
        for k in pooled:
            pooled[k] += frame["confusion"][k]
    for k, cm in pooled.items():
        np.testing.assert_array_equal(cm, published[k]["confusion"])
    results = {k: road(cm) for k, cm in pooled.items()}
    changes = {}
    for a, b in [("point_rgb", "point_fused"), ("full_rgb", "full_overlay"),
                 ("supported_rgb", "supported_fused")]:
        assert results[a]["actual_by_class"] == results[b]["actual_by_class"]
        changes[b + "_minus_" + a] = delta(results[a], results[b])
    return {"readouts": results, "differences": changes}


def latest(study, role, runs):
    arms = study.split("_")
    stats = {}
    for arm in arms:
        selected = sorted([r for r in runs if r["arm"] == arm and r["role"] == role],
                          key=lambda x: x["seed"])
        assert [r["seed"] for r in selected] == SEEDS and all(r["frames"] == ROLES[role] for r in selected)
        each = {str(r["seed"]): road(r["confusion"]) for r in selected}
        assert len({r["true_road"] for r in each.values()}) == 1
        stats[arm] = {"per_seed": each, "mean": averages(list(each.values()))}
    paired = {str(seed): delta(stats[arms[0]]["per_seed"][str(seed)], stats[arms[1]]["per_seed"][str(seed)])
              for seed in SEEDS}
    return {"arms": stats, "paired_differences": paired, "mean_paired_difference": averages(list(paired.values()))}


def pixel_transitions(manifest, runs, source_hashes):
    study = ROOT / STUDIES["F_M"]
    preds = study / "北区预测_2411.npz"
    target = ROOT / STUDIES["A_B"] / "targets/test.npy"
    done = read(study / "评分完成.json")
    for p, expected in [(preds, done["files"][preds.name]), (target, done["target_sha256"])]:
        h = digest(p)
        assert h == expected, p
        source_hashes[str(p.relative_to(ROOT))] = h
    gt = np.load(target, mmap_mode="r")
    cube = np.zeros((4, 4, 4), np.int64)
    with np.load(preds, allow_pickle=False) as f:
        assert f["sample_id"].tolist() == manifest
        early, mid = f["F"], f["M"]
        assert early.shape == mid.shape == gt.shape == (160, 320, 416)
        for y, a, b in zip(gt, early, mid):
            ok = y < 4
            assert np.isin(y, [0, 1, 2, 3, 255]).all() and (a < 4).all() and (b < 4).all()
            cube += np.bincount(16*y[ok] + 4*a[ok] + b[ok], minlength=64).reshape(4, 4, 4)
    for arm, cm in [("F", cube.sum(2)), ("M", cube.sum(1))]:
        ref = next(r for r in runs if r["seed"] == 2411 and r["role"] == "test" and r["arm"] == arm)
        np.testing.assert_array_equal(cm, ref["confusion"])
    cross = cube[1]
    repaired = int(cross[OTHER, 1].sum())
    lost = int(cross[1, OTHER].sum())
    return {"seed": 2411, "frames": len(manifest), "axes": ["前融合预测", "中融合预测"],
            "condition": "人工标注为道路", "true_road_pixels": int(cross.sum()),
            "paired_prediction_matrix": cross.tolist(), "both_correct": int(cross[1, 1]),
            "both_wrong": int(cross.sum() - cross[1].sum() - repaired),
            "F_wrong_M_correct": repaired, "F_correct_M_wrong": lost,
            "corrections_by_F_wrong_class": cross[OTHER, 1].tolist(),
            "regressions_by_M_wrong_class": cross[1, OTHER].tolist(),
            "net_additional_true_positive": repaired - lost,
            "net_recall_difference_pp": 100 * (repaired - lost) / int(cross.sum())}


def main():
    summary_file = OLD / "迁移评估.json"
    summary = read(summary_file)
    assert summary["classes"] == CLASSES and summary["confusion_axes"] == ["true", "predicted"]
    sources = {str(summary_file.relative_to(ROOT)): digest(summary_file)}
    manifests = {}
    old = {}
    studies = {}
    lock = read(ROOT / "split_lock.json")
    for role in ROLES:
        p = ROOT / (role + ".jsonl")
        sources[p.name] = digest(p)
        assert sources[p.name] == lock["manifest_sha256"][p.name]
        ids = [json.loads(l)["sample_id"] for l in p.read_text().splitlines()]
        assert len(set(ids)) == len(ids) == ROLES[role]
        manifests[role] = ids
        old[role] = legacy(role, ids, summary)
    raw = {}
    for name, folder in STUDIES.items():
        p = ROOT / folder / "分区混淆矩阵.json"
        sources[str(p.relative_to(ROOT))] = digest(p)
        assert sources[str(p.relative_to(ROOT))] == read(p.parent / "评分完成.json")["files"][p.name]
        data = read(p)
        assert (data["rows"], data["columns"], data["ignore"]) == ("ground truth", "prediction", 255)
        raw[name] = data["runs"]
        studies[name] = {role: latest(name, role, raw[name]) for role in ROLES}
    transfers = pixel_transitions(manifests["test"], raw["F_M"], sources)
    out = {"class_order": CLASSES, "road_id": 1, "other_class_ids_for_3_element_arrays": OTHER,
           "notes": ["road_to_all_classes 从真道路读取一行；all_classes_to_road 从预测道路读取一列。",
                     "非道路类别按 [未收割作物、已收区、不可通行区] 排列；概率和 IoU 以 0–1 表示。",
                     "旧模型 point 以有效弱标注点为分母，supported 和 full 分别为有点支持像素和整图有效标注像素。",
                     "各新模型比较同一批有效像素。每一项均按同一随机种子配对，随后对三种子算术平均。均值中的像素数可为小数。"],
           "legacy_single": old, "trained_pairs": studies, "paired_north_2411": transfers,
           "source_sha256": sources}
    target = HERE / "road_confusions.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(target)
    print(json.dumps(transfers, ensure_ascii=False))


if __name__ == "__main__":
    main()
