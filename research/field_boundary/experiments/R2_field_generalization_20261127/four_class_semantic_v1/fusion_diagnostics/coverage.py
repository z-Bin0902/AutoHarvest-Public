"""Measure direct LiDAR support for annotated pixels and image-head mistakes."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "legacy_dual_backbone_eval"
CLASSES = ["未收割作物", "道路", "已收区", "不可通行区"]


def measures(confusion):
    annotated = [sum(row) for row in confusion]
    missed = [total - row[i] for i, (row, total) in enumerate(zip(confusion, annotated))]
    return annotated, missed


def count_frame(frame):
    cm = frame["confusion"]
    full, errors = measures(cm["full_rgb"])
    supported, covered_errors = measures(cm["supported_rgb"])
    return {"annotated_pixels": full, "supported_pixels": supported,
            "rgb_errors_on_true_class": errors, "supported_rgb_errors_on_true_class": covered_errors}


def summarize(frames):
    assert frames
    totals = {k: [sum(r[k][i] for r in frames) for i in range(4)] for k in frames[0]}
    def fraction(a, b):
        return [x / y if y else None for x, y in zip(totals[a], totals[b])]
    assert all(a <= b for a, b in zip(totals["supported_pixels"], totals["annotated_pixels"]))
    return {**totals, "frames": len(frames),
            "coverage": fraction("supported_pixels", "annotated_pixels"),
            "error_coverage": fraction("supported_rgb_errors_on_true_class", "rgb_errors_on_true_class")}


def main():
    summary = json.loads((ARCHIVE / "迁移评估.json").read_text())
    result = {"classes": CLASSES, "grid": [320, 416], "source": "legacy_dual_backbone_eval/frames/single",
              "definition": "同一有效人工类别像素中，具有可见实测回波的唯一像素占比。定位后先按深度取最近回波，再读取标注。误分覆盖率的分母为十月单帧模型图像辅助头误分的该类真值像素。"}
    for role in ("validation", "test"):
        manifest = [json.loads(line) for line in (ROOT / (role + ".jsonl")).read_text().splitlines()]
        sessions = {}
        for row in manifest:
            sid = row["sample_id"]
            frame = json.loads((ARCHIVE / "frames/single" / role / (sid + ".json")).read_text())
            assert frame["status"] == "scored" and frame["session"] == row["session"] and frame["sample_id"] == sid
            sessions.setdefault(row["session"], []).append(count_frame(frame))
        aggregate = summarize([r for frames in sessions.values() for r in frames])
        ref = summary["results"][role]["results"]["single"]["scores"]
        assert aggregate["annotated_pixels"] == ref["full_rgb"]["class_support"]
        assert aggregate["supported_pixels"] == ref["supported_rgb"]["class_support"]
        result[role] = {"all_sessions": aggregate, "by_session": {s: summarize(f) for s, f in sessions.items()}}
    path = Path(__file__).with_name("coverage.json")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    tmp.replace(path)


if __name__ == "__main__":
    main()
