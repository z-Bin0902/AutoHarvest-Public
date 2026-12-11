"""Replay the archived one-graph-at-a-time validation loop on two R2 samples."""
from unittest.mock import patch

import numpy as np
import torch

from legacy_paths import FUSION, HERE, checkpoint, read, rows, save, sha
from image_features import load_sequence
from point_inputs import load_points
import point_engine
import point_models
import train_fusion as archived
import evaluate


def reference(sample, features, times, model, temporal):
    xyz = sample["xyz"]

    def graphs(_record):
        for idx in point_engine.chunks(len(xyz), sample["sample_id"], size=4096):
            yield point_models.geometry(xyz[idx]), idx

    # Adapt file reads only. The original validate function performs the graph transfer,
    # pixel normalization, model forward, softmax voting and confusion accumulation.
    with patch.multiple(archived.data,
                        vit_features=lambda *_: (features, times),
                        image_target=lambda _: (None, sample["box"], sample["shape"]),
                        cloud=lambda _: (xyz, sample["labels"]),
                        alignment=lambda *_: (sample["pixel"], sample["visible"]),
                        get_validation_graphs=graphs):
        record = {"sample_id": sample["sample_id"]}
        result = archived.validate(model, [record], {"temporal": temporal}, {"point": torch.ones(4)})
    assert result["all_source_points_covered"] and result["samples"] == 1
    return result["point"]["confusion"]


@torch.inference_mode()
def check(role, row, variant):
    sid = row["sample_id"]
    temporal = variant == "temporal"
    seal = read(HERE / "权重锁定.json")
    weight = checkpoint(variant)
    assert sha(weight) == seal["models"][variant]["sha256"]
    model = archived.FusionModel(temporal=temporal)
    model.load_state_dict(torch.load(weight, weights_only=False, map_location="cpu")["model"], strict=True)
    model.cuda().eval()
    sample = load_points(row)
    features, times = load_sequence(sid, temporal)
    original = reference(sample, features, times, model, temporal)
    result_path = HERE / "frames" / variant / role / f"{sid}.json"
    if result_path.exists():
        produced = read(result_path)
        assert produced["status"] == "scored" and produced["weights_sha256"] == sha(weight)
        assert produced["sample_id"] == sid and produced["variant"] == variant
        new = produced["confusion"]["point_fused"]
        source = str(result_path.relative_to(HERE))
    else:
        new = evaluate.infer_frame(model, features, times, sample, sample["work_labels"])["point_fused"]
        source = "evaluate.infer_frame"
    diff = np.subtract(original, new)
    checked = dict(sample_id=sid, split=role, variant=variant, frames=len(features),
                   selected_points=len(sample["xyz"]), scored_points=int(np.sum(original)),
                   reference_confusion=original, transfer_confusion=new,
                   max_abs_cell_difference=int(abs(diff).max()), exact=bool(np.all(diff == 0)),
                   transfer_result_source=source, weights_sha256=sha(weight))
    return checked


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    records = rows("validation")
    chosen = {}
    for r in records:
        p = HERE / "image_cache/temporal" / (r["sample_id"] + ".json")
        if p.exists() and read(p)["complete"]:
            chosen = r
            break
    assert chosen, "No complete southern five-frame sequence indexed yet"
    checks = [check("validation", records[0], "single"), check("validation", chosen, "temporal")]
    report = {"reference_loop": str((FUSION / "train_fusion.py").relative_to(FUSION.parent.parent)),
              "reference_sha256": sha(FUSION / "train_fusion.py"),
              "transfer_sha256": sha(HERE / "evaluate.py"),
              "verification": "旧 validate 函数原样执行，按每批一个图从 XYZ 独立重建所有分块并累计软投票；两实现共用新样本的点输入和相机特征。",
              "checks": checks, "all_exact": all(r["exact"] for r in checks)}
    save(HERE / "inference_parity.json", report)
    print([(r["variant"], r["scored_points"], r["exact"]) for r in checks], flush=True)
    assert report["all_exact"], report
