"""从冻结数据集根目录或上一轮训练目录运行，复现六份锁定的南区预测。"""
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch

study = Path.cwd() / "vehicle_neighborhood_middle80"
sys.path.insert(0,str(study if study.is_dir() else Path.cwd()))
from compare import capture
from common3d import BASE, HERE, SEEDS, digest, read
from fusion_data import Frames as ProjectedFrames, P
from point_data import PointFrames
from point_net import PointNet, ReferenceNet


def main(out):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    weights = torch.tensor(P["objective"]["class_weights"], device="cuda", dtype=torch.float32)
    locks = {r["seed"]: r for r in read(HERE / "评测权重锁定.json")["models"]}
    older = {r["seed"]: r for r in read(BASE / "评测权重锁定.json")["models"] if r["arm"] == "M"}
    archived = {(r["encoder"], r["seed"]): r for r in read(HERE / "整图评分.json")["runs"]
                if r["role"] == "validation"}
    ids = read(HERE / "validation_inputs.json")["ordered_ids"]
    checks = []
    for seed in SEEDS:
        for encoder, loader, network, checkpoint in (
                ("reference", ProjectedFrames, ReferenceNet, BASE / older[seed]["file"]),
                ("vehicle", PointFrames, PointNet, HERE / locks[seed]["file"])):
            expected = archived[encoder, seed]
            sha = digest(checkpoint)
            assert sha == expected["weight_sha256"]
            frames = loader("validation", seed, "M")
            assert [r["sample_id"] for r in frames.rows] == ids
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            assert state["epoch"] == expected["epoch"] and state["seed"] == seed
            model = network("M", seed)
            model.load_state_dict(state["model"], strict=True)
            result, prediction = capture(model, frames, weights, True)
            assert result["confusion"] == expected["confusion"]
            assert prediction.shape == (370,320,416)
            np.save(out / f"{encoder}_{seed}.npy", prediction)
            checks.append(dict(encoder=encoder, seed=seed, epoch=state["epoch"], sha256=sha,
                               full_validation_confusion=result["confusion"]))
            print(encoder, seed, "370帧混淆矩阵逐项复现", flush=True)
            del model, frames, state, prediction
            gc.collect()
            torch.cuda.empty_cache()
    (out / "模型核验.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))

