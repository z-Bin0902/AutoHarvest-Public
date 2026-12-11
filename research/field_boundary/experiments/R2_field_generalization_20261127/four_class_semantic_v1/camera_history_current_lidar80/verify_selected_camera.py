"""Replay the selected A weights directly from raw camera messages, without sensor or dataset reads during inference."""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from study import HERE, ROOT, SEEDS, camera_rows, digest, read, save_json, utc
from prepare_camera import camera_message
from paired_model import PairedFrames, PairedNet, teacher_model
from camera_only import segment

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    selected = read(HERE/"评测权重锁定.json")["models"]
    records = camera_rows("validation")
    indices = [next(i for i,v in enumerate(records) if v["action"] == a) for a in ("reuse","recovered","removed")]
    restricted = [False]
    def block(event, args):
        if restricted[0] and event == "open" and isinstance(args[0], (str,bytes,os.PathLike)):
            name = os.fsdecode(args[0])
            if name.startswith((str(ROOT.parents[4]), "/media/router/","/data/Lidar_Camera_Data/")):
                raise PermissionError(name)
    sys.addaudithook(block)
    verified=[]
    for seed in SEEDS:
        entry = next(r for r in selected if (r["arm"],r["seed"]) == ("A",seed))
        path = HERE/entry["file"]
        assert digest(path)==entry["sha256"]
        student = PairedNet("A", seed)
        student.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
        student.cuda().eval()
        teacher = teacher_model(seed)
        loader = PairedFrames("validation",seed,"A",supervision=False)
        for i in indices:
            r=records[i]
            current, rgb = camera_message(Path(r["current"]["db"]),r["current"]["id"])
            assert current==r["current"]
            old = r["previous"] or r["archived"]
            arrivals = [camera_message(Path(old["db"]),old["id"])]
            batch = loader.batch(np.array([i]))
            with torch.autocast("cuda",dtype=torch.float16):
                expected=student(batch).softmax(1)
            restricted[0]=True
            try:
                actual, chosen = segment(student,teacher,current,rgb,arrivals)
            finally:
                restricted[0]=False
            assert chosen==r["previous"]
            err=float((actual-expected).abs().max())
            assert torch.isfinite(actual).all() and err<.01
            verified.append(dict(seed=seed,epoch=entry["epoch"],sample=r["sample_id"],case=r["action"],
                                 max_probability_difference=err,identical_class_fraction=float((actual.argmax(1)==expected.argmax(1)).float().mean()),
                                 weight_sha256=entry["sha256"]))
    save_json(HERE/"已选A权重纯相机复验.json",dict(utc=utc(),runs=verified,field_data_reads_during_forward=0))
if __name__=="__main__":
    main()
