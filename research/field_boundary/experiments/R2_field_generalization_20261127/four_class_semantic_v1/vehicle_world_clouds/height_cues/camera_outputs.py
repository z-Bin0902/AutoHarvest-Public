"""Re-run the three locked current-RGB segmenters. Geometry only indexes their outputs."""
import sys
from pathlib import Path

import numpy as np
import torch

from height_features import DS, INDEX, OUT, PLAN, WORLD, digest, read, save, save_npz
sys.path.insert(0,str(DS/"training80"))
from files import contract, run_folder
from semantic_data import Frames
from semantic_model import FourClassNet

@torch.inference_mode()
def main():
    protocol,lock=contract()
    selections=read(DS/"training80/北区选模锁定.json")["selected"]
    seeds=PLAN["seeds"]
    models=[]
    expected=[]
    for seed in seeds:
        entry=next(e for e in selections if e["seed"]==seed and e["method"]=="rgb")
        folder=run_folder("rgb",seed)
        weights=folder/"best_validation.pt"
        assert digest(weights)==entry["sha256"]
        model=FourClassNet("rgb",seed,protocol).cuda().eval()
        model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True)["model"])
        models.append(model)
        expected.append(read(folder/"history.json")["epochs"][entry["epoch"]-1]["validation"]["confusion"])
    lookup={r["sample_id"]:r for r in INDEX}
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    audit={}
    for role in ("train","validation"):
        dest=OUT/"rgb_outputs"/role
        dest.mkdir(parents=True,exist_ok=True)
        frames=Frames(role,"rgb",protocol,lock)
        cm=np.zeros((len(seeds),4,4),"i8")
        for begin in range(0,frames.size,8):
            indices=np.arange(begin,min(begin+8,frames.size))
            rgb=frames.batch(indices)["rgb"]
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                scores=[model({"rgb":rgb}) for model in models]
            mask=torch.stack([logit.argmax(1) for logit in scores]).byte().cpu().numpy()
            margin=torch.stack([logit[:,0]-logit[:,2] for logit in scores]).float().cpu().numpy()
            for i,idx in enumerate(indices):
                sid=frames.rows[idx]["sample_id"];rec=lookup[sid]
                with np.load(WORLD/rec["path"]) as z:
                    flat=z["cell"][:rec["counts"][0]].copy()
                # The frozen segmentation canvas has one top padding row.
                ids=flat+416; masks=mask[:,i]
                arrays=dict(cell=flat,measured_camera=masks.reshape(len(seeds),-1)[:,ids],
                            crop_minus_harvest_logits=margin[:,i].reshape(len(seeds),-1)[:,ids])
                if role=="validation":
                    arrays["camera_mask"]=masks[:,1:-1].copy()
                    y=frames.labels[idx].astype("i4").ravel()
                    for k in range(len(seeds)):
                        cm[k]+=np.bincount(y*4+masks[k].ravel(),minlength=16)[:16].reshape(4,4)
                save_npz(dest/(sid+".npz"),arrays)
            if begin%240==0:print(role,begin,"/",frames.size,flush=True)
        if role=="validation":
            np.testing.assert_array_equal(cm,expected)
        audit[role]=dict(frames=frames.size,validation_confusion_verified=(role=="validation"))
        del frames
    save(OUT/"rgb_audit.json",dict(seeds=seeds,weights=[e for e in selections if e["method"]=="rgb"],
         method="current RGB only; no temporal, geometric or navigation inputs to inference",
         roles=audit,validation_confusions=expected))
    print("RGB completed",flush=True)
if __name__=="__main__":
    main()

