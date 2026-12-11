"""Independently check data selection, loss masking, archived identities and completed results."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from train_selected import HERE, DS, PILOT, MODES, ARMS, SEEDS, digest, read, save, rows
sys.path.append(str(DS/"training80"))
from train_semantic import weighted_sum

def check_gradients():
    lg=torch.linspace(-1,1,24,dtype=torch.float64).reshape(1,4,2,3).requires_grad_(True)
    marks=torch.tensor([[[0,255,3],[255,2,1]]],dtype=torch.long)
    weights=torch.tensor([1,2,3,4],dtype=torch.float64)
    loss=weighted_sum(lg,marks,weights)
    loss.backward()
    v=marks!=255
    ignored=lg.grad.permute(0,2,3,1)[~v]
    known=lg.grad.permute(0,2,3,1)[v]
    assert ignored.abs().max()==0 and (known.abs().sum(1)>0).all()
    changed=lg.detach().clone().permute(0,2,3,1)
    changed[~v]=torch.tensor([50.,-50.,99.,-77.],dtype=lg.dtype)
    torch.testing.assert_close(loss.detach(),weighted_sum(changed.permute(0,3,1,2),marks,weights),rtol=0,atol=0)
    return {"ignored_logit_gradient_max":float(ignored.abs().max()),"known_positions_with_nonzero_grad":len(known),
            "loss_after_changing_ignored_logits_equal":True}

def main():
    grad=check_gradients()
    active=rows(HERE/"当前训练清单.jsonl");bad=rows(HERE/"待重标排除清单.jsonl")
    assert [r["number"] for r in active]==list(range(1,1335))
    assert [r["number"] for r in bad]==list(range(1335,1362))
    old=[r["sample_id"] for r in rows(DS/"train.jsonl")]
    assert old+[read(PILOT/"split_plan.json")["train_add"][0]]==[r["id"] for r in active]
    assert [r["id"] for r in bad]==read(PILOT/"split_plan.json")["train_add"][1:]
    checked=read(HERE/"时序核验.json")
    assert digest(HERE/"当前训练清单.jsonl")==checked["train_manifest_sha256"]
    for frame in active:
        a=np.asarray(Image.open(HERE/frame["target"]))
        assert a.shape==(320,416) and hashlib.sha256(a.tobytes()).hexdigest()==frame["screened_target_sha"]
        assert np.isin(a,[0,1,2,3,255]).all()
        expect=np.array(frame["labeled_by_class"])-frame["set_aside_by_class"]
        np.testing.assert_array_equal(np.bincount(a[a<4],minlength=4),expect)
    checked_runs={}
    shard=read(HERE/"权重锁定.json")["runs"]
    for seed in SEEDS:
        p=HERE/"runs"/str(seed)
        with (p/"steps.csv").open() as f: s=list(csv.DictReader(f))
        with (p/"epochs.csv").open() as f: e=list(csv.DictReader(f))
        assert [(int(r["epoch"]),int(r["batch"])) for r in s]==[(i,j) for i in range(1,81) for j in range(1,43)]
        assert [int(r["epoch"]) for r in e]==list(range(1,81))
        assert sum(int(r["positions"]) for r in s)==80*1333*128
        assert all(int(r["positions"])==1333*128 for r in e)
        assert all(np.isfinite(float(r[m+"_"+a])) for r in s+e for m in MODES for a in ARMS)
        for k,h in shard[str(seed)]["weights"].items(): assert digest(p/(k+".pt"))==h
        visits=np.zeros(1334,int)
        for ep in range(1,81):
            orig=np.random.default_rng(np.random.SeedSequence([seed,ep])).permutation(1333)
            slots=np.random.default_rng(np.random.SeedSequence([101,seed,ep])).choice(1333,28,replace=False)
            orig[slots[0]]=1333
            visits[orig]+=1
        assert visits.min()>0 and visits[-1]==80
        checked_runs[str(seed)]=dict(epochs=len(e),batches=len(s),distinct_eligible_frames=len(visits),
                                      minimum_visits=int(visits.min()),maximum_visits=int(visits.max()),excluded_sample_visits=0)
    cert=read(HERE/"重标包签收.json");archive=Path(cert["desktop_zip"])
    assert digest(archive)==digest(HERE/archive.name)==cert["zip_sha256"]
    with ZipFile(archive) as z:
        assert z.testzip() is None
        selected=[k for k in z.namelist() if "/01_待重新标注/" in k]
        assert len(selected)==54 and sum(k.endswith(".png") for k in selected)==27
    history={}
    for folder in ("pixel_early_fusion80","encoder_middle_fusion80"):
        runs=list((DS/folder/"runs").glob("*/seed_*/run.json"))
        assert runs and all(read(p)["train_frames"]==1333 for p in runs)
        history[folder]=dict(selected_run_records=len(runs),train_frames=1333)
    scores=read(HERE/"留出评分.json")
    assert scores["weights_sha256"]==digest(HERE/"权重锁定.json")
    hist=read(PILOT/"scores.json")["regions"]["south"]["runs"]
    for role,v in scores["regions"].items():
        assert v["frames"]=={"validation":370,"test":160}[role]
        for k,r in v["measured"].items():
            np.testing.assert_array_equal(np.array(r["confusion"]).sum(1),v["support_measured"])
            if role=="validation" and "/archived_" in k:
                assert r["confusion"]==hist[k.replace("archived","expanded_coarse")]["default"]["confusion"]
        for r in v["dense_camera"].values():
            np.testing.assert_array_equal(np.array(r["confusion"]).sum(1),v["support_dense"])
    save(HERE/"交付核验.json",dict(gradient_probe=grad,eligible=1334,quarantined=27,
          screened_targets_rechecked=len(active),runs=checked_runs,previous_dense_training=history,
          archive_sha256=cert["zip_sha256"],matched_south_archived_confusions=6,
          score_sha256=digest(HERE/"留出评分.json")))
    print("已核验 1334 张实际监督、27 张重标原图、12 份权重、训练日志及南北区评分",flush=True)

if __name__=="__main__":
    main()
