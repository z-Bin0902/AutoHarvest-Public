"""Check the supplemental raster against the paper's original implementation and test the real loss."""
from pathlib import Path
import sqlite3
import hashlib
import tempfile

import numpy as np

from clean_data import OUT,DS,QC,OLD,SEEDS,P,digest,read,save_json,epoch_draws,lines
from score_full import gradient_check
import semantic_data

def main():
    proof=read(OUT/"训练输入核验.json")
    sp=proof["S21"]
    ref=sp["lidar"];db=Path(ref["db"])
    with sqlite3.connect(db.as_uri()+"?mode=ro&immutable=1",uri=True) as conn:
        row=conn.execute("SELECT t.name,m.timestamp,m.data FROM messages m JOIN topics t ON m.topic_id=t.id WHERE m.id=?",
                         (ref["id"],)).fetchone()
    assert row[1]==ref["receipt_ns"] and hashlib.sha256(row[2]).hexdigest()==ref["cdr_sha256"]
    base=DS/"vehicle_surface_probe/area_subtypes80/sensor_cache/samples/S21"
    with tempfile.TemporaryDirectory() as tmp:
        earlier=semantic_data.OUT
        try:
            semantic_data.OUT=Path(tmp)
            independent=semantic_data.lidar_image(base,"S21")
        finally:semantic_data.OUT=earlier
    with np.load(OUT/"S21_inputs.npz") as z:
        np.testing.assert_array_equal(z["geometry"][0,:3],independent.transpose(2,0,1))
        np.testing.assert_array_equal(z["geometry"][0,3],independent[:,:,0]>0)
    allowed=lines(QC/"当前训练清单.jsonl")
    prior_counts=read(QC/"实际可采样位置.json")
    train_mask=np.load(OUT/"clean_train_targets.npy",mmap_mode="r")
    measured=np.zeros(4,np.int64)
    for i,(item,ref_counts) in enumerate(zip(allowed,prior_counts)):
        assert item["id"]==ref_counts["id"] and item["number"]==ref_counts["number"]==i+1
        raster=independent if item["id"]=="S21" else np.load(DS/"training80/lidar_raster"/(item["id"]+".npy"),mmap_mode="r")
        y=train_mask[i]
        counts=np.bincount(y[(y<4)&(raster[:,:,0]>0)],minlength=4)
        np.testing.assert_array_equal(counts,ref_counts["screened"])
        measured+=counts
    assert len(allowed)==len(prior_counts)==len(train_mask)==1334
    unmeasured=np.array(proof["valid_by_class"])-measured
    assert (unmeasured>0).all()
    sampling={}
    for seed in SEEDS:
        slots=[]
        for e in range(1,81):
            order,aug=epoch_draws(seed,e,1334,P)
            assert len(set(order.tolist()))==len(order)==1334 and aug.shape==(1334,2)
            slots.append(int(np.flatnonzero(order==1333)[0])//8+1)
        sampling[seed]=dict(visits=80,distinct_batches=int(len(set(slots))))
    save_json(OUT/"掩膜与实测输入复验.json",
              dict(loss=gradient_check(),current_lidar=ref["cdr_sha256"],lidar_topic=row[0],s21_geometry_bit_exact=True,
                   s21_visits=sampling,supervised_with_measured_lidar=measured.tolist(),
                   supervised_without_measured_lidar=unmeasured.tolist(),input_proof_sha256=digest(OUT/"训练输入核验.json")))

if __name__=="__main__":
    main()
