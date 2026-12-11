"""Independently recompute exported cell moments and the reported tall-region count."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from height_features import INDEX,OUT,PLAN,digest,read,save

def check(rec):
    sid=rec["sample_id"];path=OUT/"features"/rec["role"]/(sid+".npz")
    assert digest(path)==MANIFEST[sid]["sha256"]
    with np.load(path) as z:
        h=z["h_m"].astype(float);grp=z["group"];n=z["n"];use=z["moments_valid"];known=z["ground_valid"]
        assert len(h)==len(grp)==rec["counts"][0] and np.all(np.diff(z["cell"])>0)
        if not rec["world"]:
            assert not known.any() and np.all(grp==-1) and np.isnan(h).all()
            return (0.,0.)
        np.testing.assert_array_equal(np.bincount(grp),n)
        np.testing.assert_array_equal(np.isfinite(h),known[grp])
        np.testing.assert_array_equal(use,known&(n>=PLAN["minimum_cell_returns"]))
        ids=use[grp];a=grp[ids]
        mean=np.bincount(a,weights=h[ids],minlength=len(n))/n
        var=np.bincount(a,weights=(h[ids]-mean[a])**2,minlength=len(n))/n
        assert np.isnan(z["mean_m"][~use]).all() and np.isnan(z["variance_m2"][~use]).all()
        errors=[float(np.max(np.abs(arr[use]-z[key][use]),initial=0)) for arr,key in [(mean,"mean_m"),(var,"variance_m2")]]
        np.testing.assert_allclose(mean[use],z["mean_m"][use],atol=2e-6,rtol=3e-6)
        np.testing.assert_allclose(var[use],z["variance_m2"][use],atol=2e-6,rtol=5e-6)
        return errors

MANIFEST=read(OUT/"feature_index.json")["frames"]
if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        e=np.array(list(pool.map(check,INDEX)))
    revisions={}
    for path in [OUT/"obstacles_sensor.json",OUT/"obstacles_machine.json"]:
        if not path.exists():continue
        obj=read(path);rows=obj["regions"];h=obj["threshold_m"]
        high=[r for r in rows if r["third_highest_measured_hag_m"] is not None and r["third_highest_measured_hag_m"]>h]
        assert len(high)==obj["groups"]["high_seen"]["regions"]
        np.testing.assert_array_equal((np.array([r["iou"] for r in high]).reshape(-1,3)>=.5).sum(0),
                                      obj["groups"]["high_seen"].get("detected_at_iou_50",[0,0,0]))
        revisions[path.name]=digest(path)
    save(OUT/"verification.json",dict(frames=len(INDEX),max_mean_roundoff_m=float(e[:,0].max()),max_variance_roundoff_m2=float(e[:,1].max()),
         geometry_file_hashes_verified=len(INDEX),region_results_sha256=revisions,segmentation_check_sha256=digest(OUT/"segmentation_check.json")))
    print("verified",len(INDEX),e.max(0),flush=True)

