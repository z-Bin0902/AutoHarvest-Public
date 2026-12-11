"""Test height evidence per annotated region and single-frame RGB region overlap."""
import argparse
from collections import Counter
import numpy as np
import cv2
from height_features import INDEX, OUT, PLAN, read, save
from transects import WORK, dist

def components(mask):
    n,lab=cv2.connectedComponents(np.ascontiguousarray(mask,dtype=np.uint8),connectivity=8)
    return lab,np.bincount(lab.ravel(),minlength=n)

def region_iou(gt,ga,mask,valid):
    pred,pa=components((mask==3)&valid)
    both=(pred>0)&(gt>0)
    ids,over=np.unique(gt[both].astype("i8")*len(pa)+pred[both],return_counts=True)
    g,p=np.divmod(ids,len(pa))
    best=np.zeros(len(ga));np.maximum.at(best,g,over/(ga[g]+pa[p]-over))
    covered=np.bincount(gt[(mask==3)&valid],minlength=len(ga))
    return best,covered

def label_group(n,h):
    k=PLAN["minimum_component_high_returns"]
    if h>=k:return "high_seen"
    if n<k:return "insufficient"
    if h:return "one_or_two_high"
    return "no_exceedance_seen"

def summarize(rows):
    if not rows:return dict(regions=0)
    best=np.asarray([r["iou"] for r in rows])
    cover=np.asarray([r["covered"] for r in rows],np.int64).sum(0)
    area=sum(r["labeled_pixels"] for r in rows)
    return dict(regions=len(rows),frames=len({r["sample"] for r in rows}),sessions=len({r["session"] for r in rows}),
                labeled_pixels=area,geometric_points=sum(r["valid_heights"] for r in rows),
                detected_at_iou_50=(best>=PLAN["component_iou"]).sum(0).tolist(),
                display_seed_best_iou_distribution=dist(best[:,0]),
                region_ious_mean=best.mean(0).tolist(),pixel_fraction_called_impassable=(cover/area).tolist())

def run(threshold,kind):
    seeds=PLAN["seeds"]
    records=[]; high_classes=np.zeros(4,"i8")
    high_cm=np.zeros((len(seeds),4,4),"i8")
    tall_pred=np.zeros((len(seeds),4),"i8"); low_pred=np.zeros_like(tall_pred)
    den=Counter();frames=0
    for rec in INDEX:
        if rec["role"]!="validation":continue
        sid=rec["sample_id"]
        with np.load(OUT/"features/validation"/(sid+".npz")) as q, np.load(OUT/"rgb_outputs/validation"/(sid+".npz")) as m, np.load(WORK/(sid+".npz")) as w:
            cell=q["cell"];h=q["h_m"];cam=m["camera_mask"];y=w["sem"][1:-1]
            np.testing.assert_array_equal(cell,m["cell"])
            np.testing.assert_array_equal(m["measured_camera"],cam.reshape(3,-1)[:,cell])
        gt,ga=components(y==3);valid=y<4
        loc=gt.ravel()[cell];lab=y.ravel()[cell];pred=cam.reshape(3,-1)[:,cell]
        known=np.isfinite(h)
        high=known&(h>threshold);low=known&(h<=threshold)
        for k in range(3):
            tall_pred[k]+=np.bincount(pred[k,high&(lab==3)],minlength=4)
            low_pred[k]+=np.bincount(pred[k,low&(lab==3)],minlength=4)
            score=high&(lab<4)
            high_cm[k]+=np.bincount(lab[score].astype("i4")*4+pred[k,score],minlength=16).reshape(4,4)
        high_classes+=np.bincount(lab[high&(lab<4)],minlength=4)
        measured=np.bincount(loc,minlength=len(ga))
        nk=np.bincount(loc[known],minlength=len(ga))
        nh=np.bincount(loc[high],minlength=len(ga))
        by_seed=[region_iou(gt,ga,a,valid) for a in cam]
        for r in range(1,len(ga)):
            z=h[known&(loc==r)]
            third=float(np.partition(z,-3)[-3]) if len(z)>=3 else None
            assert (third is not None and third>threshold)==(nh[r]>=3)
            records.append(dict(sample=sid,session=rec["session"],component=r,labeled_pixels=int(ga[r]),
                                measured=int(measured[r]),valid_heights=int(nk[r]),over_height=int(nh[r]),
                                third_highest_measured_hag_m=third,
                                group=label_group(nk[r],nh[r]),iou=[float(one[0][r]) for one in by_seed],
                                covered=[int(one[1][r]) for one in by_seed]))
        den.update(labeled_pixels=int(ga[1:].sum()),measured=int(measured[1:].sum()),
                   valid_heights=int(nk[1:].sum()),over_height=int(nh[1:].sum()))
        frames+=1
    groups={k:summarize([r for r in records if r["group"]==k]) for k in ("high_seen","one_or_two_high","no_exceedance_seen","insufficient")}
    assert frames==370 and len(records)==sum(g["regions"] for g in groups.values())
    assert np.all(tall_pred.sum(1)==int(den["over_height"]))
    original=np.array(read(OUT/"rgb_audit.json")["validation_confusions"])
    forced=original-high_cm
    forced[:,:,3]+=high_cm.sum(2)
    np.testing.assert_array_equal(original.sum(2),forced.sum(2))
    def score_iou(a):
        tp=np.diagonal(a,axis1=1,axis2=2)
        return tp/(a.sum(1)+a.sum(2)-tp)
    report=dict(reference_type=kind,threshold_m=threshold,seeds=seeds,
                frames=frames,labeled_regions=len(records),counts=dict(den),groups=groups,
                overall=summarize(records),high_labeled_points_by_class=high_classes.tolist(),
                high_point_override=dict(original_iou=score_iou(original).tolist(),override_iou=score_iou(forced).tolist(),
                                         original=original.tolist(),forced=forced.tolist(),high_pixel_confusion=high_cm.tolist()),
                camera_class_counts_at_high_impassable_points=tall_pred.tolist(),
                camera_class_counts_at_other_height_supported_impassable_points=low_pred.tolist(),regions=records)
    name="machine" if kind=="user_measured_machine_top" else "sensor"
    save(OUT/("obstacles_"+name+".json"),report)
    print(name,threshold,dict(den),[(k,v.get("regions"),v.get("detected_at_iou_50")) for k,v in groups.items()],flush=True)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--machine-height-m",type=float);args=a.parse_args()
    cv2.setNumThreads(1)
    run(PLAN["reference_sensor_height_m"],"measured_IMU_center")
    if args.machine_height_m is not None:
        assert np.isfinite(args.machine_height_m) and args.machine_height_m>0
        run(args.machine_height_m,"user_measured_machine_top")

