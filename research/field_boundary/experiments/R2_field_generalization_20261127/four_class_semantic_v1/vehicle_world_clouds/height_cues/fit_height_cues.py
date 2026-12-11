"""Paired test of two local height moments with fixed single-frame camera predictions."""
from hashlib import sha256

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from height_features import INDEX, OUT, PLAN, WORLD, digest, read, save
from transects import WORK

SEEDS=PLAN["seeds"]
ARMS=("rgb_calibration","rgb_height_calibration")

def load_points(rec):
    role,sid=rec["role"],rec["sample_id"]
    geom=OUT/"features"/role/(sid+".npz")
    with np.load(geom) as g, np.load(WORLD/rec["path"]) as c, np.load(OUT/"rgb_outputs"/role/(sid+".npz")) as cam, np.load(WORK/(sid+".npz")) as w:
        cell=g["cell"];n=len(cell)
        np.testing.assert_array_equal(cell,c["cell"][:n]);np.testing.assert_array_equal(cell,cam["cell"])
        mask=w["sem"][1:-1];truth=mask.ravel()[cell];pred=cam["measured_camera"];score=cam["crop_minus_harvest_logits"]
        pos=c["vehicle_xyz"][:n,0]
        good=np.zeros(n,bool);f=np.zeros((n,2),dtype=float)
        if rec["world"]:
            grp=g["group"];lo,hi=PLAN["near_x_m"]
            good=g["moments_valid"][grp]&(pos>=lo)&(pos<=hi)
            f[good]=np.column_stack([g["mean_m"][grp[good]],g["variance_m2"][grp[good]]])
        all_pred=cam["camera_mask"] if role=="validation" else None
    assert np.isfinite(f).all() and np.isfinite(score).all()
    return cell,truth,mask,pred,all_pred,score,good,f

def fit(x,y):
    mu=x.mean(0);scale=np.maximum(x.std(0),1e-9)
    a=(x-mu)/scale
    penalty=PLAN["logistic_l2"]
    def obj(w):
        logit=a@w[:-1]+w[-1];res=expit(logit)-y
        loss=np.mean(np.logaddexp(0.,logit)-y*logit)+.5*penalty*(w[:-1]@w[:-1])
        grad=np.r_[a.T@res/len(y)+penalty*w[:-1],res.mean()]
        return loss,grad
    sol=minimize(obj,np.zeros(x.shape[1]+1),jac=True,method="L-BFGS-B",options=dict(maxiter=500,ftol=1e-12,gtol=1e-8))
    assert sol.success and np.isfinite(sol.x).all(),sol.message
    return dict(mean=mu.tolist(),scale=scale.tolist(),weights=sol.x.tolist())

def predict(x,model):
    a=(x-np.array(model["mean"]))/np.array(model["scale"]);w=np.array(model["weights"])
    return np.where(a@w[:-1]+w[-1]>=0,0,2).astype(np.uint8)

def train():
    samples=[[] for _ in SEEDS];ys=[[] for _ in SEEDS]
    for rec in INDEX:
        if rec["role"]!="train":continue
        _,y,_,original,_,m,good,feat=load_points(rec)
        candidates=np.flatnonzero(good & np.isin(y,[0,2]))
        if len(candidates)>PLAN["train_points_per_frame"]:
            rng=np.random.default_rng(int.from_bytes(sha256(rec["sample_id"].encode()).digest()[:8],"little"))
            candidates=rng.choice(candidates,size=PLAN["train_points_per_frame"],replace=False)
        for k in range(len(SEEDS)):
            ids=candidates[np.isin(original[k,candidates],[0,2])]
            if len(ids):
                samples[k].append(np.column_stack((m[k,ids],feat[ids])))
                ys[k].append((y[ids]==0).astype(float))
    models={}
    for k,seed in enumerate(SEEDS):
        x,y=np.vstack(samples[k]),np.concatenate(ys[k])
        models[str(seed)]=dict(training_points=len(y),training_crop=int(y.sum()),
                               rgb_calibration=fit(x[:,:1],y),rgb_height_calibration=fit(x,y))
    save(OUT/"calibrations.json",dict(input_columns=["rgb_crop_minus_harvest_logits","mean_m","variance_m2"],models=models))
    return models

def confusion(y,p):
    return np.bincount(4*y.astype(np.int32).ravel()+p.ravel(),minlength=16)[:16].reshape(4,4)

def metrics(cm):
    union=cm.sum(0)+cm.sum(1)-cm.diagonal()
    iou=cm.diagonal()/np.maximum(1,union)
    return dict(confusion=cm.tolist(),iou=iou.tolist(),miou=float(np.mean(iou[union>0])))

def score(models):
    sums=np.zeros((len(SEEDS),3,4,4),dtype=np.int64)
    measured_cm=np.zeros_like(sums)
    candidate_counts=np.zeros(len(SEEDS),np.int64)
    for rec in INDEX:
        if rec["role"]!="validation":continue
        cell,y,mask,original,full,margin,good,feat=load_points(rec)
        for k,seed in enumerate(SEEDS):
            np.testing.assert_array_equal(full[k].ravel()[cell],original[k])
            ids=np.flatnonzero(good & np.isin(original[k],[0,2]))
            candidate_counts[k]+=int((y[ids]<4).sum())
            base=confusion(mask,full[k])
            base_local=confusion(y[ids],original[k,ids])
            sums[k,0]+=base;measured_cm[k,0]+=base_local
            x=np.column_stack((margin[k,ids],feat[ids]))
            for col,arm in enumerate(ARMS,1):
                new=predict(x[:,:1] if col==1 else x,models[str(seed)][arm])
                local=confusion(y[ids],new)
                sums[k,col]+=base+local-base_local
                measured_cm[k,col]+=local
    rgb_audit=read(OUT/"rgb_audit.json")
    np.testing.assert_array_equal(sums[:,0],rgb_audit["validation_confusions"])
    np.testing.assert_array_equal(sums[:,0].sum(-1),sums[:,1].sum(-1))
    np.testing.assert_array_equal(sums[:,1].sum(-1),sums[:,2].sum(-1))
    assert np.array_equal(sums[:,0,:,[1,3]],sums[:,2,:,[1,3]])
    arms=("original_rgb",*ARMS)
    result={}
    for k,seed in enumerate(SEEDS):
        result[str(seed)]=dict(eligible_labeled=int(candidate_counts[k]),whole={a:metrics(sums[k,j]) for j,a in enumerate(arms)},
                              eligible={a:metrics(measured_cm[k,j]) for j,a in enumerate(arms)})
    save(OUT/"segmentation_check.json",dict(seed_results=result,calibration_sha256=digest(OUT/"calibrations.json"),
         feature_index_sha256=digest(OUT/"feature_index.json"),target="southern validation entire frame; scored only after fitting on training"))
    print([(s,[round(result[str(s)]["whole"][a]["miou"]*100,4) for a in arms]) for s in SEEDS],flush=True)

if __name__=="__main__":
    score(train())

