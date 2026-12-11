"""Describe the published northern transect and its fixed-distance replication in the south."""
import json
import numpy as np
from height_features import DS, INDEX, OUT, PLAN, WORLD, read, save

WORK=(DS/read(DS/"training_protocol.json")["data"]["working_cache_root"]).resolve()
NORTH=read(WORLD/"verification.json")["north"]["north_sample"]

def dist(a):
    a=np.asarray(a,dtype=np.float64)
    if not len(a):
        return dict(n=0)
    return dict(n=int(len(a)),mean=float(a.mean()),var=float(a.var(ddof=0)),std=float(a.std(ddof=0)),
                **dict(zip(("min","p05","median","p95","max"),np.quantile(a,[0,.05,.5,.95,1]).tolist())))

def section(rec):
    with np.load(WORLD/rec["path"]) as q, np.load(WORK/(rec["sample_id"]+".npz")) as w:
        n=rec["counts"][0]; x=q["vehicle_xyz"][:n,0]
        h=q["enu_xyz"][:n,2].astype(float)-q["T_enu_vehicle"][2,3]
        target=w["sem"][1:-1].ravel()[q["cell"][:n]]
    lo,hi=PLAN["section_x_m"]
    return {str(k):dist(h[(x>=lo)&(x<=hi)&(target==k)]) for k in (0,2)}

def main():
    north=section(next(r for r in INDEX if r["sample_id"]==NORTH))
    rows=[]
    for r in INDEX:
        if r["role"]=="validation" and r["world"]:
            s=section(r)
            if min(s["0"]["n"],s["2"]["n"])>=PLAN["minimum_section_per_class"]:
                rows.append(dict(sample=r["sample_id"],session=r["session"],classes=s,
                                 mean_diff=s["0"]["mean"]-s["2"]["mean"],var_diff=s["0"]["var"]-s["2"]["var"]))
    def aggregate(rr):
        return {k:dict(distribution=dist([r[k] for r in rr]),positive=sum(r[k]>0 for r in rr),negative=sum(r[k]<0 for r in rr)) for k in ("mean_diff","var_diff")}
    result=dict(north=north,eligible_south=len(rows),south=aggregate(rows),
                by_session={s:aggregate([r for r in rows if r["session"]==s]) for s in sorted({r["session"] for r in rows})},records=rows)
    save(OUT/"transects.json",result)
    print(result["eligible_south"],result["south"],flush=True)

if __name__=="__main__":
    main()

