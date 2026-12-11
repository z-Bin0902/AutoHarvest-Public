"""Read the delivered archives back and compare same-class field returns across two real scans."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
import json
import numpy as np

from audit_poses import DS, OUT, read, dump
from count_points import EXAMPLES
from pkg_harvester_localization.gnss_parser import enu_to_lla, ecef_to_lla

POSES=read(OUT/"poses.json")
META={r["sample_id"]:r for r in POSES["frames"]}
WORK=(DS/read(DS/"training_protocol.json")["data"]["working_cache_root"]).resolve()
INDEX={r["sample_id"]:r for r in map(json.loads,(OUT/"cloud_index.jsonl").read_text().splitlines())}

def check(rec):
    path=OUT/rec["path"]
    assert path.stat().st_size==rec["bytes"]
    with ZipFile(path) as archive:
        assert archive.testzip() is None
    with np.load(path,allow_pickle=False) as p:
        n=int(sum(rec["counts"]))
        assert p["vehicle_xyz"].shape==(n,3) and p["vehicle_xyz"].dtype==np.float32
        assert rec["sample_id"]==p["sample_id"].item() and bool(p["world_valid"])==rec["world"]
        np.testing.assert_array_equal(p["n_per_source"],rec["counts"])
        np.testing.assert_array_equal(np.bincount(p["source"],minlength=3),rec["counts"])
        assert len(np.unique(p["cell"]))==n
        if not rec["world"]:
            assert "enu_xyz" not in p and "ecef_xyz" not in p
            return 0.
        enu=p["enu_xyz"]; ecef=p["ecef_xyz"]
        assert enu.shape==ecef.shape==(n,3) and ecef.dtype==np.float64
        pos=np.unique(np.clip([0,rec["counts"][0]-1,rec["counts"][0],sum(rec["counts"][:2]),n//2,n-1],0,n-1))
        datum=POSES["sites"][rec["site"]]["origin"]
        max_err=0.
        for i in pos:
            first=enu_to_lla(*enu[i].astype(float),datum)
            second=ecef_to_lla(*ecef[i])
            # Convert the angle residual to a conservative ellipsoid-surface distance.
            diff=(np.asarray(first)-second)*np.array([112000.,112000.,1.])
            max_err=max(max_err,float(np.linalg.norm(diff)))
        assert max_err<.0003
        return max_err

def observations(sid):
    row=INDEX[sid]
    with np.load(OUT/row["path"]) as p, np.load(WORK/(sid+".npz")) as f:
        n=row["counts"][0]
        veh=p["vehicle_xyz"][:n].copy(); enu=p["enu_xyz"][:n].copy(); cell=p["cell"][:n]
        lab=f["sem"][1:-1].ravel()[cell].copy()
    return veh,enu,lab

def stats(a):
    keys=("min","p05","p25","median","p75","p95","max")
    return dict(n=len(a),**dict(zip(keys,np.quantile(a,[0,.05,.25,.5,.75,.95,1]).tolist())))

def near_cells(sid):
    veh,enu,lab=observations(sid)
    grid=defaultdict(list)
    for xyz,c in zip(enu[(veh[:,0]>=3)&(veh[:,0]<=20)],lab[(veh[:,0]>=3)&(veh[:,0]<=20)]):
        key=tuple(np.floor(xyz[:2]/.5).astype(int))
        grid[key].append((int(c),float(xyz[2])))
    good={}
    for key,pts in grid.items():
        ids,values=zip(*pts)
        if len(pts)>=5 and ids[0] in (0,2) and len(set(ids))==1:
            good[key]=(ids[0],float(np.median(values)))
    return good

def diagnostics():
    sid=EXAMPLES["test"]; meta=META[sid]
    veh,enu,lab=observations(sid)
    take=(veh[:,0]>=9.5)&(veh[:,0]<=10.5)
    u0=meta["T_enu_vehicle"][2][3]
    section={}
    for k in (0,2):
        use=take&(lab==k)
        section[str(k)]=dict(enu_up_m=stats(enu[use,2]),up_relative_to_contact_m=stats(enu[use,2].astype(float)-u0))
    dt=lambda r:abs(r["camera_stamp_ns"]-meta["camera_stamp_ns"])
    neighbor=min((r for r in META.values() if r["world"] and r["session"]==meta["session"] and dt(r)>0),key=dt)
    first,other=near_cells(sid),near_cells(neighbor["sample_id"])
    cmp=defaultdict(list)
    for k in first.keys()&other.keys():
        c,u=first[k]; cc,v=other[k]
        if c==cc: cmp[c].append(abs(u-v))
    return dict(north_sample=sid,vehicle_contact_up_m=u0,section_x_vehicle_m=[9.5,10.5],section=section,
                section_median_up_difference_m=section["0"]["enu_up_m"]["median"]-section["2"]["enu_up_m"]["median"],
                second_sample=neighbor["sample_id"],seconds_between=dt(neighbor)/1e9,
                vehicle_position_shift_m=float(np.linalg.norm(np.array(meta["T_enu_vehicle"])[:3,3]-np.array(neighbor["T_enu_vehicle"])[:3,3])),
                common_cell_abs_median_up_difference_m={str(k):stats(v) for k,v in cmp.items()},
                common_cell_all_abs_median_up_difference_m=stats([v for vals in cmp.values() for v in vals]))

def main():
    with ThreadPoolExecutor(max_workers=5) as pool:
        err=max(pool.map(check,INDEX.values()))
    result=dict(archives_read=len(INDEX),zip_crc="all members",independent_lla_crosscheck_max_equivalent_m=err,
                north=diagnostics())
    dump(OUT/"verification.json",result)
    print(json.dumps(result),flush=True)

if __name__=="__main__":
    main()

