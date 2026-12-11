"""在已经写出的十一月 ENU 文件中复核项目原有的北区两帧共同地面格。"""
import json
from pathlib import Path
import sys
from collections import defaultdict
import numpy as np


def check(out):
    frames=json.loads((out/"逐帧索引.json").read_bytes())["frames"]
    source=Path.cwd()/"scan_vehicle_relabel80"
    rows=[json.loads(l) for l in (Path.cwd()/"test.jsonl").read_text().splitlines()]
    labels=np.load(Path.cwd()/"camera_history_current_lidar80/targets/test.npy",mmap_mode="r")
    mask={r["sample_id"]:y for r,y in zip(rows,labels)}
    sample=("AH_20261117_145204_848303801_BJ_089","AH_20261117_145208_848315095_BJ_090")
    path=out/"点云/十一月南北区_ENU.ply"
    dt=np.dtype([("x","<f4"),("y","<f4"),("z","<f4"),("source","u1"),("frame_id","<u2"),("area_id","u1")])
    with path.open("rb") as f:
        while f.readline().strip()!=b"end_header":pass
        offset=f.tell()
    ply=np.memmap(path,mode="r",dtype=dt,offset=offset)
    grids=[];poses=[]
    for sid in sample:
        r=next(f for f in frames if f["sample_id"]==sid)
        n=r["counts"][0]
        group=ply[r["site_start"]:r["site_start"]+n]
        assert np.all(group["frame_id"]==r["frame_id"]) and np.all(group["source"]==0)
        xyz=np.stack([group[k] for k in ("x","y","z")],axis=1)
        with np.load(source/"三维点云/test"/(sid+".npz")) as c:
            forward=c["vehicle_xyz"][:n,0]
            sem=mask[sid][1:-1].ravel()[c["cell"][:n]]
        valid=(forward>=3)&(forward<=20)
        cells=defaultdict(list)
        for point,label in zip(xyz[valid],sem[valid]):
            cells[tuple(np.floor(point[:2]/.5).astype(int))].append((int(label),float(point[2])))
        good={}
        for xy,pp in cells.items():
            cl,h=zip(*pp)
            if len(pp)>=5 and len(set(cl))==1 and cl[0] in (0,2):
                good[xy]=(cl[0],float(np.median(h)))
        grids.append(good)
        poses.append((np.array(r["T_enu_vehicle"])[:3,3],int(r["stamp_ns"])))
    a,b=grids
    delta=np.array([abs(a[k][1]-b[k][1]) for k in a.keys()&b.keys() if a[k][0]==b[k][0]])
    assert len(delta)>0
    result=dict(samples=sample,time_gap_s=(poses[1][1]-poses[0][1])/1e9,
                travel_m=float(np.linalg.norm(poses[1][0]-poses[0][0])),cells=len(delta),
                abs_median_up_delta_m=dict(zip(("min","p05","median","p95","max"),np.percentile(delta,[0,5,50,95,100]).tolist())),
                rule="项目先前选定的北区重复帧。直接从本次合并的ENU读取当前实测点。车前3至20米，0.5米平面格，两帧每格各至少5点，同格人工类别单一且两帧一致，限定未收割或已收区。差值反映两次表面观测一致性。")
    (out/"跨帧实测高度复核.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(result)


if __name__=="__main__":
    check(Path(sys.argv[1]))

