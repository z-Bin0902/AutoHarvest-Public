"""Prepare identical sensor tensors for both arms without reading any semantic masks."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import sys
import cv2
import numpy as np
from paths import HERE,DS,RELEASE,H,W,digest,frame,jobs,pixel_sha,read,rows,save
from geometry import COLUMNS,I,current,fill_near,terrain

HISTORY=DS/"history_depth_fusion80"
CACHE=HERE/"几何缓存"
def archived_history(sid,row,cam,role):
    meta=read(HISTORY/"history_sources"/(sid+".json"))
    p=HISTORY/"history_pixels"/(sid+".npz")
    assert meta["role"]==role and meta["session"]==row["session"]
    assert meta["target_ns"]==cam["current"]["stamp_ns"] and meta["receipt_ns"]==cam["current"]["receipt_ns"]
    assert meta["current_lidar"]["header_ns"]==row["lidar_stamp_ns"]
    assert digest(p)==meta["sha256"]
    assert all(m["receipt_ns"]<=meta["receipt_ns"] and m["last_ns"]<meta["target_ns"] and
               m["last_ns"]<=row["lidar_stamp_ns"] for m in meta["sources"])
    check=meta["previous_camera"]; prev=cam["previous"]
    same=(prev and check.get("previous_header_ns")==prev["stamp_ns"] and
          check.get("previous_receipt_ns")==prev["receipt_ns"] and check.get("previous_message")==prev["id"] and
          check.get("previous_shard")==prev["db"].split("/")[-1])
    with np.load(p,allow_pickle=False) as f:
        cells,z,support,age,flags=[f[k] for k in ("cell","depth","support","firing_age_us","visual")]
    # Only explicitly corroborated tracks using this experiment's identical previous RGB.
    valid=(flags==1) if same else np.zeros(len(cells),bool)
    return cells[valid],z[valid].astype(np.float32)*50,support[valid],age[valid],len(meta["sources"])

def additional_history(directory,rec,cam,holes):
    sys.path.insert(0,str(HISTORY))
    from history_inputs import navigation,PastMotion,collect,agreed,image_check,rec as recording
    now=cam["current"];tc=now["stamp_ns"];rc=now["receipt_ns"];past=cam["previous"]
    used,z,t=[],[],[];motion=None
    try:
        nav,proof=navigation(directory/"navigation.npz",tc,rc)
        assert proof["imu_max_corrected"]<=tc and proof["gnss_max_header"]<=tc
        motion=PastMotion(nav,tc)
        used,z,t,_=collect(rec,now,rec["source"]["lidar"],motion)
    except recording.PoseSupportError:
        pass
    cells,depth,support,_,age=agreed(z,t,holes.ravel(),tc)
    flags,_=image_check(cells,depth,now,past,motion)
    valid=flags==1
    assert all(x["receipt_ns"]<=rc and x["last_ns"]<tc and x["last_ns"]<=rec["lidar_stamp_ns"] for x in used)
    return cells[valid],depth[valid],support[valid],age[valid],len(used)

def one(task):
    role,row,cam,sig=task; sid=row["sample_id"]
    p=CACHE/(sid+".npz"); meta_path=CACHE/(sid+".json")
    if meta_path.is_file():
        m=read(meta_path)
        if m["signature"]==sig and m["sha256"]==digest(p):
            return m
    root=frame(row);rec=read(root/"record.json")
    assert cam["sample_id"]==sid==rec["sample_id"] and rec["camera_stamp_ns"]==row["camera_stamp_ns"]
    assert rec["lidar_stamp_ns"]==row["lidar_stamp_ns"] and rec["session"]==row["session"]
    flat,tab,barrier,source=current(root,rec)
    if "frame_dir" in row:
        raster=np.load(DS/"training80/lidar_raster"/(sid+".npy"),allow_pickle=False).reshape(-1,3)
        np.testing.assert_array_equal(flat,np.flatnonzero(raster[:,0]>0))
        np.testing.assert_array_equal(tab[:,[0,2]],raster[flat][:,[0,2]])
    loc,lv,holes,stop,high,low=fill_near(flat,tab,barrier);holes[[0,-1]]=False
    if "frame_dir" in row:
        cells,z,support,age,scans=archived_history(sid,row,cam,role)
    else:
        cells,z,support,age,scans=additional_history(root,rec,cam,holes)
    assert holes.ravel()[cells].all()
    hi,lo=high.ravel()[cells],low.ravel()[cells]
    supported=(hi==0)|((hi<=z+.5)&(lo>=z-.5))
    keep=(z>0)&(z<=10)&~stop.ravel()[cells]&supported
    hist=cells[keep]
    hv=np.stack([z[keep]/10,np.ones(len(hist)),support[keep]/3,age[keep]/500000],axis=1).astype(np.float16)
    assert not np.intersect1d(flat,loc).size and not np.intersect1d(flat,hist).size and not np.intersect1d(loc,hist).size
    assert np.isfinite(lv).all() and np.isfinite(hv).all()
    tmp=p.with_suffix(".part.npz");np.savez(tmp,flat=flat,source=source,measured=tab,local=loc,local_features=lv,
        historical=hist,history_features=hv);tmp.replace(p)
    m=dict(sample_id=sid,role=role,signature=sig,sha256=digest(p),source_fusion_sha256=digest(root/"fusion.npz"),
           raw_sha256=digest(root/"raw_points.npz"),motion=rec["motion_method"],measured=len(flat),
           scan_neighbors=int(np.any(tab[:,10:12],axis=1).sum()),break_pixels=int(np.any(tab[:,12:14],axis=1).sum()),
           local_ground_valid=int(tab[:,I["ground_valid"]].sum(dtype=np.int64)),multi_line_height=int(tab[:,I["height_statistics_valid"]].sum(dtype=np.int64)),
           roughness_valid=int(tab[:,I["plane_valid"]].sum(dtype=np.int64)),local_filled=len(loc),history_filled=len(hist),scans=scans)
    save(meta_path,m)
    return m

def pack(role,records):
    p=HERE/(role+"_geometry.npy");tmp=p.with_suffix(".building.npy")
    g=np.lib.format.open_memmap(tmp,"w+",dtype=np.float16,shape=(len(records),len(COLUMNS),H,W))
    totals=Counter();motions=Counter();previous=[]
    for i,m in enumerate(records):
        a=g[i].reshape(len(COLUMNS),-1);a.fill(0)
        with np.load(CACHE/(m["sample_id"]+".npz"),allow_pickle=False) as s:
            a[:I["local_depth"],s["flat"]]=s["measured"].T
            a[I["local_depth"]:I["history_depth"],s["local"]]=s["local_features"].T
            a[I["history_depth"]:,s["historical"]]=s["history_features"].T
        assert not g[i,:,[0,-1]].any()
        for k in ("measured","scan_neighbors","break_pixels","local_ground_valid","multi_line_height","roughness_valid","local_filled","history_filled"):totals[k]+=m[k]
        motions[m["motion"]]+=1
        previous.append(dict(sample_id=m["sample_id"],sha256=m["sha256"],tensors_sha256=pixel_sha(g[i])))
    g.flush();del g;tmp.replace(p)
    return dict(frames=len(records),totals=totals,motion=motions,rows=previous,array_sha256=digest(p))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true");parser.add_argument("--workers",type=int,default=5)
    args=parser.parse_args(); cv2.setNumThreads(1);CACHE.mkdir(exist_ok=True)
    groups=jobs();camera=DS/"camera_history_current_lidar80/camera"
    extra=read(HERE/"补样相机核验.json")["frames"]
    sources=[HERE/n for n in ("geometry.py","build_geometry.py","paths.py","补样相机核验.json")]
    sources += [terrain.GEOM_FILE,terrain.SENSOR_FILE,DS/"vehicle_surface_probe/terrain.py",DS/"pixel_early_fusion80/depth_layers.py",
                HISTORY/"cache_complete.json",HISTORY/"history_inputs.py",RELEASE/"calibration.json",DS/"split_lock.json"]
    signature=hashlib.sha256("".join(digest(p) for p in sources).encode()).hexdigest()
    tasks=[]
    for role,rr in groups.items():
        cam=rows(camera/(role+".jsonl"))+(extra if role=="train" else [])
        assert [r["sample_id"] for r in cam]==[r["sample_id"] for r in rr]
        tasks.extend((role,r,c,signature) for r,c in zip(rr,cam))
    if args.smoke:tasks=[tasks[i] for i in (0,1333,1334,1361,-1)]
    output={k:[] for k in groups}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,m in enumerate(pool.map(one,tasks,chunksize=1),1):
            output[m["role"]].append(m)
            if i%25==0 or args.smoke or i==len(tasks):
                print(i,len(tasks),m["sample_id"],m["measured"],m["roughness_valid"],m["local_filled"],m["history_filled"],flush=True)
    if args.smoke:return
    res={role:pack(role,ms) for role,ms in output.items()}
    for role,a in res.items():
        assert a["totals"]["multi_line_height"]>0 and a["totals"]["local_filled"]>0 and a["totals"]["roughness_valid"]>0
    save(HERE/"几何输入核验.json",dict(signature=signature,columns=COLUMNS,splits=res))
if __name__=="__main__":main()

