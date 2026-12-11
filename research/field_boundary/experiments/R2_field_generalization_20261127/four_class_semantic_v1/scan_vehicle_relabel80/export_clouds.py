"""Back-project every estimated depth actually seen by the models; keep real returns at native XYZ."""
import base64
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from paths import HERE,DS,RELEASE,H,W,digest,frame,jobs,read,save

sys.path.insert(0,str(DS/"vehicle_world_clouds"))
import audit_poses
ORIG=DS/"vehicle_world_clouds"
POSES=read(ORIG/"poses.json"); OLD={r["sample_id"]:r for r in POSES["frames"]}
T_V_L=np.array(POSES["T_vehicle_lidar"]);cal=read(RELEASE/"calibration.json")
K=np.array(cal["intrinsics"]["K"]);NATIVE=np.array(cal["intrinsics"]["image_size_px"])
T_L_C=np.array(cal["T_lidar_camera"]);T_C_L=np.array(cal["T_camera_lidar"])
CONTENT_H=H-2
def transform(x,m):
    return x@m[:3,:3].T+m[:3,3]
def one(task):
    role,row=task;sid=row["sample_id"];root=frame(row)
    nav=OLD[sid] if sid in OLD else audit_poses.inspect(dict(row,role=role,frame_dir=str(root)))
    assert nav["role"]==role and nav["camera_stamp_ns"]==row["camera_stamp_ns"]
    scan=HERE/"几何缓存"/(sid+".npz")
    with np.load(scan,allow_pickle=False) as c:
        flat=c["flat"];source=c["source"].astype(np.int32);obs_depth=c["measured"][:,0]
        loc,hist=c["local"],c["historical"]
        fill=np.r_[loc,hist]-W
        depth=np.r_[c["local_features"][:,0],c["history_features"][:,0]].astype(np.float64)*10
    with np.load(root/"fusion.npz",allow_pickle=False) as f:
        indices=f["source_index"];take=np.searchsorted(indices,source)
        np.testing.assert_array_equal(indices[take],source)
        measured=f["xyz"][take].astype(np.float64); native_uv=f["uv"][take];measured_z=f["depth_m"][take]
    np.testing.assert_array_equal(np.clip(measured_z/50,0,1).astype(np.float16),obs_depth)
    xy=np.column_stack((fill%W,fill//W));uv=(xy+.5)*NATIVE/[W,CONTENT_H]-.5
    rays=np.column_stack(((uv-K[:2,2])/K.diagonal()[:2],np.ones(len(fill))))
    lidar=np.vstack([measured,transform(rays*depth[:,None],T_L_C)])
    vehicle=transform(lidar,T_V_L).astype(np.float32);n=len(measured)
    inverse=(vehicle.astype(np.float64)-T_V_L[:3,3])@T_V_L[:3,:3]
    cam=transform(inverse,T_C_L);pixels=cam[:,:2]/cam[:,2,None]*K.diagonal()[:2]+K[:2,2]
    pixelerr=float(np.linalg.norm(pixels[:n]-native_uv,axis=1).max(initial=0))
    deptherr=float(np.abs(cam[n:,2]-depth).max(initial=0))
    assert pixelerr<.01 and deptherr<1.e-5
    np.testing.assert_array_equal(np.floor((pixels[n:]+.5)*[W,CONTENT_H]/NATIVE),xy)
    counts=[n,len(loc),len(hist)];cells=np.r_[flat-W,fill]
    assert len(np.unique(cells))==len(cells)==len(vehicle)
    out=dict(vehicle_xyz=vehicle,cell=cells.astype(np.int32),source=np.repeat(np.arange(3,dtype=np.uint8),counts),
             measured_scan_index=source,n_per_source=np.array(counts,np.int32),sample_id=sid,site=nav["site"],
             camera_stamp_ns=np.int64(row["camera_stamp_ns"]),world_valid=np.uint8(nav["world"]))
    if nav["world"]:
        pose=np.asarray(nav["T_enu_vehicle"]);enu=transform(vehicle.astype(float),pose).astype(np.float32)
        back=(enu.astype(float)-pose[:3,3])@pose[:3,:3]
        assert np.linalg.norm(back-vehicle,axis=1).max()<.0003
        out.update(enu_xyz=enu,T_enu_vehicle=pose)
    target=HERE/"三维点云"/role/(sid+".npz");tmp=target.with_suffix(".tmp.npz")
    np.savez(tmp,**out);tmp.replace(target)
    with np.load(target,allow_pickle=False) as f:
        assert f["n_per_source"].tolist()==counts and f["source"].shape==cells.shape
        np.testing.assert_array_equal(f["vehicle_xyz"],vehicle)
        if nav["world"]:np.testing.assert_array_equal(f["enu_xyz"],out["enu_xyz"])
    return dict(role=role,sample_id=sid,counts=counts,world=nav["world"],site=nav["site"],world_issue=nav["reason"],
                pixel_roundtrip_max=pixelerr,depth_roundtrip_max_m=deptherr,path=str(target.relative_to(HERE)))

def viewer(records,groups):
    sites={k:v["origin"] for k,v in POSES["sites"].items()};scenes=[]
    for role,sid,caption in (("train","M02","人工返标"),("validation",groups["validation"][0]["sample_id"],"南区验证"),
                             ("test",groups["test"][-1]["sample_id"],"北区测试")):
        idx=next(r for r in records if r["sample_id"]==sid and r["role"]==role)
        row=next(r for r in groups[role] if r["sample_id"]==sid)
        with Image.open(frame(row)/"image.png") as im:
            im.thumbnail((560,430)); buf=BytesIO();im.convert("RGB").save(buf,format="JPEG",quality=86)
        with np.load(HERE/idx["path"],allow_pickle=False) as f:
            scenes.append(dict(role=role,roleName=caption,sid=sid,site=idx["site"],origin=sites[idx["site"]],
                   georef=idx["world"],pose=f["T_enu_vehicle"].tolist() if idx["world"] else None,
                   counts=idx["counts"],body=base64.b64encode(f["vehicle_xyz"].astype("<f4").tobytes()).decode(),
                   photo=base64.b64encode(buf.getvalue()).decode()))
    data=dict(frames=scenes,sites=sites,colors=["#463579","#4855AB","#3B7AC4","#259CBE","#33B9AA","#83CD79","#CADB67","#F1CB59","#EE954F","#CB5C5F"],
              cuts=[-.25,0,.25,.5,.75,1.,1.25,1.5,2.],upCuts=[-5,-4.5,-4,-3.5,-3,-2.5,-2,-1,0])
    template=(ORIG/"viewer_template.html").read_text().replace("<h1>三维点云与高度</h1>","<h1>本轮实测与近距补深度的三维点云</h1>")
    (HERE/"三维点云查看器.html").write_text(template.replace("__EMBEDDED_SCENES__",json.dumps(data,ensure_ascii=False,separators=(",",":"))))
def main():
    groups=jobs();tasks=[];records=[]
    for role,rr in groups.items():
        (HERE/"三维点云"/role).mkdir(parents=True,exist_ok=True)
        tasks.extend((role,row) for row in rr)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i,m in enumerate(pool.map(one,tasks,chunksize=4),1):
            records.append(m)
            if i%250==0:print(i,len(tasks),flush=True)
    inp=read(HERE/"几何输入核验.json")
    stats={}
    for role,rr in groups.items():
        selected=[v for v in records if v["role"]==role]
        n=np.sum([s["counts"] for s in selected],axis=0).tolist()
        assert n==[inp["splits"][role]["totals"][k] for k in ("measured","local_filled","history_filled")]
        stats[role]=dict(frames=len(selected),world_frames=sum(int(v["world"]) for v in selected),sources=n,
                         max_pixel_roundtrip=max(v["pixel_roundtrip_max"] for v in selected),
                         max_estimate_depth_roundtrip_m=max(v["depth_roundtrip_max_m"] for v in selected))
    with (HERE/"三维点云逐帧清单.jsonl").open("w") as f:
        for v in records:f.write(json.dumps(v,ensure_ascii=False)+"\n")
    viewer(records,groups)
    save(HERE/"三维点云核验.json",dict(roles=stats,columns=["当前实测","当前帧估计","历史估计"],
         model_inputs_sha256=digest(HERE/"几何输入核验.json"),index_sha256=digest(HERE/"三维点云逐帧清单.jsonl"),
         vehicle_frame="track_contact_midpoint_ground_flu",world_frame="WGS84 site ENU metres",sites=POSES["sites"]))
    print(stats,flush=True)
if __name__=="__main__":main()

