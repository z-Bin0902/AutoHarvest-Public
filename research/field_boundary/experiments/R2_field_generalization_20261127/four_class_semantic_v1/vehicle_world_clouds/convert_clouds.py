"""Export all three frozen depth sources in vehicle, site ENU and WGS84 ECEF coordinates."""
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from audit_poses import DS, OUT, RELEASE, frozen, dump, file_hash, read
from count_points import H, W, LOCAL, HIST, ROLES, EXAMPLES, layers
sys.path.insert(0,str(DS/"vehicle_surface_probe"))
from terrain import choose_pixels

CAL = read(RELEASE/"calibration.json")
K = np.array(CAL["intrinsics"]["K"])
NATIVE = np.array(CAL["intrinsics"]["image_size_px"])
assert tuple(NATIVE)==(1624,1240)
L_FROM_OPT = np.array(CAL["T_lidar_camera"])
OPT_FROM_L = np.array(CAL["T_camera_lidar"])
np.testing.assert_allclose(L_FROM_OPT @ OPT_FROM_L,np.eye(4),atol=1e-12)
iy,ix = np.indices((H,W))
NATIVE_CENTRES = (np.column_stack((ix.ravel(),iy.ravel()))+.5)*NATIVE/[W,H]-.5
RAYS = np.column_stack(((NATIVE_CENTRES-K[:2,2])/K.diagonal()[:2],np.ones(H*W)))
AUDIT = read(OUT/"poses.json")
CAR_FROM_L = np.asarray(AUDIT["T_vehicle_lidar"])
POSE = {r["sample_id"]:r for r in AUDIT["frames"]}
INDICES = []
for source in (LOCAL,HIST):
    path=source/"cache_index.json"
    assert file_hash(path)==read(source/"cache_complete.json")["aggregate_sha256"]
    INDICES.append(read(path))
REFERENCE_COUNTS = {r["sample"]:r for r in read(DS/"depth_range_review/补点对照/点数核对.json")["frames"]}

def transform(x,m):
    return x @ m[:3,:3].T + m[:3,3]

def inverse_transform(x,m):
    return (x-m[:3,3]) @ m[:3,:3]

def latest_error(a,b):
    return float(np.max(np.linalg.norm(a-b,axis=1),initial=0.))

def pack_frame(row):
    sid = row["sample_id"]
    folder = RELEASE/row["frame_dir"]
    nav = POSE[sid]
    assert row["role"]==nav["role"]==INDICES[0][sid]["role"]==INDICES[1][sid]["role"]
    depths,counts=layers(sid,INDICES[0][sid],INDICES[1][sid])
    np.testing.assert_array_equal(counts,[REFERENCE_COUNTS[sid][k] for k in ("measured","local","history")])
    cells=[np.flatnonzero(d).astype(np.int32) for d in depths]
    with np.load(folder/"fusion.npz",allow_pickle=False) as f:
        xyz,uv,z,ident,refl = (f[k] for k in ("xyz","uv","depth_m","source_index","intensity"))
    cell,take=choose_pixels(ident,uv,z,xyz[:,2],refl)
    np.testing.assert_array_equal(cell-W,cells[0])  # remove the single top padding row
    np.testing.assert_array_equal(np.clip(z[take]/50,0,1).astype(np.float16).astype(np.float32)*50,depths[0].ravel()[cells[0]])
    measured=xyz[take].astype(np.float64)
    inferred_cell=np.concatenate(cells[1:])
    inferred_z=np.concatenate([d.ravel()[c] for d,c in zip(depths[1:],cells[1:])])
    cam_fill=RAYS[inferred_cell]*inferred_z[:,None]
    all_lidar=np.vstack((measured,transform(cam_fill,L_FROM_OPT)))
    veh64=transform(all_lidar,CAR_FROM_L)
    vehicle=veh64.astype(np.float32)
    # Verify the actually stored vehicle coordinates against native projections.
    forward=transform(inverse_transform(vehicle.astype(float),CAR_FROM_L),OPT_FROM_L)
    projected=forward[:,:2]/forward[:,2,None]*K.diagonal()[:2]+K[:2,2]
    m=counts[0]
    px_err=latest_error(projected[:m],uv[take])
    np.testing.assert_array_equal(np.floor((projected[m:]+.5)*[W,H]/NATIVE),
                                  np.column_stack((inferred_cell%W,inferred_cell//W)))
    optical_z_err=np.max(np.abs(forward[m:,2]-inferred_z),initial=0)
    assert px_err < .01 and optical_z_err<1e-5
    np.testing.assert_allclose(forward[:m,2],z[take],rtol=0,atol=1e-5)
    all_cells=np.concatenate(cells)
    assert len(np.unique(all_cells))==len(all_cells)
    arrays=dict(vehicle_xyz=vehicle,source=np.repeat(np.arange(3,dtype=np.uint8),counts),
                cell=all_cells,n_per_source=np.array(counts,np.int32),
                measured_scan_index=ident[take],measured_intensity=refl[take],
                sample_id=sid,site=nav["site"],camera_stamp_ns=np.int64(nav["camera_stamp_ns"]),
                world_valid=np.uint8(nav["world"]))
    height_ranges=dict(vehicle=[float(vehicle[:,2].min()),float(vehicle[:,2].max())])
    err_world=None
    if nav["world"]:
        pose=np.asarray(nav["T_enu_vehicle"])
        earth=np.asarray(AUDIT["sites"][nav["site"]]["T_ecef_enu"])
        enu=transform(veh64,pose)
        ecef=transform(enu,earth)
        site_out=enu.astype(np.float32)
        arrays.update(enu_xyz=site_out,ecef_xyz=ecef,T_enu_vehicle=pose)
        assert np.isfinite(ecef).all() and np.isfinite(site_out).all()
        err_world=max(latest_error(inverse_transform(inverse_transform(ecef,earth),pose),vehicle),
                      latest_error(inverse_transform(site_out.astype(float),pose),vehicle))
        assert err_world < .0003
        height_ranges["enu"]=[float(site_out[:,2].min()),float(site_out[:,2].max())]
    dest=OUT/"clouds"/row["role"]/(sid+".npz")
    temp=dest.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez(f,**arrays)
    temp.replace(dest)
    return dict(sample_id=sid,role=row["role"],session=row["session"],site=nav["site"],world=nav["world"],
                counts=counts,range_z_m=height_ranges,native_reprojection_max_px=px_err,
                fill_optical_depth_max_roundtrip_m=float(optical_z_err),world_vehicle_max_roundtrip_m=err_world,
                path=str(dest.relative_to(OUT)),bytes=dest.stat().st_size)

def main():
    rows=frozen()
    for role in ROLES:
        (OUT/"clouds"/role).mkdir(parents=True,exist_ok=True)
    ordered=sorted(rows,key=lambda r:r["sample_id"] not in EXAMPLES.values())
    done=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i,meta in enumerate(pool.map(pack_frame,ordered,chunksize=1),1):
            done.append(meta)
            if i in (3,20) or i%150==0:
                print("converted",i,"/",len(rows),flush=True)
    assert len(done)==len(rows)
    byid={m["sample_id"]:m for m in done}
    records=[byid[r["sample_id"]] for r in rows]
    with (OUT/"cloud_index.jsonl").open("w") as f:
        for rec in records:
            f.write(json.dumps(rec,separators=(",",":"))+"\n")
    summary={}
    for role in [*ROLES,"all"]:
        group=records if role=="all" else [r for r in records if r["role"]==role]
        geo=[r for r in group if r["world"]]
        counts=np.sum([x["counts"] for x in group],axis=0)
        summary[role]=dict(frames=len(group),world_frames=len(geo),points=counts.tolist(),
                           georeferenced_points=np.sum([x["counts"] for x in geo],axis=0).tolist(),
                           bytes=sum(x["bytes"] for x in group),
                           max_reprojection_px=max(x["native_reprojection_max_px"] for x in group),
                           max_fill_optical_roundtrip_m=max(x["fill_optical_depth_max_roundtrip_m"] for x in group),
                           max_world_roundtrip_m=max(x["world_vehicle_max_roundtrip_m"] for x in geo))
    assert summary["all"]["points"]==[32211012,133289108,864641]
    dump(OUT/"conversion.json",dict(roles=summary,calibration_sha256=file_hash(RELEASE/"calibration.json"),
                                    pose_sha256=file_hash(OUT/"poses.json"),index_sha256=file_hash(OUT/"cloud_index.jsonl")))
    print(json.dumps(summary["all"]),flush=True)

if __name__=="__main__":
    main()

