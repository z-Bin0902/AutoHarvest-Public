"""Build label-independent local terrain descriptors at the frozen measured radar pixels."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np


HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DATA = next(p for p in PAPER.parents if (p/"field_boundary_fusion_R2_20261127").is_dir())
RELEASE = DATA/"field_boundary_fusion_R2_20261127"
WS = DATA/"ws_AutoHar_v2.0"
GEOM_FILE = WS/"src/pkg_harvester_description/config/tracked_measured.json"
SENSOR_FILE = WS/"src/pkg_harvester_walk_runtime/config/sensors.json"
CACHE = HERE/"terrain_cache"
COL = ["range_m", "vehicle_z_m", "reflectivity", "density_per_m2", "reflectivity_mean",
       "reflectivity_std", "ground_z_m", "hag_m", "roughness_m", "ground_fit_rmse_m",
       "ground_support_cells", "ground_valid", "roughness_valid"]
STEP = 0.5
FIT_RADIUS = 1.5
STATS_RADIUS = 1.0
SOURCE_KEYS = ("source_index", "uv", "xyz", "depth_m", "intensity", "range_m")
VEHICLE = json.loads(GEOM_FILE.read_text())
SENSOR = json.loads(SENSOR_FILE.read_text())
NAV = SENSOR["navigation"]
assert VEHICLE == SENSOR["vehicle"] == NAV["vehicle_geometry"]
R_CI = np.asarray(VEHICLE["rotation_C_from_IMU"])
R_IL = np.asarray(NAV["lidar_to_imu_rotation"]).reshape(3,3)
ROT = R_CI @ R_IL
ORIGIN = np.asarray(VEHICLE["positions_C_m"]["lidar"])
np.testing.assert_allclose(ORIGIN, np.asarray(VEHICLE["positions_C_m"]["imu"]) +
                           R_CI @ np.asarray(NAV["lidar_in_imu_m"]), rtol=0, atol=1e-12)
np.testing.assert_allclose(ROT.T @ ROT, np.eye(3), rtol=0, atol=1e-12)
assert np.isclose(np.linalg.det(ROT),1) and VEHICLE["frame_id"]=="track_contact_midpoint_ground_flu"


def rows(role):
    if role not in ("train","validation"): raise ValueError(role)
    path=PAPER/(role+".jsonl")
    lock=json.loads((PAPER/"split_lock.json").read_text())
    assert sha256(path.read_bytes()).hexdigest()==lock["manifest_sha256"][path.name]
    records=[json.loads(line) for line in path.read_text().splitlines()]
    assert len(records)==lock["splits"][role]["frames"]==len({r["sample_id"] for r in records})
    return records


def choose_pixels(source, uv, depth, z, intensity):
    xy=np.floor((uv.astype(np.float64)+.5)*[416/1624,318/1240]).astype(np.int64)
    xy[:,1]+=1
    ok=((xy[:,0]>=0)&(xy[:,0]<416)&(xy[:,1]>=1)&(xy[:,1]<319)&(depth>0)
        &np.isfinite(depth)&np.isfinite(z)&np.isfinite(intensity))
    keep=np.flatnonzero(ok)
    flat=416*xy[keep,1]+xy[keep,0]
    order=np.lexsort((source[keep],depth[keep],flat))
    sorted_flat=flat[order]; first=np.r_[True,sorted_flat[1:]!=sorted_flat[:-1]]
    return sorted_flat[first].astype(np.int32), keep[order[first]]


def neighborhoods(grid_xy, radius):
    # Lookup based on metric cell-center distances, including occupied and empty area.
    n=int(round(radius/STEP))
    dx,dy=np.meshgrid(np.arange(-n,n+1),np.arange(-n,n+1))
    in_disk=(dx*dx+dy*dy)*STEP**2<=radius**2
    off=np.column_stack((dx[in_disk],dy[in_disk]))
    lo=grid_xy.min(0)-n; shape=grid_xy.max(0)-lo+n+1
    lookup=np.full(shape,-1,np.int32)
    lookup[tuple((grid_xy-lo).T)]=np.arange(len(grid_xy))
    neighbor=lookup[tuple((grid_xy[:,None,:]+off[None,:,:]-lo).transpose(2,0,1))]
    return neighbor, len(off)*STEP**2


def fetch_sum(moment, neighbor):
    # Index -1 intentionally selects an appended empty (all-zero) cell.
    return np.concatenate((moment,np.zeros(1)))[neighbor].sum(1)


def plane_from_moments(s, min_n):
    n,sx,sy,sz,sxx,syy,sxy,sxz,syz,szz=s
    denom=np.maximum(n,1)
    mx,my,mz=sx/denom,sy/denom,sz/denom
    xx=np.maximum(0,sxx/denom-mx*mx); yy=np.maximum(0,syy/denom-my*my)
    zz=np.maximum(0,szz/denom-mz*mz)
    xy=sxy/denom-mx*my; xz=sxz/denom-mx*mz; yz=syz/denom-my*mz
    det=xx*yy-xy*xy
    min_eig=.5*(xx+yy-np.sqrt((xx-yy)**2+4*xy*xy))
    ok=(n>=min_n)&(min_eig>=.012)&(det>1.e-9)
    det=np.where(ok,det,1.)
    ax=(xz*yy-yz*xy)/det; ay=(yz*xx-xz*xy)/det
    intercept=mz-ax*mx-ay*my
    rms=np.sqrt(np.maximum(0.,zz-ax*xz-ay*yz))
    return ax,ay,intercept,rms,ok,mx,my


def moments(x,y,z):
    return (np.ones(len(x)),x,y,z,x*x,y*y,x*y,x*z,y*z,z*z)


def anchor_plane(cx,cy,lowz,support):
    # Fit an initial low surface consistent with ground contact at the vehicle origin.
    # Candidate planes go through the origin. Their slopes can vary in both directions.
    r=np.hypot(cx,cy)
    pick=np.flatnonzero((support>=3)&(r<=35)&(r>=1)&(np.abs(lowz)<=.45+.32*r))
    if len(pick)<8: return None
    p=np.column_stack((cx[pick],cy[pick])); h=lowz[pick]
    rng=np.random.default_rng(20261203)
    pairs=rng.integers(len(pick),size=(128,2))
    a=p[pairs[:,0]]; b=p[pairs[:,1]]
    det=a[:,0]*b[:,1]-b[:,0]*a[:,1]
    good=np.abs(det)>2.0
    det=np.where(good,det,1.)
    u,v=h[pairs[:,0]],h[pairs[:,1]]
    sl=np.column_stack(((u*b[:,1]-v*a[:,1])/det,(v*a[:,0]-u*b[:,0])/det))
    sl=sl[good&(np.linalg.norm(sl,axis=1)<=.35)]
    sl=np.vstack((np.zeros((1,2)),sl))
    res=np.abs(p@sl.T-h[:,None])
    weights=1/(1+(r[pick]/15)**2)
    score=np.maximum(0,1-(res/.22)**2).T@weights
    best=sl[score.argmax()]
    if np.count_nonzero(np.abs(p@best-h)<.22)<6: return None
    return best


def features_from_points(local_xyz,reflectivity,ranges,representatives):
    vehicle=local_xyz.astype(np.float64)@ROT.T+ORIGIN
    x,y,z=vehicle.T; reflectivity=reflectivity.astype(np.float64)
    grid=np.floor(vehicle[:,:2]/STEP).astype(np.int32)
    grid_xy,grp=np.unique(grid,axis=0,return_inverse=True)
    grp=grp.reshape(-1)
    nc=len(grid_xy); centres=(grid_xy+.5)*STEP; cx,cy=centres.T
    by_cell=lambda v:np.bincount(grp,weights=v,minlength=nc)
    support=np.bincount(grp,minlength=nc)
    order=np.lexsort((z,grp)); starts=np.cumsum(support)-support
    lower_idx=order[starts+np.floor((support-1)*.1).astype(np.int32)]
    lowz=z[lower_idx]
    near,area=neighborhoods(grid_xy,STATS_RADIUS)
    s=[fetch_sum(by_cell(m),near) for m in moments(x,y,z)]
    n=s[0]; density=n/area
    mean=fetch_sum(by_cell(reflectivity),near)/n
    std=np.sqrt(np.maximum(0,fetch_sum(by_cell(reflectivity**2),near)/n-mean**2))
    _,_,_,rough,rough_ok,_,_=plane_from_moments(s, min_n=12)

    # Local ground observations are low-envelope cells consistent with the anchor plane.
    # Center q10 estimates at their actual measured XY, not the geometric cell center.
    anchor=anchor_plane(x[lower_idx],y[lower_idx],lowz,support)
    candidate=np.zeros(nc,dtype=bool)
    if anchor is not None:
        ax,ay=anchor
        deviation=np.abs(lowz-(ax*x[lower_idx]+ay*y[lower_idx]))
        candidate=(support>=3)&(deviation<=np.minimum(.65,.38+.008*np.hypot(cx,cy)))
    neighbors,_=neighborhoods(grid_xy,FIT_RADIUS)
    ground_s=[fetch_sum(a*candidate,neighbors) for a in moments(x[lower_idx],y[lower_idx],lowz)]
    ga,gb,gc,res,ground_ok,mx,my=plane_from_moments(ground_s,min_n=5)
    ground_ok &= ((res<=.18)&(np.hypot(ga,gb)<=.5)&(np.hypot(cx-mx,cy-my)<=1.0))

    i=representatives; c=grp[i]; valid=ground_ok[c]; rough_valid=rough_ok[c]
    ground=ga[c]*x[i]+gb[c]*y[i]+gc[c]
    output=np.column_stack((ranges[i],z[i],reflectivity[i],density[c],mean[c],std[c],
        np.where(valid,ground,0),np.where(valid,z[i]-ground,0),np.where(rough_valid,rough[c],0),
        np.where(valid,res[c],0),ground_s[0][c],valid,rough_valid)).astype(np.float32)
    assert np.isfinite(output).all()
    return output


def save_npz(path, arrays):
    temp=path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=1) as archive:
        for key,array in arrays.items():
            with archive.open(key+".npy","w",force_zip64=True) as out:
                np.lib.format.write_array(out,np.asarray(array),allow_pickle=False)
    temp.replace(path)


def run_frame(job):
    role,row=job; sid=row["sample_id"]; frame=RELEASE/row["frame_dir"]
    rec=json.loads((frame/"record.json").read_text())
    assert rec["sample_id"]==sid and rec["lidar_stamp_ns"]==row["lidar_stamp_ns"] and rec["camera_stamp_ns"]==row["camera_stamp_ns"]
    with np.load(frame/"fusion.npz",allow_pickle=False) as f:
        source,uv,xyz,depth,refl,ranges=(f[k] for k in SOURCE_KEYS)
    assert len(source)==len(xyz)==rec["visible_points"] and np.all(np.diff(source)>0)
    flat,idx=choose_pixels(source,uv,depth,xyz[:,2],refl)
    # Confirm both location and actual measured return against the existing F/M input.
    frozen=np.load(PAPER/"training80/lidar_raster"/(sid+".npy"),allow_pickle=False).reshape(-1,3)
    np.testing.assert_array_equal(flat,np.flatnonzero(frozen[:,0]>0))
    expected=np.column_stack((np.clip(depth[idx]/50,0,1),(np.clip(xyz[idx,2],-5,5)+5)/10,
                   np.clip(np.log1p(np.maximum(refl[idx],0))/np.log(257.),0,1))).astype(np.float16)
    np.testing.assert_array_equal(frozen[flat],expected)
    features=features_from_points(xyz,refl,ranges,idx)
    arrays=dict(flat=flat,features=features,columns=np.asarray(COL),source_index=source[idx].astype(np.int32),
                range=features[:,0],density=features[:,3],ground_z=features[:,6],hag=features[:,7],
                roughness=features[:,8],ground_valid=features[:,11].astype(bool),
                roughness_valid=features[:,12].astype(bool))
    path=CACHE/(sid+".npz"); save_npz(path,arrays)
    with np.load(path,allow_pickle=False) as saved:
        for k,a in arrays.items(): np.testing.assert_array_equal(saved[k],a)
    delta=(rec["lidar_stamp_ns"]-rec["camera_stamp_ns"])/1e6
    return (role,sid,len(source),len(flat),int(arrays["ground_valid"].sum()),
            int(arrays["roughness_valid"].sum()),rec["motion_method"],row["session"],delta,
            sha256(path.read_bytes()).hexdigest())


def empty_stats():
    return dict(frames=0,visible_points=0,measured_pixels=0,ground_valid_pixels=0,roughness_valid_pixels=0,
                motion_methods=Counter(),recordings=Counter(),cloud_stamp_minus_camera_ms_min=float("inf"),
                cloud_stamp_minus_camera_ms_max=float("-inf"))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    jobs=[]
    for role in ("train","validation"):
        rr=rows(role)
        jobs.extend((role,r) for r in (rr[:1] if args.smoke else rr))
    CACHE.mkdir(exist_ok=True)
    report={role:empty_stats() for role in ("train","validation")}
    cache_hashes=sha256()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,item in enumerate(pool.map(run_frame,jobs,chunksize=1),1):
            role,sid,points,pixels,ground,rough,motion,session,delta,digest=item
            r=report[role]; r["frames"]+=1; r["visible_points"]+=points; r["measured_pixels"]+=pixels
            r["ground_valid_pixels"]+=ground; r["roughness_valid_pixels"]+=rough
            r["motion_methods"][motion]+=1; r["recordings"][session]+=1
            r["cloud_stamp_minus_camera_ms_min"]=min(delta,r["cloud_stamp_minus_camera_ms_min"])
            r["cloud_stamp_minus_camera_ms_max"]=max(delta,r["cloud_stamp_minus_camera_ms_max"])
            cache_hashes.update(f"{sid} {digest}\n".encode())
            if i%100==0 or i==len(jobs) or i==1: print(i,len(jobs),sid,pixels,ground,rough,flush=True)
    if args.smoke: return
    assert [report[k]["frames"] for k in ("train","validation")]==[1333,370]
    assert len(list(CACHE.glob("*.npz")))==len(jobs)
    for r in report.values():
        r["ground_valid_share_of_measured"]=r["ground_valid_pixels"]/r["measured_pixels"]
        r["roughness_valid_share_of_measured"]=r["roughness_valid_pixels"]/r["measured_pixels"]
    audit=dict(passed=True,splits=report,columns=COL,feature_files=len(jobs),
        allowed_roles=["train","validation"],frame_input_arrays=list(SOURCE_KEYS),
        geometry_frame="track_contact_midpoint_ground_flu",vehicle_axis_order="forward,left,up",
        lidar_origin_in_vehicle_m=ORIGIN.tolist(),rotation_vehicle_from_lidar=ROT.tolist(),
        measurement=VEHICLE["source_measurement"],measurement_scope_session=SENSOR["session"],
        mounting_assumption="Apply the measured rigid transform across acquisition sessions. Only the 37-minute session has explicit installation scope. Body-frame Z, ground seeding and local plane orientation depend on that assumption.",
        epoch="Released XYZ deskewed to camera exposure in archived_fused_GNSS_IMU and recorded_GNSS_IMU_direct; static_R2 preserves raw acquisition-time XYZ. No use of previous scans.",
        input_scope="Current visible LiDAR returns including all native returns before working-pixel tie breaking. Sensor reflectivity. No image, semantic target or weak point label is opened. Frozen 3-channel radar rasters for the same role serve as read-only identity checks.",
        ground_model="0.5m XY cells, 10th percentile observed height (actual sample XY). Origin-anchored slope hypothesis with strongest 0.22m near-range consensus, then fit a local plane to 5+ supported ground candidate cells within 1.5m center-radius. Local RMSE<=0.18m, slope norm<=0.5, minimum horizontal covariance eigenvalue>=0.012m², support centroid within 1.0m. Height above ground is signed. Dense canopy hiding soil can bias an inferred lower surface.",
        roughness_model="RMS after subtracting a local least-squares plane fitted to actual returns in the 1.0m center-radius disk, at least 12 points and horizontal minimum covariance eigenvalue>=0.012m².",
        density_model="Raw visible return count in the 13-cell 1.0m center-radius XY disk, divided by 3.25m²; intensity distribution is mean and population SD over same returns.",
        invalid_values="Unavailable ground, HAG, ground RMSE or roughness are zero with explicit validity flags. ground_support_cells is the candidate cell count even for failed fits.",
        verification="All output NPZ members were read back and compared elementwise. Per-frame unique flat and all three normalized radar channels were compared exactly with the frozen F/M radar raster.",
        file_set_sha256=cache_hashes.hexdigest(),source_sha256={str(p.relative_to(DATA)):sha256(p.read_bytes()).hexdigest() for p in
            (GEOM_FILE,SENSOR_FILE,Path(__file__),PAPER/"train.jsonl",PAPER/"validation.jsonl",RELEASE/"calibration.json")})
    path=HERE/"terrain_audit.json"; tmp=path.with_suffix(".tmp"); tmp.write_text(json.dumps(audit,ensure_ascii=False,indent=2)+"\n");tmp.replace(path)
    print("done",json.dumps(report,ensure_ascii=False),flush=True)


if __name__=="__main__": main()
