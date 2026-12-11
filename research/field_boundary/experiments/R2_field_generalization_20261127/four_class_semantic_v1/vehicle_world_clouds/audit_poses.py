"""Resolve the acquisition-time antenna profile and re-create each image-time pose in one ENU."""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

OUT = Path(__file__).resolve().parent
DS = OUT.parent
DATA = next(p for p in DS.parents if (p / "field_boundary_fusion_R2_20261127").is_dir())
RELEASE = DATA / "field_boundary_fusion_R2_20261127"
WS = DATA / "ws_AutoHar_v2.0/src"
PKG = WS / "pkg_harvester_localization"
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(DS / "depth_range_review/补点对照"))
from pkg_harvester_localization import gnss_installation
from pkg_harvester_localization.harvest_geometry import PoseSupportError, PoseTimeline
from count_points import EXAMPLES, ROLES, file_hash, read

SENSORS = WS / "pkg_harvester_walk_runtime/config/sensors.json"
MEASUREMENTS = WS / "pkg_harvester_description/config/tracked_measured.json"
NAV_YAML = PKG / "config/harvest_navigation.yaml"
RUNTIME = read(SENSORS)
NAV = RUNTIME["navigation"]
VEHICLE = read(MEASUREMENTS)
assert VEHICLE == RUNTIME["vehicle"] == NAV["vehicle_geometry"]
NAV_TEMPLATE = yaml.safe_load(NAV_YAML.read_text())
PROFILES = NAV_TEMPLATE["gnss_installation_profiles"]
SENSOR_TO_CAR = np.eye(4)
SENSOR_TO_CAR[:3, :3] = np.array(VEHICLE["rotation_C_from_IMU"]) @ np.array(NAV["lidar_to_imu_rotation"]).reshape(3,3)
SENSOR_TO_CAR[:3, 3] = VEHICLE["positions_C_m"]["lidar"]
np.testing.assert_allclose(SENSOR_TO_CAR[:3, 3], np.array(VEHICLE["positions_C_m"]["imu"]) + np.array(VEHICLE["rotation_C_from_IMU"]) @ NAV["lidar_in_imu_m"], atol=1e-12)
assert VEHICLE["frame_id"] == "track_contact_midpoint_ground_flu"

def dump(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    temp.replace(path)

def frozen():
    lock = read(DS / "split_lock.json")
    result = []
    for role in ROLES:
        path = DS / (role + ".jsonl")
        assert file_hash(path) == lock["manifest_sha256"][path.name]
        rows = [dict(json.loads(line), role=role) for line in path.read_text().splitlines()]
        assert len(rows) == lock["splits"][role]["frames"]
        result.extend(rows)
    assert len(result) == len({r["sample_id"] for r in result}) == 1863
    return result

def rigid(t, rot):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot, t
    return m

def ecef_from_geodetic(lla):
    lat,lon = np.deg2rad(lla[:2])
    h = lla[2]
    e2 = 6.6943799901413165e-3
    n = 6378137.0 / np.sqrt(1-e2*np.sin(lat)**2)
    return np.array([(n+h)*np.cos(lat)*np.cos(lon),(n+h)*np.cos(lat)*np.sin(lon),(n*(1-e2)+h)*np.sin(lat)])

def enu_basis(lla):
    lat,lon = np.deg2rad(lla[:2])
    a,b,c,d = np.sin(lat),np.cos(lat),np.sin(lon),np.cos(lon)
    return np.array([[-c,d,0.],[-a*d,-a*c,b],[b*d,b*c,a]])

def good_fix(f):
    return (f["source_time_valid"] and f["position_type"]==4 and f["heading_flag_raw"]==4 and f["satellites_used"]>0)

def origins():
    # Select the last accepted fix at or before the previously published southern example.
    folder = RELEASE/"samples"/EXAMPLES["validation"]
    t = read(folder/"record.json")["camera_stamp_ns"]
    with np.load(folder/"navigation.npz") as f:
        keys = f["gnss_fields"].tolist()
        available = [(int(stamp),dict(zip(keys,values))) for stamp,values in zip(f["gnss_stamp_ns"],f["gnss_values"]) if stamp<=t]
    stamp,fix = max((pair for pair in available if good_fix(pair[1])), key=lambda x:x[0])
    def lla(f):
        return [float(f[k]) for k in ("latitude_deg","longitude_deg","ellipsoid_height_m")]
    return {"sep":dict(origin=NAV_TEMPLATE["geodetic_origin"],source="harvest_navigation.yaml geodetic_origin"),
            "oct":dict(origin=NAV["geodetic_origin"],source="sensors.json navigation.geodetic_origin"),
            "nov":dict(origin=lla(fix),source=EXAMPLES["validation"],gnss_stamp_ns=stamp)}

SITES = origins()

def inspect(row):
    folder = RELEASE / row["frame_dir"]
    rec = read(folder / "record.json")
    t = row["camera_stamp_ns"]
    assert t == rec["camera_stamp_ns"] and row["sample_id"] == rec["sample_id"]
    profile = gnss_installation.for_recording(t)
    cfg = gnss_installation.resolve(dict(NAV, gnss_installation_profiles=PROFILES), profile)
    site = {"202609":"sep","202610":"oct","202611":"nov"}[row["session"][:6]]
    origin = SITES[site]["origin"]
    cfg["geodetic_origin"] = origin
    c2i = np.asarray(VEHICLE["rotation_C_from_IMU"])
    ant_in_car = np.asarray(VEHICLE["positions_C_m"]["imu"]) + c2i @ cfg["imu_to_left_antenna_m"]
    antenna_key = VEHICLE["positions_C_m"]["antenna"] if profile == "standard" else RUNTIME["sensor_parameters"]["antenna2_C_m"]
    np.testing.assert_allclose(ant_in_car, antenna_key, atol=1e-12)
    result = dict(sample_id=row["sample_id"], role=row["role"], session=row["session"], camera_stamp_ns=t,
                  batch=rec["batch"], motion=rec["motion_method"], site=site, installation=profile,
                  heading_offset_deg=cfg["gnss_heading_offset_deg"], world=False, reason=None)
    try:
        with np.load(folder / "navigation.npz", allow_pickle=False) as pack:
            keys = pack["gnss_fields"].tolist()
            fixes = [dict(stamp_ns=int(stamp), **dict(zip(keys, values))) for stamp,values in zip(pack["gnss_stamp_ns"],pack["gnss_values"])]
            for fix in fixes:
                fix["heading_deg"] = (fix["heading_deg"] - cfg["gnss_heading_offset_deg"]) % 360
            nav = PoseTimeline(pack["imu_stamp_ns"], pack["imu_quat_xyzw"], fixes, cfg)
        antenna, attitude = nav.poses(np.array([t], dtype=np.int64))
    except (FileNotFoundError, PoseSupportError) as e:
        result["reason"] = "missing navigation archive" if isinstance(e, FileNotFoundError) else str(e)
        return result
    assert np.linalg.norm(antenna[0]) < 2000  # Independently check the recording-to-site association at the fix.
    ni = np.clip(np.searchsorted(nav.nt,t,side="right")-1,0,len(nav.nt)-2)
    w = (t-nav.nt[ni])/(nav.nt[ni+1]-nav.nt[ni])
    valid = [f for f in fixes if good_fix(f)]
    fields = ("latitude_deg","longitude_deg","ellipsoid_height_m")
    f0,f1 = (np.array([f[k] for k in fields]) for f in valid[ni:ni+2])
    instant = (1-w)*f0 + w*f1
    site_basis = enu_basis(origin)
    # Heading and tilt use north/up at the vehicle, while all points are exported in the fixed site's axes.
    site_from_imu = (site_basis @ enu_basis(instant).T) @ attitude.as_matrix()[0]
    sensor_pose = rigid(antenna[0] + site_from_imu @ (nav.pIL-nav.pIA),site_from_imu @ nav.RIL.as_matrix())
    car_pose = sensor_pose @ np.linalg.inv(SENSOR_TO_CAR)
    np.testing.assert_allclose(car_pose[:3,:3].T @ car_pose[:3,:3],np.eye(3),atol=1e-12)
    assert abs(np.linalg.det(car_pose[:3,:3])-1) < 1e-12
    antenna_recovered = car_pose[:3, :3] @ ant_in_car + car_pose[:3,3]
    np.testing.assert_allclose(antenna_recovered,antenna[0],atol=1e-8,rtol=0)
    ii = np.clip(np.searchsorted(nav.it,t,side="right")-1,0,len(nav.it)-2)
    fix_ecef = (1-w)*ecef_from_geodetic(f0)+w*ecef_from_geodetic(f1)
    np.testing.assert_allclose(ecef_from_geodetic(origin)+site_basis.T@antenna[0], fix_ecef, atol=2e-8,rtol=0)
    result.update(T_enu_vehicle=car_pose.tolist(), antenna_enu=antenna[0].tolist(),
                  bracket_ns=[int(nav.nt[ni]),int(nav.nt[ni+1])],
                  imu_gap_ms=float(nav.it[ii+1]-nav.it[ii])/1e6,gnss_gap_ms=float(nav.nt[ni+1]-nav.nt[ni])/1e6)
    if rec["motion_method"] == "static_R2":
        result["reason"] = "camera pose available; source scan lacks continuous deskew"
        return result
    result["world"] = True
    return result

def main():
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:
        poses = list(pool.map(inspect, frozen()))
    groups = Counter((r["role"], r["installation"],r["motion"],r["world"],r["reason"]) for r in poses)
    for group,n in sorted(groups.items(),key=lambda kv:str(kv[0])):
        print(*group,n,flush=True)
    for site,meta in SITES.items():
        coords=np.array([np.array(r["T_enu_vehicle"])[:3,3] for r in poses if r["world"] and r["site"]==site])
        print(site,coords.min(0),coords.max(0),flush=True)
        meta["T_ecef_enu"] = rigid(ecef_from_geodetic(meta["origin"]),enu_basis(meta["origin"]).T).tolist()
    dump(OUT/"poses.json",dict(world_crs="WGS 84 geocentric EPSG:4978, metres",sites=SITES,T_vehicle_lidar=SENSOR_TO_CAR.tolist(),
                                references_sha256={k.name:file_hash(k) for k in (MEASUREMENTS,SENSORS,NAV_YAML)},frames=poses))

if __name__ == "__main__":
    main()

