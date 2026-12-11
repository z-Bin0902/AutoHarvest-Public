"""合并最新训练输入对应的逐帧增强点云；在 four_class_semantic_v1 下运行。"""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path.cwd()
BASE = ROOT / "scan_vehicle_relabel80"
SITES = ("sep", "oct", "nov")
AREAS = ("sep_area", "oct_east", "oct_west", "oct_supp", "nov_south", "nov_north", "sep_supp")
SITE_LABEL = ("九月采集地", "十月采集地", "十一月南北区")
AREA_LABEL = ("九月作业区", "十月东区", "十月西区", "十月补标路段", "十一月南区", "十一月北区", "九月补标路段")
LAYER = ("当前实测", "当前帧补点", "历史补点")
STRIDE = 96
XYZ = ("x","y","z")
LOCAL = np.dtype([(a,"<f4") for a in XYZ] + [("source","u1"),("frame_id","<u2"),("area_id","u1")])
EARTH = np.dtype([(a,"<f8") for a in XYZ] + [("site_up_m","<f4"),("source","u1"),
                 ("frame_id","<u2"),("site_id","u1"),("area_id","u1")])


def read(p):
    return json.loads(p.read_bytes())


def write(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, separators=(",",":"), allow_nan=False) + "\n")


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as stream:
        for chunk in iter(lambda:stream.read(4*1024**2),b""):
            h.update(chunk)
    return h.hexdigest()


def ply_header(dtype, n, comments):
    types = {"f4":"float","f8":"double","u1":"uchar","u2":"ushort"}
    props = ["property "+types[dtype[k].str[1:]]+" "+k for k in dtype.names]
    return ("\n".join(["ply","format binary_little_endian 1.0",*["comment "+c for c in comments],
                       "element vertex "+str(n),*props,"end_header"])+"\n").encode("ascii")


def transform(x, t):
    return x @ t[:3,:3].T + t[:3,3]


def rigid(t):
    np.testing.assert_allclose(t[:3,:3].T @ t[:3,:3],np.eye(3),atol=1e-9,rtol=0)
    assert abs(np.linalg.det(t[:3,:3])-1)<1e-8 and np.array_equal(t[3],[0,0,0,1])


def rows_with_dates(index):
    meta = {}
    for role in ("train","validation","test"):
        for line in (ROOT/(role+".jsonl")).read_text().splitlines():
            r=json.loads(line)
            meta[r["sample_id"]]=(role,r["session"],str(r["camera_stamp_ns"]),r["work_area"])
    for r in read(BASE/"补样相机核验.json")["frames"]:
        session=r["session"]
        area={"202609":"sep_supp","202610":"oct_supp"}[session[:6]]
        assert r["sample_id"] not in meta
        meta[r["sample_id"]]=("train",session,str(r["current"]["stamp_ns"]),area)
    assert set(meta)=={r["sample_id"] for r in index} and len(meta)==len(index)
    return meta


def make_preview(points, counts, fid):
    starts=np.r_[0,np.cumsum(counts)]
    selection=[]
    for src,(start,stop) in enumerate(zip(starts[:-1],starts[1:])):
        n=stop-start
        if src==2:
            selection.append(np.arange(start,stop))
        else:
            k=(n+STRIDE-1)//STRIDE
            rng=np.random.default_rng(20261210+3*fid+src)
            selection.append(start+np.sort(rng.choice(n,size=k,replace=False)))
    sample=points[np.concatenate(selection)].astype(np.float64)
    lo=points.min(axis=0).astype(float)
    hi=points.max(axis=0).astype(float)
    scale=np.where(hi>lo,(hi-lo)/65535.,1.)
    coded=np.rint((sample-lo)/scale).clip(0,65535).astype("<u2")
    err=float(np.linalg.norm(coded*scale+lo-sample,axis=1).max(initial=0))
    return coded,list(map(len,selection)),lo.tolist(),hi.tolist(),scale.tolist(),err


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    folder=out/"点云"
    folder.mkdir(exist_ok=True)
    prior=read(BASE/"三维点云核验.json")
    index=BASE/"三维点云逐帧清单.jsonl"
    assert sha(index)==prior["index_sha256"]
    assert sha(BASE/"几何输入核验.json")==prior["model_inputs_sha256"]
    rows=[json.loads(s) for s in index.read_text().splitlines()]
    meta=rows_with_dates(rows)
    summary_counts={k:np.sum([r["counts"] for r in rows if r["world"] and r["site"]==k],axis=0)
                    for k in SITES}
    all_counts=sum(summary_counts.values())
    dest={"all":folder/"全部采集地_ECEF.ply",**{s:folder/(n+"_ENU.ply") for s,n in zip(SITES,SITE_LABEL)}}
    matrices={s:np.asarray(prior["sites"][s]["T_ecef_enu"]) for s in SITES}
    for t in matrices.values():rigid(t)
    header={}
    for key in dest:
        comments=["units metres","source 0 measured 1 current frame fill 2 historical fill",
                  "frame_id and area_id reference external frame index"]
        if key=="all":
            comments+=["WGS 84 geocentric EPSG:4978, site_up_m is local ENU Up per site"]
            header[key]=ply_header(EARTH,all_counts.sum(),comments)
        else:
            origin=prior["sites"][key]["origin"]
            comments+=["WGS 84 fixed local ENU: x east y north z up","origin lat lon ellipsoid height "+
                       " ".join(map(str,origin))]
            header[key]=ply_header(LOCAL,summary_counts[key].sum(),comments)
    seen=Counter();site_start=Counter();record=[];global_start=0;preview_start=0
    body_error=0.;preview_error=0.
    with ExitStack() as stack:
        streams={k:stack.enter_context(p.open("wb")) for k,p in dest.items()}
        pv=stack.enter_context((out/"预览采样.bin").open("wb"))
        for k,h in header.items():streams[k].write(h)
        for fid,r in enumerate(rows):
            sid,site=r["sample_id"],r["site"]
            role,session,stamp,area=meta[sid]
            assert role==r["role"] and area in AREAS and area.startswith(site)
            frame=dict(frame_id=fid,sample_id=sid,site=site,area=area,session=session,role=role,
                       stamp_ns=stamp,counts=r["counts"],world=r["world"],issue=r["world_issue"])
            record.append(frame)
            with np.load(BASE/r["path"],allow_pickle=False) as f:
                assert sid==str(f["sample_id"]) and stamp==str(int(f["camera_stamp_ns"]))
                assert site==str(f["site"]) and bool(f["world_valid"])==r["world"]
                count=f["n_per_source"].astype(int)
                np.testing.assert_array_equal(count,r["counts"])
                n=int(count.sum())
                source=f["source"]
                assert np.array_equal(source,np.repeat(np.arange(3,dtype=np.uint8),count))
                if not r["world"]:
                    assert "enu_xyz" not in f and r["world_issue"]
                    continue
                enu=f["enu_xyz"]; pose=f["T_enu_vehicle"]
                assert enu.shape==(n,3) and enu.dtype==np.float32 and np.isfinite(enu).all()
                rigid(pose)
                diff=transform(f["vehicle_xyz"].astype(float),pose)-enu
                body_error=max(body_error,float(np.linalg.norm(diff,axis=1).max()))
                assert body_error<.0003
                site_id=SITES.index(site); aid=AREAS.index(area)
                local=np.empty(n,dtype=LOCAL);global_pts=np.empty(n,dtype=EARTH)
                earth_xyz=transform(enu.astype(float),matrices[site])
                for col,a,b in zip(XYZ,enu.T,earth_xyz.T):
                    local[col]=a;global_pts[col]=b
                for arr in (local,global_pts):
                    arr["source"]=source;arr["frame_id"]=fid;arr["area_id"]=aid
                global_pts["site_id"]=site_id;global_pts["site_up_m"]=enu[:,2]
                local.tofile(streams[site]);global_pts.tofile(streams["all"])
                codes,sizes,lo,hi,scales,err=make_preview(enu,count,fid)
                codes.tofile(pv)
                frame.update(site_start=site_start[site],global_start=global_start,
                             preview_start=preview_start,preview_counts=sizes,lo=lo,hi=hi,scale=scales,
                             T_enu_vehicle=pose.tolist())
                site_start[site]+=n;global_start+=n;preview_start+=len(codes)
                preview_error=max(preview_error,err);seen[site]+=1
                if (fid+1)%250==0:print("合并",fid+1,"/",len(rows),flush=True)
    assert global_start==int(all_counts.sum())
    # 从实际写出的 PLY 回读每个顶点，与逐帧 ENU 和点源逐项比对。
    views={}
    for k,p in dest.items():
        n=global_start if k=="all" else site_start[k]
        dt=EARTH if k=="all" else LOCAL
        with p.open("rb") as f:assert f.read(len(header[k]))==header[k]
        assert p.stat().st_size==len(header[k])+n*dt.itemsize
        views[k]=np.memmap(p,mode="r",dtype=dt,offset=len(header[k]),shape=(n,))
    earth_error=0.
    for f0,r in zip(record,rows):
        if not f0["world"]:continue
        site=f0["site"];fid=f0["frame_id"];sid=f0["sample_id"]
        n=sum(f0["counts"]);a=f0["site_start"];b=f0["global_start"]
        land=views[site][a:a+n];earth=views["all"][b:b+n]
        with np.load(BASE/r["path"]) as f:
            orig=f["enu_xyz"];src=f["source"]
        for k,axis in enumerate(XYZ):assert np.array_equal(land[axis],orig[:,k])
        for arr in (land,earth):
            assert np.array_equal(arr["source"],src) and np.all(arr["frame_id"]==fid)
            assert np.all(arr["area_id"]==AREAS.index(f0["area"]))
        assert np.all(earth["site_id"]==SITES.index(site)) and np.array_equal(earth["site_up_m"],orig[:,2])
        xyz=np.column_stack([earth[k] for k in XYZ])
        t=matrices[site]
        delta=(xyz-t[:3,3])@t[:3,:3]-orig
        earth_error=max(earth_error,float(np.linalg.norm(delta,axis=1).max()))
        assert earth_error<1e-6
    indexfile=out/"逐帧索引.json"
    write(indexfile,dict(sites=SITES,areas=AREAS,area_labels=AREA_LABEL,source=LAYER,frames=record))
    def subgroup(recs):
        valid=[r for r in recs if r["world"]]
        values=np.sum([r["counts"] for r in valid],axis=0,dtype=np.int64) if valid else np.zeros(3,dtype=int)
        return dict(frames=len(recs),world_frames=len(valid),sources=values.tolist(),points=int(values.sum()))
    proof=dict(crs="WGS 84 geocentric EPSG:4978",sources=LAYER,sites=prior["sites"],site_labels=dict(zip(SITES,SITE_LABEL)),
               area_labels=dict(zip(AREAS,AREA_LABEL)),total=subgroup(record),
               role_totals={k:subgroup([r for r in record if r["role"]==k]) for k in ("train","validation","test")},
               site_totals={k:subgroup([r for r in record if r["site"]==k]) for k in SITES},
               area_totals={k:subgroup([r for r in record if r["area"]==k]) for k in AREAS},
               unavailable_reasons=dict(Counter(r["issue"] for r in record if not r["world"])),
               preview_points=preview_start,preview_stride=STRIDE,max_preview_error_m=preview_error,
               max_vehicle_to_archived_enu_rounding_m=body_error,max_disk_ecef_to_archived_enu_m=earth_error,
               original_cloud_index_sha256=sha(index),geometry_input_sha256=prior["model_inputs_sha256"],
               frame_index_sha256=sha(indexfile),preview_sha256=sha(out/"预览采样.bin"),
               files={k:dict(path=str(p.relative_to(out)),bytes=p.stat().st_size,sha256=sha(p))
                      for k,p in dest.items()})
    for role,r in prior["roles"].items():
        assert (r["frames"],r["world_frames"])==(proof["role_totals"][role]["frames"],proof["role_totals"][role]["world_frames"])
    write(out/"跨帧场景核验.json",proof)
    print("全部PLY逐点回读通过",proof["total"],"地心往返最大误差",earth_error,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    main(parser.parse_args().out)

