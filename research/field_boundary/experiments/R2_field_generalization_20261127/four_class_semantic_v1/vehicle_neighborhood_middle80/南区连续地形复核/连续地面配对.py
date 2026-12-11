"""从当前实测道路点构造连续地块并配对，不读取预测；在冻结数据集的根目录运行。"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


GRID = .5
MIN_POINTS = 3
MIN_CELLS = 12
GAPS = (.10, .20, .30)
COLS = ("x", "y", "ground", "surface", "range", "density", "u", "v", "points")


def group_land(grid, values):
    # 同一帧中还需在图像上同属一个人工道路连通域。
    lookup = {tuple(key): i for i, key in enumerate(grid)}
    ii, jj = [], []
    for i, (label, x, y) in enumerate(grid):
        for dx, dy in ((0,1), (1,-1), (1,0), (1,1)):
            j = lookup.get((label, x+dx, y+dy))
            if j is not None and abs(values[i,2] - values[j,2]) <= .35:
                ii.append(i)
                jj.append(j)
    adj = csr_matrix((np.ones(len(ii)), (ii,jj)), shape=(len(grid),len(grid)))
    return connected_components(adj, directed=False)[1]


def match_cells(values, ids, gap):
    h, r, d = values[:,2], values[:,4], values[:,5]
    t1, t3 = np.quantile(h[ids], [.25,.75])
    if t3 <= t1:
        return np.empty((0,2), dtype=int)
    lo, hi = ids[h[ids] <= t1], ids[h[ids] >= t3]
    dz = h[hi][None,:] - h[lo][:,None]
    dr = np.abs(r[hi][None,:] - r[lo][:,None])
    dd = np.abs(np.log(d[hi])[None,:] - np.log(d[lo])[:,None])
    good = (dz >= gap) & (dr <= 2.) & (dd <= np.log(1.5))
    costs = np.where(good, dr/2 + dd/np.log(1.5), 1e8)
    # 虚拟节点接收未匹配格。先最大化配对数，同数时选距离与密度最接近的。
    dummy = np.full((len(lo),len(lo)), 4.*(len(lo)+len(hi)+1))
    row, col = linear_sum_assignment(np.concatenate((costs,dummy),axis=1))
    matched = col < len(hi)
    row, col = row[matched], col[matched]
    assert np.all(good[row,col])
    return np.column_stack((lo[row], hi[col]))


def sample_cells(mask, cloud, terrain):
    w = mask.shape[1]
    n = int(cloud["n_per_source"][0])
    pix = terrain["flat"]
    assert np.array_equal(cloud["cell"][:n]+w, pix)
    assert np.array_equal(cloud["measured_scan_index"], terrain["source_index"])
    assert np.all(cloud["source"][:n] == 0)
    xyz = cloud["vehicle_xyz"][:n].astype(float)
    rot = cloud["T_enu_vehicle"][:3,:3]
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-6)
    up = rot[2]
    assert up[2] > 0
    g = xyz.copy()
    g[:,2] = terrain["ground_z"]
    z_surface = xyz @ up
    z_ground = g @ up
    np.testing.assert_allclose(z_surface-cloud["enu_xyz"][:n,2]+cloud["T_enu_vehicle"][2,3],
                               0, atol=3e-4)
    road = mask == 1
    comp = ndimage.label(road)[0]
    interior = ndimage.distance_transform_edt(np.pad(road,1))[1:-1,1:-1] > 2
    rr, den = terrain["range"], terrain["density"]
    take = np.flatnonzero(interior.ravel()[pix] & (terrain["ground_valid"]>0)
                          & (np.abs(z_surface-z_ground)<=.20) & (rr<=30) & (den>0))
    if not len(take):
        return None
    xy = np.floor(xyz[take,:2]/GRID).astype(np.int32)
    address = np.column_stack((comp.ravel()[pix[take]],xy))
    uniq, ids, counts = np.unique(address, axis=0, return_inverse=True, return_counts=True)
    ids = ids.ravel()
    keep = counts >= MIN_POINTS
    cells = np.flatnonzero(keep)
    if len(cells)<MIN_CELLS:
        return None
    rawvals = np.column_stack((xyz[take,0],xyz[take,1],z_ground[take],z_surface[take],
                               rr[take],den[take],pix[take]%w,pix[take]//w))
    order = np.argsort(ids, kind="stable")
    starts = np.r_[0,np.cumsum(counts)[:-1]]
    values = np.array([np.median(rawvals[order[s:s+c]],axis=0)
                       for s,c in zip(starts[keep],counts[keep])])
    values = np.column_stack((values,counts[keep]))
    parts = group_land(uniq[keep],values)
    big = np.bincount(parts)[parts] >= MIN_CELLS
    if not big.any():
        return None
    original = cells[big]
    mapping = np.full(len(counts),-1)
    mapping[original] = np.arange(len(original))
    anchors = mapping[ids] >= 0
    return values[big], parts[big], pix[take[anchors]], mapping[ids[anchors]]


def main(out):
    root = Path.cwd()
    rows = [json.loads(v) for v in (root/"validation.jsonl").read_text().splitlines()]
    ids = json.loads((root/"vehicle_neighborhood_middle80/validation_inputs.json").read_bytes())["ordered_ids"]
    assert [r["sample_id"] for r in rows] == ids
    masks = np.load(root/"camera_history_current_lidar80/targets/validation.npy",mmap_mode="r")
    assert len(rows) == len(masks) == 370
    geo = out/"land"
    geo.mkdir(exist_ok=True)
    result = []
    for i, (row,mask) in enumerate(zip(rows,masks)):
        sid = row["sample_id"]
        rec = dict(frame=i, sample_id=sid, session=row["session"], road=bool((mask==1).any()),
                   pose=False, patches=[])
        result.append(rec)
        with np.load(root/"scan_vehicle_relabel80/三维点云/validation"/(sid+".npz")) as cloud:
            assert str(cloud["sample_id"])==sid and int(cloud["camera_stamp_ns"])==row["camera_stamp_ns"]
            rec["pose"] = bool(cloud["world_valid"])
            if not (rec["road"] and rec["pose"]):
                continue
            with np.load(root/"vehicle_surface_probe/terrain_cache"/(sid+".npz")) as terrain:
                packed = sample_cells(mask,cloud,terrain)
        if packed is None:
            continue
        values, parts, pixels, mapping = packed
        arrays = dict(values=values, parts=parts, pixels=pixels, mapping=mapping)
        for part in np.unique(parts):
            cid = np.flatnonzero(parts==part)
            h = values[cid,2]
            quant = np.percentile(h,[0,10,90,100])
            record = dict(part=int(part), cells=len(cid), return_pixels=int(values[cid,-1].sum()),
                          relief=float(quant[2]-quant[1]), full_range=float(quant[3]-quant[0]),
                          pairs={})
            for gap in GAPS:
                key = str(round(gap*100))
                pairs = match_cells(values,cid,gap)
                record["pairs"][key] = len(pairs)
                arrays[f"pairs_{part}_{key}"] = pairs
            rec["patches"].append(record)
        np.savez_compressed(geo/f"{i}.npz",**arrays)
    (out/"逐帧地面.json").write_text(json.dumps(result,ensure_ascii=False,indent=1))
    print("地形完成",len(rows),sum(bool(v["patches"]) for v in result),"帧地块通过门槛",flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

