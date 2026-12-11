"""以地格为单位比较同一块道路的高、低处。各对等权，两版模型使用同一批实测点。"""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


NAMES = ("图像平面编码的中融合","车辆三维邻域编码的中融合")
KEYS = ("reference","vehicle")
SEEDS = (2411,7351,9817)
CLASSES = ("未收割作物","道路","已收区","不可通行区")
CUTS = ("10","20","30")


def qstats(v):
    if len(v) == 0:
        return None
    return dict(zip(("最小","P5","中位数","P95","最大"),
                    np.percentile(v,[0,5,50,95,100]).tolist()))


def describe_predictions(v):
    # 位置、模型、种子、高低（先低后高）、预测类别。
    frequencies = v.mean(axis=0)
    error = 100*(1-frequencies[:,:,:,1])
    result = {}
    for i,name in enumerate(NAMES):
        avg = error[i].mean(axis=0)
        result[name] = dict(低段错分百分比=float(avg[0]),高段错分百分比=float(avg[1]),
                高减低百分点=float(avg[1]-avg[0]),
                分种子={str(s):{"低":float(e[0]),"高":float(e[1]),"高减低":float(e[1]-e[0])}
                       for s,e in zip(SEEDS,error[i])},
                低段去向百分比=dict(zip(CLASSES,(frequencies[i,:,0].mean(axis=0)*100).tolist())),
                高段去向百分比=dict(zip(CLASSES,(frequencies[i,:,1].mean(axis=0)*100).tolist())))
    return result


def road_axis(cells):
    """只在细长路块上比较长轴两端，避免把横向路拱当作沿路起伏。"""
    xy = (np.floor(cells[:,:2] / .5) + .5) * .5
    centered = xy - xy.mean(axis=0)
    eig, axes = np.linalg.eigh(centered.T @ centered)
    if eig[1] < 4*eig[0] or eig[1] <= 0:
        return None
    axis = axes[:,1] if axes[0,1] >= 0 else -axes[:,1]
    projected = centered @ axis
    q10,q20,q80,q90 = np.percentile(projected,[10,20,80,90])
    if q90-q10 < 5:
        return None
    left, right = projected<=q20, projected>=q80
    ground = np.median(cells[right,2])-np.median(cells[left,2])
    surface = np.median(cells[right,3])-np.median(cells[left,3])
    info = dict(长度P90减P10_米=float(q90-q10),地面末端减首端_米=float(ground),
                实测路面末端减首端_米=float(surface))
    return info, left, right


def opposite_ends(cells, scores, low, high):
    lo,hi = cells[low],cells[high]
    dh = hi[None,:,2]-lo[:,None,2]
    dr = abs(hi[None,:,4]-lo[:,None,4])
    dd = abs(np.log(hi[None,:,5])-np.log(lo[:,None,5]))
    allowed = (dh>=.20) & (dr<=2.) & (dd<=np.log(1.5))
    partners = maximum_bipartite_matching(csr_matrix(allowed),perm_type="column")
    metrics = dict(地形较高端减较低端斜距_米=float(np.median(hi[:,4])-np.median(lo[:,4])),
                   两端满足配对条件的不重复对数=int(np.sum(partners>=0)))
    raw = np.stack((scores[low].mean(axis=0),scores[high].mean(axis=0)),axis=2)
    return metrics, raw


def main(out):
    census = json.loads((out/"逐帧地面.json").read_bytes())
    proofs = json.loads((out/"模型核验.json").read_bytes())
    assert sorted((r["encoder"],r["seed"]) for r in proofs) == sorted((k,s) for k in KEYS for s in SEEDS)
    maps = [[np.load(out/f"{k}_{s}.npy",mmap_mode="r") for s in SEEDS] for k in KEYS]
    yi = np.load(Path.cwd()/"camera_history_current_lidar80/targets/validation.npy",mmap_mode="r")
    bucket = {c:[] for c in CUTS}
    all_p = [p for r in census for p in r["patches"]]
    result = dict(范围="南区冻结验证集；各帧独立计地块，连续帧可能重复观测相同物理位置。",
                  规则="人工道路四连通分量内，排除距标签边缘不超过2个工作像素的位置。仅保留30米以内当前实测、有效地面拟合、重力方向上离拟合地面至多0.20米的路面回波。0.5米车体XY方格，每格至少3点，取各量中位数。对有效格做八邻接，两相邻格地面阶差至多0.35米，每块至少12格。重力标高取同帧ENU向上分量，平移只改变零点。各地块以地面高度第25和75百分位选低高两端。两格斜距差至多2米，周围实测点密度之比至多1.5，地面高差门槛分别为0.10、0.20（主结果）、0.30米。先最大化不复用格的配对数，同数时最小化距离与密度差。同一对中两版均按格内实测道路像素计错分比例，格对与三种子分别等权。人工掩膜仅用于诊断。",
                  帧数=len(census),有道路标注帧数=sum(r["road"] for r in census),
                  道路且有姿态帧数=sum(r["road"] and r["pose"] for r in census),
                  有足够连续路面帧数=sum(bool(r["patches"]) for r in census),
                  路块总数=len(all_p),路块地格数=sum(p["cells"] for p in all_p),
                  路块实测点数=sum(p["return_pixels"] for p in all_p),
                  路块地面高差P90减P10_米=qstats([p["relief"] for p in all_p]),
                  路块地面高差最大减最小_米=qstats([p["full_range"] for p in all_p]),
                  锁定模型=proofs,配对={})
    illustration = None
    axes = []
    end_predictions = []
    for r in census:
        if not r["patches"]:
            continue
        i = r["frame"]
        with np.load(out/"land"/f"{i}.npz") as f:
            data,pix,mapping = f["values"],f["pixels"],f["mapping"]
            counts = np.bincount(mapping, minlength=len(data))
            assert np.array_equal(counts,data[:,-1])
            assert np.all(yi[i].ravel()[pix]==1)
            spectra = np.zeros((len(data),len(KEYS),len(SEEDS),4))
            for m,row in enumerate(maps):
                for j,pred in enumerate(row):
                    cls = pred[i].ravel()[pix]
                    hist = np.bincount(4*mapping+cls,minlength=4*len(data)).reshape(-1,4)
                    spectra[:,m,j,:] = hist/counts[:,None]
            np.testing.assert_allclose(spectra.sum(axis=-1),1)
            for patch in r["patches"]:
                tag = patch["part"]
                within = f["parts"]==tag
                axis = road_axis(data[within])
                long_slope = False
                if axis is not None:
                    info,first,last = axis
                    long_slope = abs(info["地面末端减首端_米"])>=.20
                    if long_slope:
                        low,high = (first,last) if info["地面末端减首端_米"]>0 else (last,first)
                        comparison,raw = opposite_ends(data[within],spectra[within],low,high)
                        info.update(comparison)
                        end_predictions.append(raw)
                    axes.append(dict(frame=i,part=tag,sample_id=r["sample_id"],**info))
                for cut in CUTS:
                    pairs = f[f"pairs_{tag}_{cut}"]
                    assert len(pairs) == patch["pairs"][cut]
                    if len(pairs) == 0:
                        continue
                    if cut=="20" and long_slope and (illustration is None or len(pairs)>illustration["pairs"]):
                        illustration=dict(frame=i,sample_id=r["sample_id"],part=tag,pairs=len(pairs),
                                          沿路两端高差_米=abs(info["地面末端减首端_米"]),
                                          长轴长度_米=info["长度P90减P10_米"],
                                          rule="从长轴两端相差至少20厘米的路块，取整个地块内可配对数最多者；同数取较早帧。不使用模型预测。图中两标记是按距离和密度配对的格。")
                    for a,b in pairs:
                        bucket[cut].append((r["session"],i,tag,
                            np.stack((spectra[a],spectra[b]),axis=2),
                            (data[b,2]-data[a,2], data[b,3]-data[a,3], abs(data[b,4]-data[a,4]),
                             max(data[a,5], data[b,5])/min(data[a,5],data[b,5])),(int(counts[a]),int(counts[b]))))
    for cut, rows in bucket.items():
        if not rows:
            result["配对"][cut] = dict(对数=0)
            continue
        session = np.array([r[0] for r in rows])
        frame = np.array([r[1] for r in rows])
        parts = set((r[1],r[2]) for r in rows)
        v = np.stack([r[3] for r in rows])
        physical = np.array([r[4] for r in rows])
        result["配对"][cut] = item = dict(对数=len(rows),地块数=len(parts),帧数=len(set(frame)),
                 录制段数=len(set(session)),各侧实测像素数_先低后高=np.sum([r[5] for r in rows],axis=0).tolist(),
                 配对等权=describe_predictions(v),录制段={},帧等权=describe_predictions(np.stack(
                     [v[frame==f].mean(axis=0) for f in np.unique(frame)])),
                 录制段等权=describe_predictions(np.stack(
                     [v[session==s].mean(axis=0) for s in np.unique(session)])))
        item["配对条件核对"] = {k:qstats(t) for k,t in zip(
                ("拟合地面高减低_米","实测路面高减低_米","绝对斜距差_米","点密度比_大除以小"),physical.T)}
        item["实测路面同向对数"] = int(np.sum(physical[:,1]>0))
        for s in np.unique(session):
            keep = session==s
            item["录制段"][s] = dict(对数=int(keep.sum()),帧数=len(np.unique(frame[keep])),
                                      配对等权=describe_predictions(v[keep]))
        for m,name in enumerate(NAMES):
            delta = 100*(v[:,m,:,0,1]-v[:,m,:,1,1]).mean(axis=1)
            fr = np.array([delta[frame==f].mean() for f in np.unique(frame)])
            item["配对等权"][name]["逐帧高处错得更多_更少_相等"] = [
                int((fr>1e-8).sum()),int((fr< -1e-8).sum()),int((abs(fr)<=1e-8).sum())]
    assert illustration is not None
    result["图例选择"] = illustration
    spans = np.array([abs(a["地面末端减首端_米"]) for a in axes])
    strong = [a for a in axes if abs(a["地面末端减首端_米"])>=.20]
    result["沿路长轴"] = dict(规则="只取车体XY格长短主轴标准差比至少2、长轴P90减P10至少5米的路块。分别取长轴前后20%格的地面标高中位数，再计算两端差。长轴为路形近似，不表示车辆行驶轨迹。",
        地块数=len(axes),帧数=len({a["frame"] for a in axes}),
        两端绝对高差_米=qstats(spans),至少20厘米地块数=len(strong),
        至少20厘米帧数=len({a["frame"] for a in strong}),
        至少20厘米且实测路面同向地块数=sum(a["地面末端减首端_米"]*a["实测路面末端减首端_米"]>0 for a in strong),
        两端斜距绝对差中位数分布_米=qstats([abs(a["地形较高端减较低端斜距_米"]) for a in strong]),
        高差至少20厘米且两端存在可比格的地块数=sum(a["两端满足配对条件的不重复对数"]>0 for a in strong),
        两端满足配对条件的不重复对总数=sum(a["两端满足配对条件的不重复对数"] for a in strong),
        未控制雷达距离和密度的两端错分_地块等权=describe_predictions(np.stack(end_predictions)) if end_predictions else None,
        逐地块=axes)
    (out/"南区连续道路地形与错分.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    for cut,s in result["配对"].items():
        print(cut,s["对数"],[(n,round(v["低段错分百分比"],2),round(v["高段错分百分比"],2))
                              for n,v in s["配对等权"].items()])
    print(illustration,flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

