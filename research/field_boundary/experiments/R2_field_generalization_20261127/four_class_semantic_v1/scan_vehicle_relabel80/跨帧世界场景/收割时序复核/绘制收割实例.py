"""用同一片世界坐标方格的两次实测表面和两张真实图像显示收割变化。"""
import json
from pathlib import Path
import sys
from datetime import datetime,timezone,timedelta

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from PIL import Image

ROOT=Path.cwd()
BASE=ROOT/"scan_vehicle_relabel80"


def photo(r,index,role):
    rgbpath=ROOT/"camera_history_current_lidar80/camera"/(role+"_rgb.npy")
    rgb=np.load(rgbpath,mmap_mode="r")
    if index<len(rgb):return rgb[index]
    p=ROOT/"vehicle_surface_probe/area_subtypes80/sensor_cache/samples"/r["sample_id"]/"image.png"
    canvas=np.zeros((320,416,3),np.uint8)
    with Image.open(p) as im:canvas[1:-1]=np.asarray(im.convert("RGB").resize((416,318),Image.Resampling.BOX))
    return canvas


def sides(case):
    role=case["role"]
    ordered=json.loads((ROOT/"vehicle_neighborhood_middle80"/(role+"_inputs.json")).read_bytes())["ordered_ids"]
    target=BASE/"targets.npy" if role=="train" else ROOT/"camera_history_current_lidar80/targets/validation.npy"
    y=np.load(target,mmap_mode="r")
    cells=list(map(tuple,case["cells"])); cellset=set(cells)
    for part,cls in (("before",0),("after",2)):
        r=case[part+"_frame"];sid=r["sample_id"]
        i=ordered.index(sid)
        with np.load(BASE/"三维点云"/role/(sid+".npz")) as f:
            n=int(f["n_per_source"][0])
            xyz=f["enu_xyz"][:n];car=f["vehicle_xyz"][:n];pix=f["cell"][:n]+416
            ids=np.floor(xyz[:,:2]/.5).astype(int)
        keep=(car[:,0]>=3)&(np.hypot(car[:,0],car[:,1])<=20)
        keep &= np.array([tuple(c) in cellset for c in ids])
        xx,pp,ids=xyz[keep],pix[keep],ids[keep]
        inner=ndimage.binary_erosion(y[i]==cls,structure=np.ones((5,5),bool))
        assert np.all(inner.ravel()[pp])
        heights=np.array([np.median(xx[(ids[:,0]==a)&(ids[:,1]==b),2]) for a,b in cells])
        assert np.isfinite(heights).all()
        yield r,photo(r,i,role),pp,heights


def main(out):
    data=json.loads((out/"同一田面收割状态复核.json").read_bytes())
    case=data["example"];rows=list(sides(case));p,q=rows[0][3],rows[1][3]
    diff=p-q
    assert (diff>=.30-1e-5).all()
    meta={"同帧对连通格数":len(p),"两帧拍摄时间差秒":case["elapsed_s"],
          "两次最近实测的逐格表面降幅_米":dict(zip(("最小","P5","中位数","P95","最大"),np.percentile(diff,[0,5,50,95,100]).tolist())),
          "区域内两帧实测回波数":[len(row[2]) for row in rows],
          "时间戳_ns":[r["stamp_ns"] for r,_,_,_ in rows],"样本ID":[r["sample_id"] for r,_,_,_ in rows]}
    (out/"收割实例读数.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,"font.size":10,"text.color":"#223931"})
    fig=plt.figure(figsize=(12.3,4.8),facecolor="white")
    g=fig.add_gridspec(1,3,width_ratios=(1,1,.71),left=.028,right=.981,bottom=.17,top=.77,wspace=.30)
    fig.text(.03,.92,"同一片田在两次经过时的收割状态",size=18,weight="bold")
    region="训练区" if case["role"]=="train" else "南区验证"
    fig.text(.03,.84,f"{region}  ·  相隔 {case['elapsed_s']/60:.2f} 分钟  ·  {len(p)} 个相邻的 0.5 米 × 0.5 米世界坐标格",fontsize=11,color="#455b50")
    for j,(r,rgb,pix,h) in enumerate(rows):
        ax=fig.add_subplot(g[j]);ax.imshow(rgb)
        visible=np.zeros(rgb.shape[:2],bool);visible.ravel()[pix]=True
        area=ndimage.binary_fill_holes(ndimage.binary_closing(ndimage.binary_dilation(visible,iterations=2),
              iterations=3))
        ax.contour(area.astype(float),levels=[.5],colors=["#4af2eb"],linewidths=1.4)
        ax.imshow(np.dstack((np.full(visible.shape,.1),np.full(visible.shape,.96),np.full(visible.shape,.88),visible*.32)))
        stamp=datetime.fromtimestamp(int(r["stamp_ns"])*1e-9,timezone(timedelta(hours=8)))
        ax.set_title(("较早 · 人工标注未收割" if not j else "较晚 · 人工标注已收")+"   "+stamp.strftime("%H:%M:%S"),loc="left",fontsize=11,weight="bold")
        ax.axis("off")
    ax=fig.add_subplot(g[2])
    for a,b in zip(p,q):ax.plot([0,1],[a,b],color="#749fa4",lw=.8,alpha=.5)
    ax.scatter(np.zeros(len(p)),p,s=10,color="#237368",zorder=3)
    ax.scatter(np.ones(len(q)),q,s=10,color="#b17633",zorder=3)
    ax.set(xlim=(-.23,1.23),xticks=[0,1],xticklabels=["较早","较晚"],ylabel="当地世界高度 U（米）")
    ax.set_title("同一地格的实测表面",loc="left",fontsize=11,weight="bold")
    ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.16)
    fig.text(.03,.06,f"青色标出同一片地格在两幅图中的位置。每条细线连接一个格内两次实测回波的中位高度，降幅为 {diff.min()*100:.0f}–{diff.max()*100:.0f} 厘米，中位数 {np.median(diff)*100:.0f} 厘米。",fontsize=10,color="#455b50")
    fig.savefig(out/"同一片田收割前后.png",dpi=165,facecolor="white");plt.close(fig)
    print(meta)


if __name__=="__main__":main(Path(sys.argv[1]))

