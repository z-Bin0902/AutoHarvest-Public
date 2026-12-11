"""从已配对的真实南区画面画出道路、地面纵横起伏和两版预测。"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


PALETTE = np.array([[228,174,62],[101,135,178],[73,151,108],[150,116,153]],dtype=np.uint8)
CLASSES = ("未收割作物","道路","已收区","不可通行区")
MARKERS = (("o","#2364a4"),("^","#bd3d34"))


def mark(ax, x, y):
    for px,py,(marker,color) in zip(x,y,MARKERS):
        ax.plot(px,py,marker=marker,ms=7.5,mec="white",mew=1.2,mfc=color,ls="none",zorder=5)


def photo(ax, image, title, road_mask, marks):
    ax.imshow(image)
    ax.contour(road_mask.astype(float),levels=[.5],colors=["white"],linewidths=.9)
    mark(ax,marks[:,6],marks[:,7])
    ax.set_title(title,loc="left",fontsize=12,fontweight="bold")
    ax.set_axis_off()


def main(out):
    root = Path.cwd()
    result = json.loads((out/"南区连续道路地形与错分.json").read_bytes())
    chosen = result["图例选择"]
    i,part = chosen["frame"],chosen["part"]
    rgb = np.load(root/"camera_history_current_lidar80/camera/validation_rgb.npy",mmap_mode="r")[i]
    target = np.load(root/"camera_history_current_lidar80/targets/validation.npy",mmap_mode="r")[i]
    with np.load(out/"land"/f"{i}.npz") as f:
        vals = f["values"]
        cells = vals[f["parts"]==part]
        pairs = f[f"pairs_{part}_20"]
        gaps = vals[pairs[:,1],2]-vals[pairs[:,0],2]
        idx = int(np.argmin(np.abs(gaps-np.median(gaps))))
        marks = vals[pairs[idx]]
    plt.rcParams.update({"font.family":"Noto Sans CJK JP","axes.unicode_minus":False,
                         "font.size":9,"axes.edgecolor":"#77817d","axes.labelcolor":"#24372e",
                         "text.color":"#1a2b25","xtick.color":"#33483e","ytick.color":"#33483e"})
    fig = plt.figure(figsize=(10.5,8.3),facecolor="white")
    grid = fig.add_gridspec(2,2,left=.055,right=.965,bottom=.124,top=.875,
                            wspace=.17,hspace=.37,height_ratios=(1,1))
    fig.text(.055,.95,"同一块道路的高低变化与分割",size=19,weight="bold")
    fig.text(.055,.911,"南区验证样例    "+chosen["sample_id"]+
             "    ·    白线为人工标注的道路轮廓",size=10,color="#455b50")
    photo(fig.add_subplot(grid[0,0]),rgb,"原始相机画面",target==1,marks)
    right=grid[0,1].subgridspec(2,2,width_ratios=(1,.03),height_ratios=(1,.77),
                                hspace=.66,wspace=.06)
    ath = fig.add_subplot(right[0,0])
    cax = fig.add_subplot(right[0,1])
    axline = fig.add_subplot(right[1,0])
    ath.set_facecolor("#d4d8d5")
    z = cells[:,2]-np.median(cells[:,2])
    xy = np.floor(cells[:,:2]/.5).astype(int)
    low = xy.min(axis=0)
    size = xy.max(axis=0)-low+1
    image = np.full((size[1],size[0]),np.nan)
    offset=xy-low
    image[offset[:,1],offset[:,0]]=z
    edgex=(np.arange(size[0]+1)+low[0])*.5
    edgey=(np.arange(size[1]+1)+low[1])*.5
    amplitude = np.ceil(max(abs(z))/.05)*.05
    heat = ath.pcolormesh(edgex,edgey,np.ma.masked_invalid(image),cmap="RdBu_r",
                          norm=TwoSlopeNorm(vmin=-amplitude,vcenter=0,vmax=amplitude),
                          shading="flat",rasterized=True)
    ath.set_aspect("equal",adjustable="box")
    mark(ath,marks[:,0],marks[:,1])
    ath.set_ylabel("向左（米）")
    ath.set_title("地面相对标高（米）  ·  灰色无有效路面格",loc="left",fontsize=11,weight="bold",pad=8)
    ath.tick_params(axis="x",labelbottom=False)
    fig.colorbar(heat,cax=cax)
    bins=np.floor(cells[:,0]/2).astype(int)
    bx=[]; mid=[]; lower=[]; upper=[]
    for k in np.unique(bins):
        pick=bins==k
        if pick.sum()<3:
            continue
        bx.append(np.median(cells[pick,0]))
        a,b,c=np.quantile(z[pick],[.1,.5,.9])
        lower.append(a);mid.append(b);upper.append(c)
    axline.fill_between(bx,lower,upper,color="#9fc8b1",alpha=.6,label="格间 P10—P90")
    axline.plot(bx,mid,marker=".",color="#236249",lw=1.5,label="地面中位数")
    axline.set_xlim(edgex[0],edgex[-1])
    axline.axhline(0,color="#98a29a",lw=.6,ls="--",zorder=0)
    axline.set_xlabel("车辆前方距离（米）",labelpad=1)
    axline.set_ylabel("相对标高（米）")
    axline.legend(loc="upper left",ncols=2,fontsize=7,frameon=False,borderpad=.15,
                  handlelength=1.4,columnspacing=.9)
    axline.spines[["top","right"]].set_visible(False)
    for j,(key,title) in enumerate((("reference","图像平面点云编码"),("vehicle","车辆三维邻域点云编码"))):
        pred=np.load(out/f"{key}_2411.npy",mmap_mode="r")[i]
        blend=np.rint(.35*rgb+.65*PALETTE[pred]).astype(np.uint8)
        photo(fig.add_subplot(grid[1,j]),blend,title+"  ·  种子 2411",target==1,marks)
    handles=[Patch(facecolor=c/255,label=n) for c,n in zip(PALETTE,CLASSES)]
    handles += [Line2D([],[],marker=s,mfc=c,mec="white",ms=8,ls="",label=n)
                for (s,c),n in zip(MARKERS,("配对低处","配对高处"))]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.055),ncol=6,
               frameon=False,fontsize=9.3,handlelength=1.4,columnspacing=1.6)
    along=chosen["沿路两端高差_米"]*100
    fig.text(.055,.027,f"沿路块长轴，两端地面相差 {along:.1f} 厘米。圆点和三角标出一对距离接近的格，到雷达的斜距分别为 {marks[0,4]:.1f} 和 {marks[1,4]:.1f} 米，高差 {gaps[idx]*100:.1f} 厘米。",fontsize=9,color="#455b50")
    fig.savefig(out/"同一块道路的高低与分割.png",dpi=170,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main(Path(sys.argv[1]))

