"""Plot observed northern class distributions and every southern paired frame."""
import subprocess
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from height_features import DS, INDEX, OUT, WORLD, read, save
from transects import NORTH, WORK

FONT=subprocess.check_output(["fc-match","-f","%{file}","Noto Sans CJK SC:lang=zh-cn"],text=True).strip()
plt.rcParams.update({"font.family":FontProperties(fname=FONT).get_name(),"axes.unicode_minus":False,"font.size":11,
                     "axes.labelcolor":"#405852","xtick.color":"#43594F","ytick.color":"#43594F","text.color":"#17352C"})
BG="#FAFBF7"; INK="#163B30"; MUTED="#4E655E"; CROP="#B77B0F"; HARV="#197855"
COL={0:CROP,2:HARV}
NAMES={0:"未收割作物",2:"已收区"}

def style(ax):
    ax.set_facecolor("white")
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#B7C7BB")
    ax.grid(axis="y",color="#DDE7DD",linewidth=.8,zorder=0)

def north_plot(report):
    rec=next(r for r in INDEX if r["sample_id"]==NORTH)
    with np.load(WORLD/rec["path"]) as q, np.load(WORK/(NORTH+".npz")) as w:
        n=rec["counts"][0];c=q["cell"][:n]
        h=q["enu_xyz"][:n,2].astype(float)-q["T_enu_vehicle"][2,3]
        x=q["vehicle_xyz"][:n,0];labels=w["sem"][1:-1].ravel()[c];rgb=w["rgb"][1:-1]
    fig=plt.figure(figsize=(13.7,6.8),facecolor=BG)
    fig.text(.045,.929,"北区同一横截面，两类回波有多高？",fontsize=23,weight="bold",color=INK)
    fig.text(.046,.868,"车前 9.5–10.5 米　·　点高沿当地竖直方向测量，以本帧履带接地点为零",fontsize=12,color=MUTED)
    photo=fig.add_axes([.045,.218,.36,.533]);photo.imshow(rgb);photo.set_axis_off();photo.set_anchor("W")
    photo.set_title("原图与两类实测点",loc="left",fontsize=14,pad=8)
    ax=fig.add_axes([.495,.255,.459,.474]);style(ax)
    ax.set_title("各高度区间占本类实测点的比例",loc="left",fontsize=14,pad=13)
    bins=np.arange(0,1.32,.04)
    quant={}
    for k in (0,2):
        sel=(labels==k)&(x>=9.5)&(x<=10.5)
        vals=h[sel];s=report["north"][str(k)]
        np.testing.assert_allclose([len(vals),vals.mean(),vals.var(),vals.min(),vals.max()],[s["n"],s["mean"],s["var"],s["min"],s["max"]],rtol=0,atol=1.e-12)
        assert bins[0]<=vals.min() and bins[-1]>=vals.max()
        heights,_=np.histogram(vals,bins);height=heights*100./len(vals)
        ax.stairs(height,bins,fill=True,color=COL[k],alpha=.32,zorder=2)
        ax.stairs(height,bins,color=COL[k],lw=1.85,zorder=3)
        ax.axvline(s["mean"],ls="--",lw=1.65,color=COL[k],zorder=4)
        photo.scatter(c[sel]%416,c[sel]//416,s=6.2,color=COL[k],edgecolors="#fffcec",linewidths=.16)
        quant[str(k)]=dict(n=len(vals),counts=heights.tolist(),bins=bins.tolist())
    ax.set_xlabel("相对履带接地点的竖直高度（米）");ax.set_ylabel("类内比例（%）")
    ax.set_xlim(.04,1.24);ax.set_ylim(bottom=0);ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
    ax.legend(handles=[Line2D([],[],color=CROP,lw=3,label="未收割作物"),Line2D([],[],color=HARV,lw=3,label="已收区"),
                       Line2D([],[],color="#42574A",ls="--",label="该类均值")],loc="upper left",frameon=False,fontsize=9.5)
    for y,k in [(.135,0),(.085,2)]:
        s=report["north"][str(k)]
        fig.text(.048,y,NAMES[k],color=COL[k],fontsize=12,weight="bold")
        fig.text(.185,y,f'{s["n"]:,} 点      均值 {s["mean"]:.3f} 米      方差 {s["var"]:.5f} 平方米      范围 {s["min"]:.3f}–{s["max"]:.3f} 米',fontsize=11)
    fig.text(.047,.027,"当前实测回波，每个工作像素取最近点。直方图每档 0.04 米。两类分别归一化。",color=MUTED,fontsize=9.5)
    fig.savefig(OUT/"北区同帧高度均值与方差.png",dpi=150);plt.close(fig)
    return quant

def south_plot(report):
    import json
    manifest={r["sample_id"]:r for r in map(json.loads,(DS/"validation.jsonl").read_text().splitlines())}
    rows=sorted(report["records"],key=lambda r:manifest[r["sample"]]["camera_stamp_ns"])
    assert len(rows)==90
    sessions=[r["session"] for r in rows]
    breaks=[i for i in range(1,len(rows)) if sessions[i]!=sessions[i-1]]
    fig=plt.figure(figsize=(13.7,8.3),facecolor=BG)
    fig.text(.052,.937,"南区 90 帧，同一距离上的成对比较",fontsize=23,weight="bold",color=INK)
    fig.text(.052,.887,"每个点是一帧。差值取未收割作物减已收区，正值表示未收割作物更高或更分散。",fontsize=12,color=MUTED)
    x=np.arange(1,len(rows)+1)
    results={}
    for key,top,hdr,unit in [("mean_diff",.555,"平均高度差","米"),("var_diff",.166,"高度方差差","平方米")]:
        v=np.array([r[key] for r in rows])
        measure="mean" if key=="mean_diff" else "var"
        np.testing.assert_allclose(v,[r["classes"]["0"][measure]-r["classes"]["2"][measure] for r in rows],atol=1e-12,rtol=0)
        pos=int((v>0).sum());neg=int((v<0).sum())
        assert pos==report["south"][key]["positive"] and neg==report["south"][key]["negative"]
        fig.text(.064,top+.243,hdr,fontsize=15,weight="bold",color=INK)
        fig.text(.275,top+.244,f"未收割作物较大  {pos} 帧",fontsize=11.7,color=CROP,weight="bold")
        fig.text(.511,top+.244,f"已收区较大  {neg} 帧",fontsize=11.7,color=HARV,weight="bold")
        fig.text(.718,top+.245,f"全范围  {v.min():+.3f} 至 {v.max():+.3f} {unit}",fontsize=9.6,color=MUTED)
        ax=fig.add_axes([.116,top,.842,.215]);style(ax)
        colors=np.where(v>0,CROP,HARV)
        ax.vlines(x,0,v,color=colors,linewidth=1.2,alpha=.65,zorder=2)
        ax.scatter(x,v,s=19,c=colors,linewidths=0,zorder=3)
        ax.axhline(0,color="#2C4540",linewidth=1,zorder=2)
        for b in breaks:ax.axvline(b+.5,color="#73877B",linestyle=":",linewidth=1)
        ax.set_xlim(0,91);span=np.ptp(v);ax.set_ylim(min(v.min()-.09*span,0),v.max()+.10*span)
        ax.set_ylabel(unit);ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
        if key=="var_diff":
            ax.set_xticks([1,15,30,45,60,75,90]);ax.set_xlabel("帧序号，按采集时刻排列")
        else: ax.set_xticks([])
        results[key]=dict(n=len(v),positive=pos,negative=neg,minimum=float(min(v)),maximum=float(max(v)))
    assert breaks==[75]
    fig.text(.052,.032,"两段录包贡献 75 帧和 15 帧，虚线分隔录包。370 个南区验证帧中，上述 90 帧在车前 9.5–10.5 米内两类各有至少 20 个实测点，并具有有效世界位姿。",color=MUTED,fontsize=9.5)
    fig.savefig(OUT/"南区90帧高度配对对比.png",dpi=150);plt.close(fig)
    return results

if __name__=="__main__":
    report=read(OUT/"transects.json")
    save(OUT/"高度对比图核验.json",dict(north=north_plot(report),south=south_plot(report)))

