"""Two representative georeferenced high regions with the actual RGB, labels and optical prediction."""
import argparse
import subprocess
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from audit_obstacles import components
from height_features import OUT, PLAN, read, save
from transects import WORK

def paint(im,mask,color):
    out=im.astype(float)/255.
    out[mask]=.58*out[mask]+.42*np.array(color)
    return out

def main(source):
    v=read(OUT/("obstacles_"+source+".json"))
    regions=v["regions"];picked=[]
    for good in (True,False):
        rows=[r for r in regions if r["group"]=="high_seen" and (r["iou"][0]>=.5)==good]
        if not rows:continue
        middle=float(np.median([r["iou"][0] for r in rows]))
        picked.append(min(rows,key=lambda r:(abs(r["iou"][0]-middle),r["sample"],r["component"])))
    if not picked:return
    font=subprocess.check_output(["fc-match","-f","%{file}","Noto Sans CJK SC:lang=zh-cn"],text=True).strip()
    plt.rcParams.update({"font.family":FontProperties(fname=font).get_name(),"axes.unicode_minus":False,"text.color":"#183538"})
    fig=plt.figure(figsize=(13.35,7.55),facecolor="#F8FAF6")
    fig.text(.04,.949,"高回波所在的不可通行区域，相机能画出多少？",size=21,weight="bold")
    reference="实测 IMU 中心" if source=="sensor" else "用户提供的整机最高点"
    fig.text(.04,.904,f"南区当前 RGB　·　点高采用当地估计地面作零点　·　黄色圆点高于 {v['threshold_m']:.2f} 米（{reference}高度参照）",size=11,color="#496362")
    lefts=[.039,.36,.681]
    for x,label in zip(lefts,["相机原图与越过参照的实测点","人工标注的对应区域","纯相机预测的对应区域"]):
        fig.text(x,.848,label,size=13,weight="bold")
    for i,r in enumerate(picked):
        sid=r["sample"]
        with np.load(WORK/(sid+".npz")) as q,np.load(OUT/"rgb_outputs/validation"/(sid+".npz")) as b,np.load(OUT/"features/validation"/(sid+".npz")) as f:
            rgb=q["rgb"][1:-1];y=q["sem"][1:-1];pred=b["camera_mask"][0];cell=f["cell"];height=f["h_m"]
        truth,_=components(y==3);mask=truth==r["component"];c=cell[mask.ravel()[cell]&(height>v["threshold_m"])]
        pp,area=components((y<4)&(pred==3))
        hit=np.bincount(pp[mask],minlength=len(area))
        iou=hit[1:]/np.maximum(1,mask.sum()+area[1:]-hit[1:])
        predicted=np.zeros_like(mask)
        if len(iou) and np.max(iou)>0:predicted=pp==(1+iou.argmax())
        np.testing.assert_allclose(float((mask&predicted).sum()/np.maximum(1,(mask|predicted).sum())),r["iou"][0],atol=1e-12)
        for j,(x,base) in enumerate(zip(lefts,[rgb,paint(rgb,mask,[.12,.73,.62]),paint(rgb,predicted,[.97,.53,.24])])):
            ax=fig.add_axes([x,.493-.373*i,.283,.319])
            ax.imshow(base,interpolation="nearest")
            if j==0:
                ax.scatter(c%416,c//416,c="#FFDC55",edgecolor="#201D15",lw=.55,s=22)
            else:
                if mask.any() and not mask.all():ax.contour(mask.astype(int),levels=[.5],colors=["white"],linewidths=.8,linestyles="solid")
            ax.set_xlim(-.5,415.5);ax.set_ylim(317.5,-.5);ax.set_axis_off()
        fig.text(.041,.466-.373*i,f"{sid}　　越过参照的实测点 {len(c)} 个　　区域 IoU {r['iou'][0]*100:.1f}%",size=10.5,color="#334e50")
    fig.text(.04,.035,"绿色为人工区域，橙色为相机预测，白线为人工边界。按种子 2411 的区域 IoU 是否达到 0.50 分组，各取最接近组内中位数的一块。",size=9,color="#4a625e")
    fig.savefig(OUT/("南区高点与相机区域_"+source+".png"),dpi=150)
    plt.close(fig)
    save(OUT/("visual_"+source+".json"),dict(reference=reference,threshold_m=v["threshold_m"],seed=2411,samples=picked))

if __name__=="__main__":
    q=argparse.ArgumentParser();q.add_argument("source",choices=["sensor","machine"],default="sensor",nargs="?")
    main(q.parse_args().source)

