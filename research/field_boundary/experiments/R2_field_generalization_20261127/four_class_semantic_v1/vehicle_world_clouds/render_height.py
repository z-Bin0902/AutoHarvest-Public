"""Build the offline 3-D viewer, ENU PLY examples and the measured northern field section."""
import base64
from io import BytesIO
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator
import numpy as np
from PIL import Image

from audit_poses import DS, OUT, RELEASE, read
from count_points import EXAMPLES, ROLES, H, W
from verify_clouds import WORK, INDEX, META, POSES, observations, diagnostics

CUTS=[-.25,0,.25,.5,.75,1.,1.25,1.5,2.]
U_CUTS=[-5,-4.5,-4,-3.5,-3,-2.5,-2,-1,0]
HEX=["#463579","#4855AB","#3B7AC4","#259CBE","#33B9AA","#83CD79","#CADB67","#F1CB59","#EE954F","#CB5C5F"]
RGB=np.array([[int(c[k:k+2],16) for k in (1,3,5)] for c in HEX],dtype=np.uint8)
BG="#F8FAF8"; INK="#192E32"; MUTED="#4B6268"
font_path=subprocess.check_output(["fc-match","-f","%{file}","Noto Sans CJK SC:lang=zh-cn"],text=True).strip()
plt.rcParams.update({"font.family":FontProperties(fname=font_path).get_name(),"axes.unicode_minus":False,
                     "text.color":INK,"axes.labelcolor":MUTED,"xtick.color":MUTED,"ytick.color":MUTED,"font.size":10})
cmap=ListedColormap(HEX)
norm=BoundaryNorm([-.5,*CUTS,3.],len(HEX),clip=True)
PLY_DIR=OUT/"PLY"

def b64(data):
    return base64.b64encode(data).decode("ascii")

def example(role,sid):
    meta=META[sid]; r=INDEX[sid]
    with np.load(OUT/r["path"]) as p:
        body=p["vehicle_xyz"]; enu=p["enu_xyz"]; pose=p["T_enu_vehicle"]
        sources=p["source"]; counts=p["n_per_source"].tolist(); cell=p["cell"]
    origin=POSES["sites"][meta["site"]]["origin"]
    dye=RGB[np.searchsorted(CUTS,enu[:,2].astype(float)-pose[2,3],side="right")]
    dtype=[(k,"<f4") for k in ("x","y","z")]+[(k,"u1") for k in ("red","green","blue","source_id")]+[("cell","<i4")]
    packed=np.empty(len(body),dtype=dtype)
    for k,v in zip(("x","y","z","red","green","blue","source_id","cell"),[*enu.T,*dye.T,sources,cell]):
        packed[k]=v
    path=PLY_DIR/(ROLES[role]+"_ENU.ply")
    header=["ply","format binary_little_endian 1.0","comment WGS84 site ENU metres, x east y north z up",
            "comment site_origin_lat_lon_ellipsoid_height " + " ".join(str(x) for x in origin),
            "comment frame "+sid,"comment RGB encodes local Up minus the vehicle contact centre Up",
            "comment contact_centre_U_m "+str(pose[2,3]),"comment source_id 0 measured 1 single-frame fill 2 historical fill",
            "element vertex "+str(len(body)),"property float x","property float y","property float z",
            "property uchar red","property uchar green","property uchar blue","property uchar source_id","property int cell","end_header"]
    header_bytes=("\n".join(header)+"\n").encode("ascii")
    with path.open("wb") as f:
        f.write(header_bytes); packed.tofile(f)
    reread=np.fromfile(path,dtype=dtype,offset=len(header_bytes))
    np.testing.assert_array_equal(reread,packed)
    with Image.open(RELEASE/"samples"/sid/"image.png") as im:
        im.thumbnail((560,430)); stream=BytesIO(); im.convert("RGB").save(stream,format="JPEG",quality=86)
    return dict(role=role,roleName=ROLES[role],sid=sid,site=meta["site"],origin=origin,pose=pose.tolist(),
                counts=counts,body=b64(body.astype("<f4",copy=False).tobytes()),photo=b64(stream.getvalue()))

def fig_section():
    sid=EXAMPLES["test"]; rec=INDEX[sid]; info=diagnostics()
    body,enu,labels=observations(sid); pose=np.asarray(META[sid]["T_enu_vehicle"])
    ground=pose[:3,3]
    with np.load(OUT/rec["path"]) as p:
        all_body=p["vehicle_xyz"]; all_world=p["enu_xyz"]; cells=p["cell"][:len(body)]
    with Image.open(RELEASE/"samples"/sid/"image.png") as im:
        image=np.asarray(im.resize((832,636),Image.Resampling.LANCZOS).convert("RGB"))
    across=(body[:,0]>=9.5)&(body[:,0]<=10.5)&np.isin(labels,[0,2])
    du=enu[:,2]-ground[2]; cut=info["section"]; diff=info["section_median_up_difference_m"]
    fig=plt.figure(figsize=(13.2,8.65),facecolor=BG)
    fig.text(.052,.951,"北区田面与站立作物的实测高差",size=23,weight="bold")
    fig.text(.052,.906,"同一相机帧　"+sid+"　　高度零点取这一帧的履带接地中心，竖直方向取当地世界坐标的天向。",size=10.6,color=MUTED)
    fig.text(.052,.847,"原图与车前 9.5 至 10.5 米的实测点",size=14.6,weight="bold")
    ax=fig.add_axes([.052,.466,.402,.351])
    ax.imshow(image,extent=(-.5,W-.5,H-.5,-.5),aspect="equal")
    ax.set_anchor("W")
    ax.scatter(cells[across]%W,cells[across]//W,s=3.1,c=du[across],cmap=cmap,norm=norm,linewidths=0)
    ax.set_xlim(-.5,W-.5); ax.set_ylim(H-.5,-.5);ax.set_axis_off()
    fig.text(.511,.847,"补全后近处点云的立体视图",size=14.6,weight="bold")
    ax3=fig.add_axes([.475,.445,.477,.36],projection="3d",proj_type="ortho")
    near=(all_body[:,0]>=3)&(all_body[:,0]<=20)
    d=all_world[near].astype(float)-ground
    ax3.scatter(d[:,0],d[:,1],d[:,2],c=d[:,2],cmap=cmap,norm=norm,s=.7,alpha=1.,linewidths=0,depthshade=False,rasterized=True)
    for getter,values in ((ax3.set_xlim,d[:,0]),(ax3.set_ylim,d[:,1]),(ax3.set_zlim,d[:,2])):
        getter((np.floor(values.min()*2)/2,np.ceil(values.max()*2)/2))
    ranges=np.array([np.ptp(ax3.get_xlim()),np.ptp(ax3.get_ylim()),np.ptp(ax3.get_zlim())])
    ax3.set_box_aspect(ranges,zoom=1.17);ax3.view_init(elev=27,azim=-108)
    ax3.set_xlabel("东向偏移（m）",labelpad=2);ax3.set_ylabel("北向偏移（m）",labelpad=2)
    ax3.set_zlabel("");ax3.zaxis.set_major_locator(MaxNLocator(3));ax3.xaxis.set_major_locator(MaxNLocator(4));ax3.yaxis.set_major_locator(MaxNLocator(3))
    ax3.tick_params(axis="both",labelsize=8,pad=-1);ax3.set_facecolor(BG)
    for a in (ax3.xaxis,ax3.yaxis,ax3.zaxis):
        a.pane.set_facecolor("#EFF4F1");a.pane.set_edgecolor("#CFDAD8")
    fig.text(.535,.456,"车前 3 至 20 米　·　东、北、天三个方向等比例",fontsize=9.5,color=MUTED)
    fig.text(.052,.386,"同一横截面上的实测回波",size=15,weight="bold")
    ax=fig.add_axes([.106,.135,.43,.202]); v=body[across,1];z=du[across]
    ax.scatter(v,z,c=z,cmap=cmap,norm=norm,s=7,alpha=.9,lw=0,zorder=3)
    for cl,label in [(0,"未收割作物"),(2,"已收区")]:
        take=across&(labels==cl); val=float(np.median(du[take]))
        ax.hlines(val,body[take,1].min(),body[take,1].max(),color=INK,lw=1,linestyles="--",zorder=4)
    ax.set_xlabel("车辆横向位置（米，向左为正）");ax.set_ylabel("竖直高差（米）");ax.grid(axis="y",color="#DCE5E0",lw=.8,zorder=0)
    ax.spines[["top","right"]].set_visible(False);ax.spines[["bottom","left"]].set_color("#A7B8B3")
    ax.set_ylim(-.03,1.32);ax.set_facecolor("#FFFFFF")
    fig.text(.591,.374,"两类回波的中位高度相差",size=13.2,color=MUTED)
    fig.text(.589,.298,f"{diff:.2f} 米",size=28,weight="bold",color="#235D59")
    for k,(cl,label) in enumerate([("0","未收割作物"),("2","已收区")]):
        s=cut[cl]["up_relative_to_contact_m"]
        fig.text(.591,.24-k*.054,f"{label}　{s['n']:,} 点　　中位 {s['median']:.2f} 米",size=10.7,weight="bold")
        fig.text(.591,.217-k*.054,f"全范围 {s['min']:.2f} 至 {s['max']:.2f} 米",size=9.5,color=MUTED)
    fig.text(.053,.061,"颜色表示相对履带接地中心的竖直高差（米）",size=9.8,color=MUTED)
    cb=fig.add_axes([.428,.059,.46,.017]); cb.imshow(RGB[None,:,:],extent=(0,10,0,1),aspect="auto",interpolation="nearest")
    cb.set_xticks([1,2,4,6,8,9],["−0.25","0","0.50","1.00","1.50","2.00"]);cb.set_yticks([]);cb.tick_params(axis="x",length=2,pad=1,labelsize=8);cb.spines[:].set_visible(False)
    fig.savefig(OUT/"北区三维点云与实测高差.png",dpi=150,facecolor=BG);plt.close(fig)

def main():
    PLY_DIR.mkdir(exist_ok=True)
    examples=[example(r,EXAMPLES[r]) for r in ("test","validation","train")]
    data=dict(frames=examples,colors=HEX,cuts=CUTS,upCuts=U_CUTS,
              sites={k:v["origin"] for k,v in POSES["sites"].items()})
    template=(OUT/"viewer_template.html").read_text()
    assert template.count("__EMBEDDED_SCENES__")==1
    (OUT/"三维点云查看器.html").write_text(template.replace("__EMBEDDED_SCENES__",json.dumps(data,ensure_ascii=False,separators=(",",":"))),encoding="utf-8")
    fig_section()

if __name__=="__main__":
    main()

