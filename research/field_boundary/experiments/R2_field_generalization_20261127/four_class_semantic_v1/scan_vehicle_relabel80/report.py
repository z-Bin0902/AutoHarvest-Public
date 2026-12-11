"""Publish the paired, locked whole-frame results and a six-panel northern replay."""
import csv
from datetime import datetime
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from fusion_data import ARMS,run_dir
from paths import HERE as OUT, DS, CLEAN as OLD, SEEDS, read, save as save_json, digest
from study import CAMERA,rows
from deliver import choose_font,overlay,boundary_mask,PALETTE
from paths import NAMES,CLASSES
STATS=["mIoU",*CLASSES]

COLORS={"F":"#a54d1f","M":"#047168"}
VIDEO="北区标注与新旧模型同屏.mp4"
STILL="北区同屏样例.png"
CURVES="三种子整网训练曲线.png"
CHART="北区同种子逐类变化.png"

def learning_curves(new,old):
    fig,axes=plt.subplots(3,3,figsize=(12,8),layout="constrained",sharex=True,sharey="row")
    for j,s in enumerate(SEEDS):
        for a in ARMS:
            for fresh,root,locked in [(False,OLD,old),(True,OUT,new)]:
                hist=read(root/"runs"/a/f"seed_{s}"/"history.json")["epochs"]
                assert [r["epoch"] for r in hist]==list(range(1,81))
                ys=[[r["train_loss"] for r in hist],[r["validation"]["loss"] for r in hist],[r["validation"]["miou"]*100 for r in hist]]
                for i,y in enumerate(ys):
                    axes[i,j].plot(range(1,81),y,color=COLORS[a],ls="-" if fresh else "--",lw=1.35 if fresh else .9,alpha=1 if fresh else .58)
                ep=locked[a,s]["epoch"]
                axes[2,j].plot(ep,ys[2][ep-1],"o" if fresh else "s",color=COLORS[a],mfc="white",ms=4)
        axes[0,j].set_title(f"种子 {s}")
        axes[0,j].set_yscale("log");axes[2,j].set_xlabel("训练轮次")
    for i,title in enumerate(["训练损失（对数刻度）","南区验证损失","南区整图 mIoU (%)"]):
        axes[i,0].set_ylabel(title)
        for ax in axes[i]:
            ax.set_xlim(0,81);ax.set_xticks([1,20,40,60,80]);ax.grid(axis="y",alpha=.18)
    legend=[Line2D([0],[0],color=COLORS[a],ls=ls,label=NAMES[a]+name) for a in ARMS for ls,name in [("-"," 本轮"),("--"," 上轮")]]
    axes[0,0].legend(handles=legend,fontsize=7,frameon=False)
    fig.savefig(OUT/CURVES,dpi=165);plt.close(fig)

def difference_chart(north):
    fig,ax=plt.subplots(figsize=(9,4.8),layout="constrained");x=np.arange(5)
    shape=["o","s","^"]
    for a,dx in (("F",-.17),("M",.17)):
        v=np.asarray(north[a]["pairs"])
        ax.vlines(x+dx,v.min(0),v.max(0),color=COLORS[a],lw=2,alpha=.55)
        for k,row in enumerate(v):
            ax.scatter(x+dx+(k-1)*.028,row,marker=shape[k],s=29,facecolors="white",edgecolors=COLORS[a])
        ax.scatter(x+dx,v.mean(0),marker="_",s=230,color=COLORS[a],label=NAMES[a]+" 均值")
    sym=[Line2D([],[],color="#334844",marker=m,ms=5,linestyle="",mfc="white",label=str(s)) for m,s in zip(shape,SEEDS)]
    h,lab=ax.get_legend_handles_labels()
    ax.legend(handles=h+sym,fontsize=8,frameon=False,ncol=5)
    ax.axhline(0,color="#50605a",lw=.8);ax.grid(axis="y",alpha=.2);ax.set(xticks=x,xticklabels=STATS,
        ylabel="本轮减上轮（百分点）",title="北区 160 帧整图分割 · 同网络、同种子配对")
    ax.margins(y=.20)
    fig.savefig(OUT/CHART,dpi=170);plt.close(fig)

def make_video(new,old,fontpath):
    manifest=rows("test");ids=[r["sample_id"] for r in manifest]
    rgb=np.load(CAMERA/"test_rgb.npy",mmap_mode="r")
    labels=np.load(DS/"camera_history_current_lidar80/targets/test.npy",mmap_mode="r")
    with np.load(OUT/"北区预测_2411.npz") as z:
        assert z["sample_id"].tolist()==ids
        maps={"clean_"+a:z[a].copy() for a in ARMS}
    old_pred=OLD/"北区预测_2411.npz"
    assert old_pred.is_file()
    with np.load(old_pred) as z:
        assert z["sample_id"].tolist()==ids
        for a in ARMS:
            preds=z["clean_"+a].copy()
            cm=sum(np.bincount(4*t[t<4]+v[t<4],minlength=16).reshape(4,4) for t,v in zip(labels,preds))
            ref=next(x for x in read(OLD/"南北整图评分.json")["runs"] if x["role"]=="test" and x["arm"]==a and x["version"]=="clean" and x["seed"]==2411)
            assert cm.tolist()==ref["confusion"]
            maps["old_"+a]=preds
    maps["truth"]=np.array(labels,copy=True)
    for m in maps.values():m[:,[0,-1]]=255
    edges={k:np.stack([boundary_mask(a) for a in m]) for k,m in maps.items()}
    edge_file=OUT/"北区作业边界_2411.npz"
    tmp=edge_file.with_suffix(".part.npz");np.savez_compressed(tmp,sample_id=ids,**edges);tmp.replace(edge_file)
    order=sorted(range(len(ids)),key=lambda i:(manifest[i]["session"],manifest[i]["camera_stamp_ns"]))
    fonts={n:ImageFont.truetype(fontpath,n) for n in [15,17,19,24]}
    keys=["rgb","old_F","old_M","truth","clean_F","clean_M"]
    names=["当前相机原图",f"前融合 · 上轮（第 {old['F',2411]['epoch']} 轮）",f"中融合 · 上轮（第 {old['M',2411]['epoch']} 轮）",
           "人工区域标注",f"前融合 · 本轮（第 {new['F',2411]['epoch']} 轮）",f"中融合 · 本轮（第 {new['M',2411]['epoch']} 轮）"]
    width,height=1296,810
    out=OUT/VIDEO;tmp=out.with_suffix(".part.mp4")
    cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",
         f"{width}x{height}","-r","4","-i","pipe:0","-an","-c:v","libx264","-threads","3","-preset","veryfast",
         "-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for ordinal,idx in enumerate(order,1):
            image=Image.new("RGB",(width,height),"#f7f8f5");draw=ImageDraw.Draw(image)
            draw.text((12,6),"北区整图分割 · 上轮与本轮车体系几何",font=fonts[24],fill="#203b34")
            draw.text((1030,11),f"种子 2411     {ordinal:03d} / 160",font=fonts[19],fill="#243c35")
            for x,name,color in zip([15,170,277,395,556,676],CLASSES+["未标注","作业边界"],[*PALETTE,[47,55,61],[255,255,255]]):
                draw.rectangle((x,51,x+14,65),fill=tuple(int(c) for c in color),outline="#596a61")
                draw.text((x+21,45),name,font=fonts[17],fill="#233a31")
            for pos,(key,title) in enumerate(zip(keys,names)):
                x=12+(pos%3)*428;y=107+(pos//3)*348
                draw.text((x,y-28),title,font=fonts[19],fill="#173c33")
                panel=rgb[idx] if key=="rgb" else overlay(rgb[idx],maps[key][idx],edges[key][idx])
                image.paste(Image.fromarray(panel[1:-1]),(x,y))
            draw.text((12,778),ids[idx],font=fonts[15],fill="#334a40")
            draw.text((750,778),f"相机采样时刻 {manifest[idx]['camera_stamp_ns']} ns",font=fonts[15],fill="#334a40")
            if ordinal==80:image.save(OUT/STILL)
            proc.stdin.write(image.tobytes())
    finally:
        proc.stdin.close();rc=proc.wait()
    if rc:raise RuntimeError(f"ffmpeg exit {rc}")
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0","-show_entries",
        "stream=width,height,codec_name,nb_read_frames,avg_frame_rate,duration","-of","json",str(tmp)]))["streams"][0]
    assert (stream["width"],stream["height"],stream["codec_name"],int(stream["nb_read_frames"]),stream["avg_frame_rate"])==(1296,810,"h264",160,"4/1")
    assert abs(float(stream["duration"])-40)<.01
    tmp.replace(out)
    save_json(OUT/"视频核验.json",dict(seed=2411,order=[ids[i] for i in order],ffprobe=stream,video_sha256=digest(out),previous_predictions_sha256=digest(old_pred),
                                  boundary_sha256=digest(edge_file),still=ids[order[79]],boundary_bits={"1":"未收割与已收","2":"作物或已收与道路","4":"作物或已收与不可通行"}))

def table(headers,rows):
    def tr(tag,values):
        return "<tr>"+"".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)+"</tr>"
    return "<div class='scroll'><table><thead>"+tr("th",headers)+"</thead><tbody>"+"".join(tr("td",r) for r in rows)+"</tbody></table></div>"

def main():
    from config import write_csv
    font=choose_font();summary=read(OUT/"配对变化.json")["regions"]; north=summary["test"]
    old={(r["arm"],r["seed"]):r for r in read(OLD/"评测权重锁定.json")["models"]}
    new={(r["arm"],r["seed"]):r for r in read(OUT/"评测权重锁定.json")["models"]}
    learning_curves(new,old);difference_chart(north);make_video(new,old,font)
    src=read(OUT/"几何输入核验.json"); labels=read(OUT/"返标核验.json")
    header=["方法",*STATS];mainrows=[];diffrows=[];head2head=[]
    for a in ARMS:
        data=north[a]
        for key,mark in (("previous","上轮"),("current","本轮")):
            mainrows.append([NAMES[a]+" · "+mark,*[f"{n:.2f}" for n in data[key]]])
        for seed,delta in zip(SEEDS,data["pairs"]):
            diffrows.append([NAMES[a],str(seed),*[f"{v:+.2f}" for v in delta]])
        diffrows.append([NAMES[a],"均值",*[f"{v:+.2f}" for v in data["paired_mean"]]])
    for role,title in (("validation","南区验证"),("test","北区测试")):
        vals=summary[role]["middle_minus_front"]
        for seed,row in zip(SEEDS,vals["pairs"]):
            head2head.append(dict(zip(["区域","种子",*STATS],[title,seed,*row])))
    write_csv(OUT/"中融合减前融合.csv",list(head2head[0]),head2head)
    near=[]
    for role,title in (("train","训练"),("validation","南区验证"),("test","北区测试")):
        g=src["splits"][role];v=g["totals"]
        near.append([title,g["frames"],*[f"{v[k]:,}" for k in ("measured","scan_neighbors","multi_line_height","roughness_valid","local_filled","history_filled")],
                     g["motion"].get("static_R2",0)])
    nearhead=["划分","图像数","实测位置","有同线邻点","有效多线高度","有效粗糙度","当前帧新增","历史新增","静态外参帧"]
    previous_scores=read(OLD/"南北整图评分.json")["runs"]
    this_scores=read(OUT/"南北整图评分.json")["runs"]
    road=[]
    for a in ARMS:
        before=[r for r in previous_scores if r["version"]=="clean" and r["role"]=="test" and r["arm"]==a]
        after=[r for r in this_scores if r["role"]=="test" and r["arm"]==a]
        assert len(before)==len(after)==3
        cm0=np.stack([np.asarray(r["confusion"]) for r in before])
        cm1=np.stack([np.asarray(r["confusion"]) for r in after])
        for k in (0,2,3):
            counts=[cm0[:,1,k].mean(),cm1[:,1,k].mean(),cm0[:,k,1].mean(),cm1[:,k,1].mean()]
            road.append([NAMES[a],CLASSES[k],*[f"{x:,.0f}" for x in counts]])
    roadhead=["方法","另一类别","道路错到该类 · 上轮","本轮","该类错到道路 · 上轮","本轮"]
    scope="比较上轮 1,334 张和本轮 1,361 张时，返标数据与几何输入共同改变，逐类差值是整套改动的合计效应。两种本轮网络共用同一输入、监督及选模规则，南区和北区沿用既有作业区。"
    protocol="27 张人工返标按原图哈希、录包和曝光时刻核对，未标和跨类重叠处取 255，原训练掩膜保留已核出的时序争议。两种网络各用三个种子完整训练 80 轮，每轮 171 批、1,361 张图，末批 1 张。按南区 370 张整图 mIoU 最高的一轮选权重，并列取最早，锁定六份权重后评分北区 160 张。"
    geom="当前实测点以履带接地中心为原点，轴向为前、左、上。同帧同 scan_id、同回波类型内只连接连续且唯一的 scan_idx。保留两侧斜距、高度与反射率变化，并标记断层。三维邻域在 1 米内最多取 32 个点，依据距离变化和投影断层截断，计算离地高度均值和标准差、去坡粗糙度、反射率和支持点数。无连续导航的帧使用静态外参并显式标记。离地高度依赖估计的局部地面。"
    depth="光轴深度 10 米以内的缺测位置，当前帧仅接受 3 像素内至少两点支持、深度极差不超过 0.5 米且无断层的估值。历史仅在原邻域留空处采用，要求至少两次过往扫描一致、运动补偿、时刻和接收顺序合规，并经同一前帧 RGB 光流明确支持。实测、当前补深度、历史补深度分别标记，补值位置只提供深度及支持信息。全部 1,361 张训练图都有当前帧近距补值。南区唯一没有补值的一帧有 6,403 个实测位置，最近光轴深度为 13.05 米，超过本次 10 米范围。原有光度增强用于训练。两种方法均有 3,411,925 个可训练参数，其中雷达分支各 50,176 个。中融合第二层宽度按新增通道数从 28 增至 224，前融合首层直接读入 32 通道。"
    diff=north["middle_minus_front"]["mean"]
    conclusion="；".join(NAMES[a]+"的四类 IoU 平均变化依次为 "+ "、".join(f"{v:+.2f}" for v in north[a]["paired_mean"][1:])+" 个百分点" for a in ARMS).replace("；","。")+"。"
    alltext="本轮中融合减前融合的北区整图 mIoU 为 "+f"{diff[0]:+.2f}"+" 个百分点。北区来自两个录包，更换地形、采收状态或安装条件后的表现仍需独立作业区验证。"
    def mdtable(h,rows):
        return "\n".join(["| "+" | ".join(h)+" |","|"+"|".join(["---"]*len(h))+"|"]+["| "+" | ".join(map(str,r))+" |" for r in rows])
    tex=[r"\begin{tabular}{lrrrrr}",r"\toprule", " & ".join(header)+r" \\",r"\midrule"]
    for row in mainrows:tex.append(" & ".join(row)+r" \\")
    tex.extend([r"\bottomrule",r"\end{tabular}"])
    (OUT/"北区三线表.tex").write_text("\n".join(tex)+"\n",encoding="utf8")
    md=["# 返标与车体系点云特征的整网配对实验", "",protocol,"",geom,"",depth,"",mdtable(nearhead,near),"",
        "## 北区四类 IoU 与整图 mIoU","",mdtable(header,mainrows),"",scope,"","## 北区道路的错分去向与来源","","每项为三个种子在同一北区测试集上的平均像素数，四舍五入至整数。","",mdtable(roadhead,road),"",
        "## 同种子变化（百分点）","",mdtable(["方法","种子",*STATS],diffrows),"",
        "[逐批逐轮记录](实时记录/训练实况.html) · [入网张量核验](训练输入核验.json) · [27 张返标复核](返标复核.html) · [可旋转的车辆与世界点云](三维点云查看器.html) · [分割视频](北区标注与新旧模型同屏.mp4) · [同种子融合位置差值](中融合减前融合.csv)","",
        "## 复现顺序","","Jetson 加载 AutoHar 环境后，依次运行 `prepare_labels.py`、`camera_add.py`、`build_geometry.py`、`run_all.py`。完整逐批与逐轮记录在各个种子目录中。","","## 总结","",conclusion+" "+alltext]
    (OUT/"实验说明.md").write_text("\n".join(md)+"\n",encoding="utf8")
    style="body{max-width:1080px;margin:2em auto;padding:0 1em;font:16px/1.65 system-ui,sans-serif;color:#1f3834}table{border-collapse:collapse;border-block:2px solid #27423c}thead{border-bottom:1px solid #526660}th,td{padding:5px 10px;text-align:right}td:first-child{text-align:left}.scroll{overflow:auto}img,video{max-width:100%}a{color:#116a6b}"
    html="<meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>返标与车体系点云融合</title><style>"+style+"</style><main><h1>返标与车体系点云融合</h1><p>"+protocol+"</p><h2>北区整图分割（%）</h2>"+table(header,mainrows)+"<p>"+conclusion+" "+alltext+"</p><p>"+scope+"</p>"
    html+="<h2>同种子变化（百分点）</h2>"+table(["方法","种子",*STATS],diffrows)+f'<img src="{CHART}" alt="三种子的逐类变化"><h2>80 轮整网训练</h2><img src="{CURVES}" alt="训练与验证曲线">'
    html+=f'<h2>北区分割与四类区域导出的作业边界</h2><video controls preload="metadata" poster="{STILL}" src="{VIDEO}"></video>'
    html+="<h2>道路的错分去向与来源</h2><p>北区 160 张，取三个种子的平均像素数。</p>"+table(roadhead,road)
    html+="<h2>几何与补深度</h2><p>"+geom+"</p><p>"+depth+"</p>"+table(nearhead,near)+"<img src='返标实帧几何输入.png' alt='实际入网通道'>"
    for name,p in [("训练实况","实时记录/训练实况.html"),("逐帧实测与补深度位置","逐帧实测与补深度位置.csv"),("各划分输入的最小值、分位数和最大值","实测与补深度范围.json"),("车辆及世界系三维点云","三维点云查看器.html"),("三维点云逐帧清单","三维点云逐帧清单.jsonl"),("返标图册","返标复核.html"),("同种子四类指标","同种子逐类变化.csv"),("融合位置差值","中融合减前融合.csv"),("论文三线表","北区三线表.tex"),("锁定权重","评测权重锁定.json")]:
        html+=f'<p><a href="{p}">{name}</a></p>'
    html+="</main>";(OUT/"车体系几何与返标配对报告.html").write_text(html,encoding="utf8")
    paper=DS.parents[2]; rel=OUT.relative_to(paper)
    handoff=paper/"项目交接.md";text=handoff.read_text()
    marker="## 人工返标与车体系点云特征的整网配对"
    assert marker in text
    start=text.index(marker);end=text.index("\n## ",start+len(marker))
    note=f"本轮已完成 6 次整网训练、共 82,080 次有效更新。北区三个种子的平均整图 mIoU 为前融合 {north['F']['current'][0]:.2f}%（相对上轮 {north['F']['paired_mean'][0]:+.2f} 个百分点），中融合 {north['M']['current'][0]:.2f}%（{north['M']['paired_mean'][0]:+.2f} 个百分点）。"+conclusion+alltext+f"[结果、曲线与视频]({rel}/车体系几何与返标配对报告.html) · [逐种子四类差值]({rel}/同种子逐类变化.csv)"
    if "82,080 次有效更新" not in text[start:end]:
        revised=text[:end]+"\n"+note+"\n"+text[end:]
        assert handoff.read_text()==text
        handoff.write_text(revised,encoding="utf8")
    idx=paper/"experiments/实验索引.html";text=idx.read_text()
    marker="2026 年 12 月 8 日人工返标与车体系点云特征</h2>"
    start=text.index(marker);end=text.index("</p>",start)
    if "车体系几何与返标配对报告.html" not in text[start:end]:
        href=OUT.relative_to(idx.parent)/"车体系几何与返标配对报告.html"
        idx.write_text(text[:end]+f' · <a href="{href}">北区四类结果与视频</a>'+text[end:],encoding="utf8")
    outputs=["车体系几何与返标配对报告.html","实验说明.md","南北整图评分.json","配对变化.json","训练输入核验.json","参数配平核验.json","北区三线表.tex",
        "同种子逐类变化.csv","中融合减前融合.csv","评测权重锁定.json","视频核验.json","北区预测_2411.npz","北区作业边界_2411.npz","逐帧实测与补深度位置.csv","实测与补深度范围.json","三维点云核验.json","三维点云查看器.html",CURVES,CHART,VIDEO,STILL,"返标实帧几何输入.png"]
    save_json(OUT/"交付核验.json",dict(total_updates=82080,total_epochs=480,seeds=SEEDS,
         source_rows=labels["train"],north=160,south=370,video_frames=160,results={n:digest(OUT/n) for n in outputs}))
if __name__=="__main__":main()

