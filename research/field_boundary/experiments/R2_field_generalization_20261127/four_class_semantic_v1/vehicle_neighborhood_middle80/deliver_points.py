"""Publish the paired class scores, training curves, and north replay with derived boundaries."""
import json
from html import escape
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common3d import HERE, BASE, CLASSES, H, W, SEEDS, digest, read, run_dir, save
from point_data import PointFrames  # installs the reference model's module search paths
from study import CAMERA, rows
from deliver import choose_font, overlay, PALETTE, boundary_mask

METRICS=["mIoU",*CLASSES]
CURVE="三种子整网训练曲线.png"
VIDEO="北区标注与两版中融合同屏.mp4"
STILL="北区同屏样例.png"
EDGE="北区作业边界_2411.npz"
REPORT="北区配对报告.html"

def write_text(path,content):
    temp=path.with_suffix(path.suffix+".part")
    temp.write_text(content,encoding="utf8")
    temp.replace(path)

def curves(lock):
    fig,axes=plt.subplots(3,3,figsize=(12,8),layout="constrained",sharex=True,sharey="row")
    for j,seed in enumerate(SEEDS):
        ref=BASE/"runs"/"M"/f"seed_{seed}"
        for root,name,color,ls,ep in ((ref,"投影二维编码","#93603d","--",lock[seed]["reference_epoch"]),
                (run_dir("M",seed),"车辆三维邻域编码","#14695c","-",lock[seed]["epoch"])):
            history=read(root/"history.json")["epochs"]
            assert [r["epoch"] for r in history]==list(range(1,81))
            lines=([r["train_loss"] for r in history],[r["validation"]["loss"] for r in history],
                   [100*r["validation"]["miou"] for r in history])
            for ax,values in zip(axes[:,j],lines):
                ax.plot(range(1,81),values,color=color,linestyle=ls,linewidth=1.35,label=name)
            axes[2,j].plot(ep,lines[2][ep-1],marker="o",color=color,ms=5,mfc="white")
        axes[0,j].set_title(f"种子 {seed}")
        axes[0,j].set_yscale("log")
        axes[2,j].set_xlabel("训练轮次")
    for col,label in zip(axes,["训练损失（对数刻度）","南区验证损失","南区整图 mIoU（%）"]):
        col[0].set_ylabel(label)
        for ax in col:
            ax.set_xlim(1,80);ax.set_xticks([1,20,40,60,80]);ax.grid(axis="y",alpha=.2)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.savefig(HERE/CURVE,dpi=165,facecolor="white");plt.close(fig)

def video(lock,font):
    manifest=rows("test")
    ids=[r["sample_id"] for r in manifest]
    rgb=np.load(CAMERA/"test_rgb.npy",mmap_mode="r")
    truth=np.load(BASE.parent/"camera_history_current_lidar80/targets/test.npy")
    with np.load(HERE/"北区预测_2411.npz",allow_pickle=False) as f:
        assert f["sample_id"].tolist()==ids and len(ids)==160
        maps={"truth":truth,"reference":f["reference"],"vehicle":f["vehicle"]}
    for m in maps.values():
        assert m.shape==(160,H,W)
        m[:,[0,-1]]=255
    edges={key:np.stack([boundary_mask(arr) for arr in maps[key]]) for key in maps}
    temp=HERE/"边界.part.npz"
    np.savez_compressed(temp,sample_id=ids,**edges);temp.replace(HERE/EDGE)
    order=sorted(range(len(ids)),key=lambda i:(manifest[i]["session"],manifest[i]["camera_stamp_ns"]))
    fonts={s:ImageFont.truetype(font,s) for s in (15,17,19,23)}
    labels=["当前相机原图","人工区域标注",f'原中融合 · 投影二维编码（第 {lock[2411]["reference_epoch"]} 轮）',
            f'新中融合 · 车辆三维邻域编码（第 {lock[2411]["epoch"]} 轮）']
    width,height=896,828
    target=HERE/VIDEO;tmp=target.with_suffix(".part.mp4")
    proc=subprocess.Popen(["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
        "-s",f"{width}x{height}","-r","4","-i","pipe:0","-an","-c:v","libx264","-threads","3",
        "-preset","veryfast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE)
    try:
        for number,idx in enumerate(order,1):
            image=Image.new("RGB",(width,height),"#f7f9f6")
            d=ImageDraw.Draw(image)
            d.text((14,8),"北区四类分割与作业边界",font=fonts[23],fill="#143c32")
            d.text((655,11),f"种子 2411     {number:03d} / 160",font=fonts[17],fill="#234038")
            for x,term,color in zip((14,166,264,383,551,661),[*CLASSES,"未标注","作业边界"],[*PALETTE,[47,55,61],[255,255,255]]):
                d.rectangle((x,51,x+14,65),fill=tuple(map(int,color)),outline="#556962")
                d.text((x+18,46),term,font=fonts[17],fill="#233c36")
            panels=[rgb[idx],*[overlay(rgb[idx],maps[k][idx],edges[k][idx]) for k in ("truth","reference","vehicle")]]
            for j,(title,tile) in enumerate(zip(labels,panels)):
                x=15+444*(j%2);y=111+350*(j//2)
                d.text((x,y-26),title,font=fonts[17],fill="#173e34")
                image.paste(Image.fromarray(tile[1:-1]),(x,y))
            d.text((15,791),ids[idx]+"     "+str(manifest[idx]["camera_stamp_ns"])+" ns",font=fonts[15],fill="#3e554d")
            if number==80:image.save(HERE/STILL)
            proc.stdin.write(image.tobytes())
    finally:
        proc.stdin.close();code=proc.wait()
    if code:raise RuntimeError(f"ffmpeg exit {code}")
    stream=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,codec_name,nb_read_frames,avg_frame_rate,duration","-of","json",str(tmp)]))["streams"][0]
    assert (stream["width"],stream["height"],stream["codec_name"],int(stream["nb_read_frames"]),stream["avg_frame_rate"])==(width,height,"h264",160,"4/1")
    assert abs(float(stream["duration"])-40)<.01
    tmp.replace(target)
    save(HERE/"视频核验.json",dict(seed=2411,ffprobe=stream,order=[ids[i] for i in order],video_sha256=digest(target),boundary_sha256=digest(HERE/EDGE),
        boundary_bits={"1":"未收割与已收","2":"两类作物区域与道路","4":"两类作物区域与不可通行"},still=ids[order[79]]))

def html_table(headers,data):
    def row(values,el):return "<tr>"+"".join(f"<{el}>{escape(str(x))}</{el}>" for x in values)+"</tr>"
    return "<div class='scroll'><table><thead>"+row(headers,"th")+"</thead><tbody>"+"".join(row(r,"td") for r in data)+"</tbody></table></div>"

def md_table(headers,data):
    return "\n".join(["| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|",
                      *["| "+" | ".join(map(str,row))+" |" for row in data]])

def document(lock):
    all_results=read(HERE/"同种子配对结果.json")["regions"]
    north=all_results["test"];south=all_results["validation"]
    labels=["编码器",*METRICS]
    table=[[name,*[f"{v:.2f}" for v in north[k]]] for k,name in (("reference","原中融合 · 投影二维编码"),("vehicle","新中融合 · 车辆三维邻域编码"))]
    table.append(["三种子均值变化（百分点）",*[f"{v:+.2f}" for v in north["paired_mean"]]])
    pairs=[[s,*[f"{v:+.2f}" for v in a]] for s,a in zip(SEEDS,north["pairs"])]
    paired_header=["种子",*METRICS]
    selection=[[s,lock[s]["reference_epoch"],lock[s]["epoch"],f'{100*lock[s]["south_miou"]:.2f}'] for s in SEEDS]
    select_header=["种子","原编码器锁定轮次","新编码器锁定轮次","新编码器南区 mIoU（%）"]
    changes="、".join(f"{c} {v:+.2f}" for c,v in zip(CLASSES,north["paired_mean"][1:]))
    result=f'北区整图 mIoU 由 {north["reference"][0]:.2f}% 变为 {north["vehicle"][0]:.2f}%，同种子平均变化 {north["paired_mean"][0]:+.2f} 个百分点。四类 IoU 平均变化为{changes} 个百分点。'
    consistency="。".join(f'{c}在三个种子中有 {sum(p[i+1]>0 for p in north["pairs"])} 个上升、{sum(p[i+1]<0 for p in north["pairs"])} 个下降' for i,c in enumerate(CLASSES))+"。"
    protocol="训练 1,361 帧、南区验证 370 帧、北区测试 160 帧。三个种子各 80 轮，每轮 171 次有效参数更新。原中融合和新中融合共用相机帧、前帧教师概率、人工标注与忽略像素、样本顺序、光度增强、损失、优化器及学习率。两者整网均有 3,411,925 个可训练参数，其中点云分支 50,176 个。每轮以南区整图四类 mIoU 选择权重，并列取较早轮。三份权重锁定后重新推理两种模型。"
    method="车辆坐标原点为履带接地中心，轴向为前、左、上。每个真实可见中心回波保留原扫描线与几何线索，在 1 米内最近 32 个候选真回波中按斜距、扫描断层筛选。整片邻域给出相对中心的最低和最高高差、P90−P10 高差、标准差和有效坡度。另以至多 8 个不同实测邻点的相对三维位置、反射强度与斜距变化、去坡高差和扫描线关系进行学习。先以邻点均值和最大值聚合，再将每个实测点的 32 维学习特征投影。实测、同帧补深度与历史补深度统一使用光轴深度除以 50，保留各自的来源及支持信息。"
    proof=read(HERE/"入网与等价核验.json")
    geometry=f'训练集共 {proof["roles"]["train"]["points"]:,} 个实测中心与 {proof["roles"]["train"]["true_edges"]:,} 条参与学习的邻接边。每个训练与验证帧均抽取实际邻域，统一升高 3 米后复核局部高差特征。平面合成核查中，带坡度平面的 P90−P10 高差为 {proof["synthetic_surface"]["slope_height_p90_p10_m"]:.3f} 米，去坡后的边高差绝对最大值为 {proof["synthetic_surface"]["planar_detrended_max_m"]:.3f} 米。'
    scope=f'南区整图 mIoU 的三种子均值为 {south["reference"][0]:.2f}% 和 {south["vehicle"][0]:.2f}%。北区取自此前使用过的两段录包。结果衡量更换整套点云编码器及统一深度尺度的合计变化，单项贡献和独立新地块的表现仍待验证。'
    if not (HERE/"南区区域高差核验.json").exists():
        from height_review import main as review_heights
        review_heights()
    heights=read(HERE/"南区区域高差核验.json")
    height_head=["中心点人工标注","有效中心数","最小","P5","中位数","P95","最大"]
    height_rows=[]
    for name in CLASSES:
        item=heights["分类与距离范围"][name]["全部"]
        spread=item["厘米"]["邻域P90减P10"]
        height_rows.append([name,f'{item["点数"]:,}',*[f"{spread[k]:.2f}" for k in height_head[2:]]])
    height_note="南区验证集每个实测中心点先计算自己 1 米邻域内的 P90−P10 高差，再按中心点的人工类别统计，单位为厘米。极值和分位数描述不同位置的地表起伏。"
    links=[("实时记录/训练实况.html","逐批逐轮训练记录"),("同种子逐类变化.csv","南北区逐种子四类差值"),("北区三线表.tex","论文三线表"),
           ("南区区域高差核验.json","四类局部高差及分距离范围"),
           ("入网与等价核验.json","真实输入与等价核验"),("评测权重锁定.json","南区锁定权重"),("整图评分.json","四类原始混淆矩阵"),
           (EDGE,"四类区域导出的作业边界"),("实验协议.json","配对实验协议")]
    md=["# 三维邻域点云编码器的中融合配对实验","",protocol,"",method,"",geometry,"","## 实测局部高差","",height_note,"",md_table(height_head,height_rows),"","## 南区选模","",md_table(select_header,selection),
        "","## 北区四类分割","","百分数为三个种子的算术平均。变化为新编码器减原编码器。","",md_table(labels,table),"",md_table(paired_header,pairs),
        "",consistency,"",scope,""," · ".join(f"[{label}]({path})" for path,label in links),"",f"[训练曲线]({CURVE}) · [北区同屏视频]({VIDEO})",
        "","## 总结","",result]
    write_text(HERE/"实验说明.md","\n".join(md)+"\n")
    header=["编码器",*METRICS]
    slash=chr(92)
    tex=[slash+"begin{tabular}{lrrrrr}",slash+"toprule"," & ".join(header)+" "+slash*2,slash+"midrule",
         *[" & ".join(map(str,r))+" "+slash*2 for r in table],slash+"bottomrule",slash+"end{tabular}"]
    write_text(HERE/"北区三线表.tex","\n".join(tex)+"\n")
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>车辆三维邻域中融合配对结果</title><style>body{max-width:1080px;margin:32px auto;padding:0 20px;font:16px/1.65 system-ui,sans-serif;color:#233c35}h1{font-size:28px}h2{font-size:21px;margin-top:28px}.scroll{overflow:auto}table{border-collapse:collapse;border-block:2px solid #31584b;width:100%}thead{border-bottom:1px solid #64786e}th,td{text-align:right;white-space:nowrap;padding:6px 10px}th:first-child,td:first-child{text-align:left}img,video{max-width:100%}a{color:#18645b}</style><main><h1>车辆三维邻域中融合配对结果</h1>"""
    html+="<p>"+escape(result)+"</p><h2>北区测试</h2>"+html_table(labels,table)+"<h2>同种子变化（百分点）</h2>"+html_table(paired_header,pairs)
    html+="<p>"+escape(consistency)+"</p><h2>南区锁定权重</h2>"+html_table(select_header,selection)+f'<img src="{CURVE}" alt="三个种子的逐轮训练损失、南区损失和整图 mIoU">'
    html+=f'<h2>北区原图、人工标注与两版中融合</h2><video controls preload="metadata" poster="{STILL}" src="{VIDEO}"></video>'
    html+="<h2>点云与配对条件</h2>"+"".join("<p>"+escape(t)+"</p>" for t in (method,geometry,protocol,scope))
    html+="<h2>实测局部高差</h2><p>"+escape(height_note)+"</p>"+html_table(height_head,height_rows)
    html+="<p>"+" · ".join(f'<a href="{path}">{label}</a>' for path,label in links)+"</p></main></html>"
    write_text(HERE/REPORT,html)
    return result

def update_index(result):
    paper=HERE.parents[3];relative=HERE.relative_to(paper)
    anchor="## 人工返标与车体系点云特征的整网配对"
    heading="## 车辆三维邻域点云编码器的中融合整网重训"
    handoff=paper/"项目交接.md";old=handoff.read_text()
    if heading not in old:
        assert anchor in old
        note=f"{heading}\n\n在同一批 1,361 张训练数据上仅替换中融合点云编码器，在车辆坐标系先聚合实测三维邻域和区域相对高差，再投影到图像，三种来源的光轴深度使用相同尺度。三个种子各 80 轮，南区锁权，北区统一评分。{result} [完整报告]({relative}/{REPORT}) · [同种子差值]({relative}/同种子逐类变化.csv) · [实时训练记录]({relative}/实时记录/训练实况.html)\n\n"
        assert handoff.read_text()==old
        write_text(handoff,old.replace(anchor,note+anchor,1))
    index=paper/"experiments"/"实验索引.html"
    old=index.read_text();rel=HERE.relative_to(index.parent)
    if str(rel)+"/"+REPORT not in old:
        marker="<h2>"
        assert marker in old
        note=f'<h2>车辆三维邻域中融合与区域相对高差</h2><p>{escape(result)} <a href="{rel}/{REPORT}">完整结果、曲线与视频</a> · <a href="{rel}/实时记录/训练实况.html">逐批逐轮记录</a></p>\n'
        assert index.read_text()==old
        write_text(index,old.replace(marker,note+marker,1))

def main():
    font=choose_font()
    locked={r["seed"]:r for r in read(HERE/"评测权重锁定.json")["models"]}
    assert set(locked)==set(SEEDS)
    curves(locked);video(locked,font)
    result=document(locked)
    files=[REPORT,"实验说明.md",CURVE,VIDEO,STILL,EDGE,"北区三线表.tex","北区预测_2411.npz","同种子逐类变化.csv",
           "同种子配对结果.json","整图评分.json","评测权重锁定.json","入网与等价核验.json","视频核验.json","南区区域高差核验.json","实验协议.json"]
    for name in (CURVE,STILL):
        with Image.open(HERE/name) as im:im.verify()
    assert [(run_dir("M",s)/"complete.json").is_file() for s in SEEDS]==[True]*3
    update_index(result)
    save(HERE/"交付核验.json",dict(total_updates=41040,trainings=3,epochs=240,
        files={f:digest(HERE/f) for f in files},old_north_confusions_reproduced=3,
        old_south_confusions_reproduced=3))
    print(result,flush=True)

if __name__=="__main__":
    main()
