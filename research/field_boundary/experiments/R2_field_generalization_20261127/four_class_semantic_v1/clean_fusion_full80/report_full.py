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

from clean_data import OUT,DS,QC,OLD,ARMS,SEEDS,read,run_dir,save_json,digest
from study import CAMERA,rows
from deliver import choose_font,overlay,boundary_mask,PALETTE
from score_full import NAMES,CLASSES,STATS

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
    legend=[Line2D([0],[0],color=COLORS[a],ls=ls,label=NAMES[a]+name) for a in ARMS for ls,name in [("-"," 本轮"),("--"," 原实验")]]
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
        ylabel="本轮减原实验（百分点）",title="北区 160 帧整图分割 · 同网络、同种子配对")
    ax.margins(y=.20)
    fig.savefig(OUT/CHART,dpi=170);plt.close(fig)

def make_video(new,old,fontpath):
    manifest=rows("test");ids=[r["sample_id"] for r in manifest]
    rgb=np.load(CAMERA/"test_rgb.npy",mmap_mode="r")
    labels=np.load(DS/"camera_history_current_lidar80/targets/test.npy",mmap_mode="r")
    with np.load(OUT/"北区预测_2411.npz") as z:
        assert z["sample_id"].tolist()==ids
        maps={k:z[k].copy() for k in ("old_F","old_M","clean_F","clean_M")}
    old_pred=OLD/"北区预测_2411.npz"
    assert digest(old_pred)==read(OLD/"评分完成.json")["files"][old_pred.name]
    with np.load(old_pred) as z:
        assert z["sample_id"].tolist()==ids
        for a in ARMS:np.testing.assert_array_equal(maps["old_"+a],z[a])
    maps["truth"]=np.array(labels,copy=True)
    for m in maps.values():m[:,[0,-1]]=255
    edges={k:np.stack([boundary_mask(a) for a in m]) for k,m in maps.items()}
    edge_file=OUT/"北区作业边界_2411.npz"
    tmp=edge_file.with_suffix(".part.npz");np.savez_compressed(tmp,sample_id=ids,**edges);tmp.replace(edge_file)
    order=sorted(range(len(ids)),key=lambda i:(manifest[i]["session"],manifest[i]["camera_stamp_ns"]))
    fonts={n:ImageFont.truetype(fontpath,n) for n in [15,17,19,24]}
    keys=["rgb","old_F","old_M","truth","clean_F","clean_M"]
    names=["当前相机原图",f"前融合 · 原实验（第 {old['F',2411]['epoch']} 轮）",f"中融合 · 原实验（第 {old['M',2411]['epoch']} 轮）",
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
            draw.text((12,6),"北区整图分割 · 原实验与标注清理后",font=fonts[24],fill="#203b34")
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
    save_json(OUT/"视频核验.json",dict(seed=2411,order=[ids[i] for i in order],ffprobe=stream,video_sha256=digest(out),archived_predictions_exact=True,
                                  boundary_sha256=digest(edge_file),still=ids[order[79]],boundary_bits={"1":"未收割与已收","2":"作物或已收与道路","4":"作物或已收与不可通行"}))

def table(headers,rows):
    def tr(tag,values):
        return "<tr>"+"".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)+"</tr>"
    return "<div class='scroll'><table><thead>"+tr("th",headers)+"</thead><tbody>"+"".join(tr("td",r) for r in rows)+"</tbody></table></div>"

def report(full,summary,new,old):
    result=summary["regions"];graded=read(OUT/"掩膜与实测输入复验.json")
    headers=["指标","原前融合 (%)","本轮前融合 (%)","变化 (百分点)","原中融合 (%)","本轮中融合 (%)","变化 (百分点)"]
    display={}
    for role,r in result.items():
        rr=[]
        for i,k in enumerate(STATS):
            vals=[k]
            for a in ARMS:vals.extend([f"{r[a]['previous'][i]:.2f}",f"{r[a]['current'][i]:.2f}",f"{r[a]['paired_mean'][i]:+.2f}"])
            rr.append(vals)
        display[role]=rr
    seed_rows=[]
    for s in SEEDS:
        for a in ARMS:
            i=SEEDS.index(s)
            folder=run_dir(a,s)
            with (folder/"steps.csv").open() as stream:
                start=datetime.fromisoformat(next(csv.DictReader(stream))["utc"])
            end=datetime.fromisoformat(read(folder/"complete.json")["utc"])
            minutes=(end-start).total_seconds()/60
            seed_rows.append([s,NAMES[a],old[a,s]["epoch"],new[a,s]["epoch"],f"{minutes:.1f}",
                              *[f"{v:+.2f}" for v in result["test"][a]["pairs"][i]]])
    crossing=[];road_counts={}
    for arm in ARMS:
        for version in ("old","clean"):
            cm=np.mean([np.asarray(r["confusion"]) for r in full["runs"]
                        if (r["role"],r["arm"],r["version"])==("test",arm,version)],axis=0)
            road_counts[arm,version]=[cm[i,1] for i in range(4)]
        for truth,pred in ((1,3),(3,1)):
            rates=[]
            for version in ("old","clean"):
                matrices=[np.asarray(r["confusion"]) for r in full["runs"]
                          if (r["role"],r["arm"],r["version"])==("test",arm,version)]
                assert len(matrices)==len(SEEDS)
                rates.append(100*np.mean([cm[truth,pred]/cm[truth].sum() for cm in matrices]))
            crossing.append([NAMES[arm],CLASSES[truth]+" → "+CLASSES[pred],
                             f"{rates[0]:.2f}",f"{rates[1]:.2f}",f"{rates[1]-rates[0]:+.2f}"])
    road_note=("北区 160 帧汇总后取三个种子均值。前融合将不可通行区错判成道路的像素从 "
               f"{road_counts['F','old'][3]:,.0f} 增至 {road_counts['F','clean'][3]:,.0f}，中融合从 "
               f"{road_counts['M','old'][3]:,.0f} 增至 {road_counts['M','clean'][3]:,.0f}。"
               "两种网络正确识别的道路像素都有增加，同时有更多已收区和不可通行区被划入道路，道路 IoU 因此下降。")
    north=result["test"];q=read(QC/"时序核验.json");inp=read(OUT/"训练输入核验.json")
    links=" · ".join(f"<a href='runs/{a}/seed_{s}/steps.csv'>{NAMES[a]} {s} 逐批</a> / <a href='runs/{a}/seed_{s}/epochs.csv'>逐轮</a>" for s in SEEDS for a in ARMS)
    p=inp["S21"];header_ms=(p["current"]["stamp_ns"]-p["previous"]["stamp_ns"])/1e6
    heat="".join(f"<li>{NAMES[a]}的北区整图 mIoU 从 {north[a]['previous'][0]:.2f}% 变为 {north[a]['current'][0]:.2f}%，同种子平均变化 {north[a]['paired_mean'][0]:+.2f} 个百分点。</li>" for a in ARMS)
    grads=graded["loss"]
    html=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>前 1334 张整网重训与北区结果</title>
<style>body{{max-width:1100px;margin:32px auto 72px;padding:0 20px;color:#203d32;font:16px/1.65 system-ui,'Noto Sans CJK SC',sans-serif}}h1,h2,h3{{line-height:1.3}}h2{{margin-top:32px}}p{{max-width:92ch}}a{{color:#116454}}table{{border-collapse:collapse;border-top:2px solid #254c40;border-bottom:2px solid #254c40;font-size:14px;font-variant-numeric:tabular-nums;white-space:nowrap}}th{{border-bottom:1px solid #788e82}}th,td{{padding:7px 10px;text-align:right}}th:first-child,td:first-child{{text-align:left}}.scroll{{overflow:auto}}img,video{{max-width:100%;height:auto}}.small{{max-width:630px}}</style>
<main><h1>前 1334 张整网重训与北区结果</h1><p>两个原有 SegFormer-B0 融合网络均从原实验相同的预训练及随机初值重新训练。每个网络的 3,368,021 个参数进入优化器。每个种子 80 轮、13,360 次有效更新。南区 370 张逐轮评分，未取整整图 mIoU 最高的一轮入选，并列取较早轮。六份权重共同锁定后评分北区 160 张。原实验与本轮按同一网络、同一随机种子配对。</p>
<h2>北区四类 IoU</h2>{table(headers,display["test"])}
<p>每个种子先按该区域所有有效人工标注像素累计混淆矩阵，再计算四类 IoU 和 mIoU。表中为三个种子的算术均值。北区四类像素数依次为 {', '.join(f'{v:,}' for v in full['north_valid_pixels_per_class'])}。</p><img src="{CHART}" alt="北区四类 IoU 与 mIoU 的三个种子配对差值">
<h3>同种子变化及权重选择</h3>{table(["种子","方法","原选中轮","本轮选中轮","本轮用时 (分钟)",*STATS],seed_rows)}<p>用时从首批有效更新计至南区选中权重复验结束。末五列为北区本轮减原实验，单位为百分点。三个种子表征训练随机性，北区两个录制段曾用于既往模型评测。</p>
<h3>道路和不可通行区互相错分</h3>{table(["方法","人工类别 → 预测类别","原实验 (%)","本轮 (%)","变化 (百分点)"],crossing)}<p>分母为该人工类别在北区的所有有效标注像素，各种子独立计算后取均值。</p><p>{road_note}</p>
<h2>南区验证与训练曲线</h2>{table(headers,display["validation"])}<p><img src="{CURVES}" alt="六次训练及历史曲线，南区选中权重以标记显示"></p><p>{links}</p>
<h2>训练监督与相似帧</h2><p>前 1,333 张来自原冻结训练集，另有一张局部标注 S21。它有 {p['projected_pixels']:,} 个当前实测回波位置，前帧比当前帧早 {header_ms:.2f} 毫秒。其原始相机消息、接收时刻与最近有效前帧已核对，雷达来自原始扫描。旧 1,333 张的教师概率保持归档输入，S21 由同一冻结的纯相机教师按种子生成前帧概率。两个整网学生的图像骨干、雷达、解码器和门控均训练。255 掩膜直接作用于本轮两个学生的损失。冻结的前帧教师曾按原 1,333 张标签训练，其输出仍可能保留旧监督的影响。</p>
<p>保留全部 1,334 张，每轮每张恰好一次。各旧帧保留原同种子光度增强；S21 随机占一个位置，把该位置原帧移到轮末。每轮仍为 167 批，末批六张。未标或已识别争议取 255，类加权交叉熵只按有效标签的权重之和归一化。每轮有 {sum(inp['valid_by_class']):,} 个有效标注像素，其中 {sum(graded['supervised_with_measured_lidar']):,} 个有当前实测回波，另有 {sum(graded['supervised_without_measured_lidar']):,} 个无回波位置也参与整图损失。三张实图共测试 {grads['disputed_tested']:,} 个争议位置，直接分类梯度全部为零。</p>
<p>在前 1,334 张中，共 {q['tracked_pairs']} 对短时相邻帧取得可靠局部匹配。{q['one_sided_pairs']} 对出现一侧有标注、另一侧缺标的情形，保留有标一侧。{q['different_pairs']} 对出现连续的类别冲突候选，把两侧共 {sum(q['quarantined_by_class']):,} 个工作像素暂时忽略。短时高相似画面会增加对应场景的训练权重。后续可按录制段和位移选代表帧，并保留转弯、沟沿和田路交界等少见情形。原编码器已有自注意力；本轮沿用原网络结构。相邻帧若给同一地物不同类别，需要回到原图裁定。</p>
<p><a href="../annotation_quality_control/时序复核样例/0647_0648.jpg">第 647、648 张的沟状区域</a> · <a href="../annotation_quality_control/当前训练清单.jsonl">逐帧清理清单</a> · <a href="训练输入核验.json">输入核验</a> · <a href="掩膜与实测输入复验.json">梯度与回波复验</a></p>
<h2>北区同屏比较</h2><p>种子 2411。上排为原图、原前融合、原中融合。下排为人工标注、本轮前融合、本轮中融合。白线为从四类区域导出的作业边界。按录制段与相机时间排列，共 160 帧。</p>
<video controls preload="metadata" poster="{STILL}" src="{VIDEO}"></video>
<p><a href="{VIDEO}">分割视频</a> · <a href="北区作业边界_2411.npz">逐帧边界</a> · <a href="同种子逐类变化.csv">逐类配对表</a> · <a href="南北整图评分.json">整图混淆矩阵</a> · <a href="评测权重锁定.json">六份权重锁定记录</a></p>
<h2>总结</h2><ul>{heat}</ul><p>本轮同时增加 S21 并屏蔽已识别的争议像素。第 1335–1361 张仍在重标队列中，原整网实验与本轮均未使用它们。对这两项训练改动的整体效果可作同种子比较，各自的净影响及新作业区的表现需单独验证。</p></main></html>"""
    path=OUT/"整网重训与北区四类对照.html";path.write_text(html,encoding="utf-8")
    class Links(HTMLParser):
        def handle_starttag(self,t,attrs):
            for k,v in attrs:
                if k in ("href","src","poster"):assert (OUT/v).exists(),v
    Links().feed(html)
    table_tex=[r"\begin{tabular}{lrrrrrr}",r"\toprule",
              r"指标 & 原前融合 & 本轮前融合 & 差值 & 原中融合 & 本轮中融合 & 差值 \\",r"\midrule"]
    for row in display["test"]:table_tex.append(" & ".join(row)+r" \\")
    table_tex.extend([r"\bottomrule",r"\end{tabular}"])
    (OUT/"北区三线表.tex").write_text("\n".join(table_tex)+"\n",encoding="utf-8")
    md=["# 前 1334 张的整网重训","",
        "原来的像素前融合与编码器中融合均从相同初始化分别完整重训。采用 1,334 张白名单和清理后的四类整图标签。两种方法均沿用原冻结纯相机前帧教师、门控规则和当前实测点栅格。每个种子 80 轮，各 13,360 次更新；以南区 370 张的最高整图 mIoU 选权重后统一评北区 160 张。","",
        "## 训练与复现","","[输入准备](prepare.py) 从当前训练清单读取监督，新增帧 S21 从原始采集记录生成前帧与实测雷达输入。[整网训练入口](fit_full.py) 复用[归档网络结构](../encoder_middle_fusion80/models.py)。Jetson 载入项目环境后依次运行 prepare.py、verify_inputs_full.py、queue_full.py、score_full.py 和 report_full.py。每次训练保存逐批与逐轮日志，选择权重以南区逐轮整图混淆矩阵为准。[全部训练记录](训练实况.html) · [梯度与雷达覆盖核验](掩膜与实测输入复验.json)","","## 北区测试","", "| "+" | ".join(headers)+" |","|"+"|".join(["---"]+["---:"]*6)+"|"]
    md.extend("| "+" | ".join(row)+" |" for row in display["test"])
    md.extend(["",road_note])
    md.extend(["","每个种子先汇总全部有效像素，再计算 IoU，表中给出三个同种子配对的均值。权重锁定后重放全部六份原权重，南、北两区混淆矩阵均逐格复现。","","[逐种子结果与分割视频](整网重训与北区四类对照.html) · [训练曲线](三种子整网训练曲线.png) · [逐种子配对表](同种子逐类变化.csv) · [权重锁定](评测权重锁定.json)","","## 总结","",
        f"北区整图 mIoU 的平均变动为前融合 {north['F']['paired_mean'][0]:+.2f}、中融合 {north['M']['paired_mean'][0]:+.2f} 个百分点。这次对照同时加入 S21 并暂时忽略 86,306 个争议位置。第 1335–1361 张在新旧两次整网训练中均未参与。"])
    (OUT/"实验说明.md").write_text("\n".join(md)+"\n",encoding="utf-8")

def main():
    font=choose_font()
    full=read(OUT/"南北整图评分.json");summary=read(OUT/"配对变化.json")
    assert full["original_south_north_matrices_reproduced"]==12 and len(full["runs"])==24
    new={(r["arm"],r["seed"]):r for r in read(OUT/"评测权重锁定.json")["models"]}
    old={(r["arm"],r["seed"]):r for r in read(OLD/"评测权重锁定.json")["models"]}
    learning_curves(new,old);difference_chart(summary["regions"]["test"])
    make_video(new,old,font);report(full,summary,new,old)
    files=["整网重训与北区四类对照.html","实验说明.md","北区三线表.tex",CURVES,CHART,VIDEO,STILL,"配对变化.json",
           "同种子逐类变化.csv","南北整图评分.json","评测权重锁定.json","视频核验.json","掩膜与实测输入复验.json"]
    save_json(OUT/"交付核验.json",dict(epochs_per_run=80,seeds=list(SEEDS),networks=[NAMES[a] for a in ARMS],
          steps_total=6*13360,all_runs_full=True,video_frames=160,north_frames=160,south_frames=370,
          original_matrices_replayed=12,results={f:digest(OUT/f) for f in files}))

if __name__=="__main__":
    main()
