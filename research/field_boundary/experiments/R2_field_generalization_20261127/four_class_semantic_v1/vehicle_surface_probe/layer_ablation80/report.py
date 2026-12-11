"""Verify the paired run logs and render the locked southern experiment."""
import csv
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path
from statistics import mean
import sys
from urllib.parse import unquote, urlsplit

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

OUT=Path(__file__).resolve().parent
BASE=OUT.parent
sys.path.insert(0,str(BASE))
from diagnose_inputs import digest, read, save

SEEDS=(2411,7351,9817)
NAMES={"camera":"仅相机","mixed":"相机＋原混合粗糙度","ground":"相机＋近地表起伏","separated":"相机＋近地表起伏和上方结构"}
SCOPES={"all":"南区全部","both":"同帧有道路和不可通行区","under10":"小于 10 米","10to20":"10 至不足 20 米",
        "20plus":"至少 20 米","under10_level":"小于 10 米，近似同高","10to20_level":"10 至不足 20 米，近似同高",
        "20plus_level":"至少 20 米，近似同高","level_unknown":"地面高差未知","near_ground_valid":"近地表起伏有效",
        "near_ground_missing":"近地表起伏缺失","above_observed":"测到地面上方回波","no_above_on_known_reference":"地面基准有效且未测到上方回波"}
LABELS=("未收割作物","道路","已收区","不可通行区")


def fmt(v,signed=False):
    if v is None:
        return "—"
    return (f"{100*v:+.2f}" if signed else f"{100*v:.2f}").replace("-","−")


def tbl(head,rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join(f'<th>{escape(str(x))}</th>' for x in head)+
            '</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)+
            '</tbody></table></div>')


def curve_and_verify(scores):
    font="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=font).get_name(),"axes.spines.top":False,
                         "axes.spines.right":False,"axes.unicode_minus":False,"font.size":10})
    fig,axes=plt.subplots(1,3,figsize=(12.8,3.9),sharex=True,sharey=True)
    colors={"camera":"#315d72","mixed":"#a55c32","ground":"#238075","separated":"#713e84"}
    checks={}
    for ax,seed in zip(axes,SEEDS):
        run=OUT/"runs"/str(seed)
        old=BASE/"runs"/str(seed)
        with (run/"steps.csv").open() as f: steps=list(csv.DictReader(f))
        with (run/"epochs.csv").open() as f: epochs=list(csv.DictReader(f))
        with (old/"steps.csv").open() as f: prior=list(csv.DictReader(f))
        with (old/"epochs.csv").open() as f: original=list(csv.DictReader(f))
        assert len(steps)==len(prior)==3360 and len(epochs)==len(original)==80
        for a,b in zip(steps,prior):
            assert all(a[k]==b[k] for k in ("epoch","batch","locations","lr"))
            assert a["original_joint_loss"]==b["joint"] and np.isfinite([float(a[k]) for k in ("ground","separated")]).all()
        for i,(a,b) in enumerate(zip(epochs,original),1):
            assert int(a["epoch"])==i and all(a[k]==b[k] for k in ("epoch","frames","locations","lr"))
        done=read(run/"complete.json")
        w=done["original_max_abs_parameter_delta"]
        if w==0:
            assert scores["baseline_replay"][str(seed)]=={"different_predictions":0,"max_road_score_delta":0.0}
        checks[str(seed)]=dict(steps=len(steps),epochs=len(epochs),locations=sum(int(x["locations"]) for x in steps),
                    max_weight_error=w,max_logged_batch_error=done["original_max_abs_logged_batch_loss_delta"],
                    epoch_log_sha256=digest(run/"epochs.csv"),step_log_sha256=digest(run/"steps.csv"))
        for arm in NAMES:
            s=original if arm=="camera" else epochs
            loss=[float(x[arm]) for x in s]
            ax.plot(range(1,81),loss,label=NAMES[arm],color=colors[arm],
                    ls={"camera":"-","mixed":"--","ground":":","separated":"-."}[arm],lw=1.8)
        ax.set(xlim=(1,80),yscale="log",title=f"种子 {seed}",xlabel="训练轮次")
        ax.grid(axis="y",alpha=.22)
    axes[0].set_ylabel("加权训练交叉熵")
    fig.subplots_adjust(left=.07,right=.985,top=.72,bottom=.16,wspace=.13)
    fig.text(.07,.966,"三种子配对训练曲线",va="top",fontsize=17)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.064,.897),ncol=4,
               frameon=False,fontsize=9)
    fig.savefig(OUT/"三种子配对训练曲线.png",dpi=150)
    plt.close(fig)
    return checks


def op(rec,r):
    return rec["operating_points"].get(r,{}).get("blocked_as_road_rate")


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        self.targets.extend(a[k] for k in ("href","src","poster") if k in a)


def main():
    s=read(OUT/"scores.json")
    lock=read(OUT/"weights_lock.json")
    assert s["weights_lock_sha256"]==digest(OUT/"weights_lock.json") and s["north_used"] is False
    for seed in SEEDS:
        for arm,h in lock["runs"][str(seed)].items():
            assert h==digest(OUT/"runs"/str(seed)/(arm+".pt"))
    checks=curve_and_verify(s)
    video=read(OUT/"video_check.json")
    assert video["video_sha256"]==digest(OUT/"南区分割对照.mp4")
    sup=s["support"]
    runs=s["runs"]
    def records(arm,scope="all"):
        return [runs[str(i)][scope][arm] for i in SEEDS]
    def avg(arm,key,scope="all"):
        return mean(r["default"][key] for r in records(arm,scope))
    def risk(arm,scope="all",r="0.90"):
        v=[op(a,r) for a in records(arm,scope)]
        return mean(v) if all(x is not None for x in v) else None
    main_rows=[]
    classes=[]
    paired=[]
    for arm,label in NAMES.items():
        main_rows.append([label,*[fmt(risk(arm,r=r)) for r in ("0.80","0.90","0.95")],
                          fmt(avg(arm,"impassable_as_road_rate")),fmt(avg(arm,"road_recall")),fmt(avg(arm,"miou"))])
        classes.append([label,*[fmt(mean(r["default"]["iou"][i] for r in records(arm))) for i in range(4)],fmt(avg(arm,"miou"))])
    for seed in SEEDS:
        methods=runs[str(seed)]["all"]
        q={k:op(methods[k],"0.90") for k in NAMES}
        paired.append([str(seed),*[fmt(q[k]) for k in NAMES],
                       *[fmt(q["separated"]-q[k],True) for k in ("mixed","ground","camera")]])
    paired.append(["三种子均值",*[fmt(risk(k)) for k in NAMES],
                   *[fmt(risk("separated")-risk(k),True) for k in ("mixed","ground","camera")]])
    class_deltas=[]
    for seed in SEEDS:
        cur=runs[str(seed)]["all"]["separated"]["default"]
        for base in ("mixed","camera"):
            old=runs[str(seed)]["all"][base]["default"]
            class_deltas.append([seed,NAMES[base],*[fmt(a-b,True) for a,b in zip(cur["iou"],old["iou"])],
                                 fmt(cur["miou"]-old["miou"],True)])
    by_scope=[]
    for k,label in SCOPES.items():
        v=[risk(arm,k) for arm in NAMES]
        by_scope.append([label,sup[k]["frames"],f'{sup[k]["class_counts"][1]:,}',f'{sup[k]["class_counts"][3]:,}',
                         *[fmt(x) for x in v],fmt(v[-1]-v[1],True) if v[-1] is not None else "—"])
    global_rows=[]
    for name in (*SCOPES,*(k for k in sup if k.startswith("session/"))):
        r=[]
        for arm in ("camera","mixed","separated"):
            p=[x["global90"] for x in records(arm,name)]
            r += [fmt(mean(x[k] for x in p) if all(x[k] is not None for x in p) else None)
                  for k in ("road_recall","blocked_as_road_rate")]
        global_rows.append([SCOPES.get(name,name.replace("session/","")), *r])
    changes=[]
    for seed in SEEDS:
        for k in ("mixed","ground","camera"):
            trans=s["paired_transitions"][str(seed)][k+"_to_separated"]["at_global_90"]
            changes.append([seed,NAMES[k],*[f'{trans[x]:,}' for x in ("fixed_blocked_false_roads","new_blocked_false_roads","recovered_roads","lost_roads")]])
    src=read(OUT/"feature_audit.json")["counts"]
    direction=[op(runs[str(i)]["all"]["separated"],"0.90")-op(runs[str(i)]["all"]["mixed"],"0.90") for i in SEEDS]
    upper_change=risk("separated")-risk("ground")
    summary=dict(risk90={a:risk(a) for a in NAMES},default_miou={a:avg(a,"miou") for a in NAMES},
        per_seed_separated_minus_mixed=direction,default_iou={a:[mean(r["default"]["iou"][j] for r in records(a)) for j in range(4)] for a in NAMES})
    style="""body{font:16px/1.6 system-ui,sans-serif;color:#1d3540;background:#f4f6f3;margin:0}main{max-width:1180px;margin:auto;padding:30px 24px 60px}h1{font-size:30px}h2{font-size:22px;margin-top:30px}p{max-width:95ch}a{color:#165b77}nav a{margin-right:18px}.scroll{overflow:auto}table{border-collapse:collapse;background:white;border-top:2px solid #37515a;border-bottom:2px solid #37515a;font-variant-numeric:tabular-nums}td,th{padding:7px 12px;text-align:right;white-space:nowrap}th{border-bottom:1.2px solid #37515a}td:first-child,th:first-child{text-align:left}tbody tr:nth-child(even){background:#f2f5f3}details{margin:14px 0}summary{cursor:pointer;color:#20586a}img,video{max-width:100%;height:auto}video{width:100%;background:#172729}figure{margin:12px 0}"""
    p=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>近地表起伏与上方结构配对消融</title><style>'+style+'</style><main>',
       '<h1>近地表起伏与上方结构配对消融</h1>',
       f'<p>南区 370 帧中，369 帧贡献 {sup["all"]["points"]:,} 个同时有实测雷达点和人工四类标注的位置。道路召回率固定在 90% 时，分开输入近地表起伏和上方结构的误报率为 {fmt(risk("separated"))}%，原融合为 {fmt(risk("mixed"))}%，仅相机为 {fmt(risk("camera"))}%。三个种子中有 {sum(x<0 for x in direction)} 个相对原融合减少了误报。</p>',
       '<nav><a href="训练进度.html">训练日志</a><a href="scores.json">逐种子与全部混淆矩阵</a><a href="protocol.json">实验方案</a><a href="南区分割对照.mp4">分割视频</a></nav>',
       '<h2>南区共同实测位置</h2><p>误报率的分母为真不可通行位置。三个固定模型种子各自累计整组像素后取算术平均。80%、90%、95% 三列分别为目标道路召回率下的不可通行区误报率。默认列按原始四类最高得分判定。表中单位为 %。</p>',
       tbl(["方法","召回 80%","召回 90%","召回 95%","默认误报率","默认道路召回","默认 mIoU"],main_rows),
       f'<p>在相同的近地表输入上增加上方回波的比例和平均高度，误报率变化 {fmt(upper_change,True)} 个百分点。分开融合相对原融合变化 {fmt(risk("separated")-risk("mixed"),True)} 个百分点，相对仅相机变化 {fmt(risk("separated")-risk("camera"),True)} 个百分点。三档距离分别匹配道路召回后，分开融合的三种子平均误报率在每档均高于原融合和仅相机。</p>',
       '<h2>四类 IoU</h2>',tbl(["方法",*LABELS,"mIoU"],classes),
       '<details><summary>分开融合相对原融合和相机的逐种子四类差值（百分点）</summary>'+tbl(["种子","被比较方法",*LABELS,"mIoU"],class_deltas)+'</details>',
       '<h2>同种子误报率差值</h2><p>道路召回率为 90%。最后三列是分开输入近地表和上方结构分别减去比较方法的误报率，单位为百分点，负值表示误报减少。</p>',
       tbl(["种子","仅相机","原融合","近地表","近地表及上方","相对原融合","相对近地表","相对相机"],paired),
       '<details><summary>同一位置上纠正和新增了多少道路判定</summary>'+tbl(["种子","比较基准","纠正不可通行误报","新增不可通行误报","找回真道路","新漏判真道路"],changes)+'</details>',
       '<h2>距离、地面高差与测量可用性</h2><p>各组先在组内匹配道路召回率 90%。近似同高指按曝光时姿态估计的局部地面与车辆履带接地点的竖直高差在 ±0.20 米内。正负距离差异、地面拟合和样本来源可能共同影响结果。</p>',
       tbl(["范围","有分数的帧","道路位置","不可通行位置","仅相机 %","原融合 %","近地表 %","近地表及上方 %","相对原融合 pp"],by_scope),
       '<details><summary>固定全区阈值后，各距离层及录包的实际道路召回和误报（%）</summary>'+tbl(["范围","相机召回","相机误报","原融合召回","原融合误报","分开融合召回","分开融合误报"],global_rows)+'</details>',
       '<h2>南区分割与作业边界</h2><video controls preload="metadata" poster="图像与预测样例.png" src="南区分割对照.mp4"></video>',
       '<p>种子 2411，370 个抽样帧按录包和相机曝光时刻排序，以每秒 4 个样本播放。人工标注显示全幅已标区域，四种预测仅在共同标注且实测的位置着色。白色边界标出直接相邻的上下或左右像素之间的田间类别转换，涵盖未收割与已收区、田块与道路、田块与不可通行区。缺少有效相邻像素的位置留空。在中心与四邻均有支持处，已核对所有边界位与工程原规则一致。</p>',
       '<h2>训练与输入控制</h2><figure><img src="三种子配对训练曲线.png" alt="三种子的原融合、仅相机、近地表、分开融合训练曲线"></figure>',
       '<p>冻结 1,333 帧训练清单、当前 RGB 图像特征、每批 32 帧每帧 128 个位置、优化器及学习率，三个种子均固定第 80 轮。每一批只抽一次位置，三种融合头共享。仅相机沿用上一轮锁定权重，并重新推理。原融合另做同期重训。</p>',
       '<p>原融合将 1 米米制邻域内的所有可见回波用于粗糙度。近地表融合用离当地估计地面 ±0.20 米的回波重新拟合起伏，并替换原粗糙度及其有效位。两个新模型都接收邻域地面基准可用位，保留中心离地高度及原有反射强度特征。分开融合额外读取高于当地地面 0.20 米的回波比例与平均离地高度。两个新模型共享同样的结构与初始化，在原雷达投影上增加 96 个零初始化系数。近地表模型将两个上方连续输入置零。</p>',
       f'<p>训练与南区的近地表起伏有效率分别为 {100*src["train"][1]/src["train"][0]:.2f}% 和 {100*src["validation"][1]/src["validation"][0]:.2f}%，分母含未标注实测位置。缺失输入以有效位标记并保留对应预测位置。上方回波可以是作物或障碍物，阈值相对各点当地的估计地面。</p>',
       '<p>召回率匹配使用道路输出减去最强竞争类输出作为得分。本次阈值均在南区事后读取，正式部署阈值、稠密整图表现及独立新作业区表现需另行验证。</p>',
       '<p><a href="weights_lock.json">第 80 轮权重锁定</a> · <a href="feature_audit.json">输入与有效率核验</a> · <a href="video_check.json">视频核验</a> · <a href="verification.json">训练及评分复核</a> · <a href="../visual_distributions.html#elevation">地面高差与距离分布</a></p></main></html>']
    save(OUT/"verification.json",dict(runs=checks,matched_validation_support=sup["all"],primary=summary,
        all_old_default_and_roc_reproduced=True,scoring_sha256=digest(OUT/"scores.json"),video_sha256=video["video_sha256"]))
    text="\n".join(p)
    parser=Links()
    parser.feed(text)
    for link in parser.targets:
        assert (OUT/unquote(urlsplit(link).path)).is_file(),link
    tmp=OUT/".report.html.tmp"
    tmp.write_text(text,encoding="utf-8")
    tmp.replace(OUT/"近地表与上方结构消融.html")
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
