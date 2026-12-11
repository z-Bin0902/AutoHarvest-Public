"""Render the southern vehicle-surface diagnostic from the nine locked runs."""
import csv
import hashlib
import json
import math
import statistics
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote

HERE = Path(__file__).resolve().parent
REPORT = "车辆地表融合诊断.html"
CSV = "三种方法对照表.csv"
CURVES = "三种子训练曲线.png"
NAMES = {"camera":"相机","lidar":"激光雷达","joint":"相机与激光雷达"}
CLASSES = ["未收割作物","道路","已收区","不可通行区"]
RATES = ["impassable_as_road_rate","road_recall","road_precision","iou0","iou1","iou2","iou3","miou"]
LABELS = ["不可通行区误判道路率","道路召回率","道路精确率",*[c+" IoU" for c in CLASSES],"mIoU"]
FIXED = {"all":"全部南区帧","both_classes_same_frame":"同帧有道路和不可通行标注",
         "distance_0_10":"0 至 <10 米","distance_10_20":"10 至 <20 米","distance_20_plus":"≥20 米"}


def read(name):
    return json.loads((HERE/name).read_text())


def link(path,title,download=False):
    return f'<a href="{quote(str(path), safe="/_.-")}"' + (' download' if download else '') + '>' + escape(title) + '</a>'


def group_name(group):
    return FIXED.get(group,group.removeprefix("session/"))


def ratio(n,d):
    return n/d if d else None


def mean(values):
    return statistics.fmean(values) if values and all(v is not None for v in values) else None


def pct(v, sign=False):
    if v is None:
        return "—"
    return format(100*v,"+.2f" if sign else ".2f").replace("-","−")


def count(v):
    return f"{v:,}"


def metrics(record):
    cm = record["confusion"]
    s = [sum(row) for row in cm]
    assert len(cm)==4 and all(len(row)==4 and min(row)>=0 for row in cm)
    assert s==record["support"] and sum(s)==record["total"]
    columns=list(map(sum, zip(*cm)))
    ious=[ratio(cm[i][i],s[i]+columns[i]-cm[i][i]) for i in range(4)]
    out=[ratio(cm[3][1],s[3]),ratio(cm[1][1],s[1]),ratio(cm[1][1],columns[1]),*ious,
         mean([k for k in ious if k is not None])]
    src=[record[k] for k in RATES[:3]]+record["iou"]+[record["miou"]]
    assert all(a==b or (a is not None and b is not None and math.isclose(a,b,abs_tol=1e-14)) for a,b in zip(out,src))
    return out


def collect(scores,plan):
    seeds, arms=plan["seeds"], plan["modalities"]
    groups=list(FIXED)+sorted(g for g in scores["frames"] if g.startswith("session/"))
    assert set(groups)==set(scores["frames"]) and set(arms)==set(NAMES)
    data={}
    for group in groups:
        rec0=scores["runs"][str(seeds[0])]["camera"][group]
        for arm in arms:
            rows=[]
            for seed in seeds:
                rec=scores["runs"][str(seed)][arm][group]
                assert rec["support"]==rec0["support"]
                values=metrics(rec)
                data[group,arm,seed]=values
                rows.append(values)
            data[group,arm,"mean"]=[mean(list(v)) for v in zip(*rows)]
    return seeds,arms,groups,data


def export_csv(scores,seeds,arms,groups,data):
    header=["范围ID","范围","方法","统计量","随机种子","纳入范围的帧数","有已标注实测位置的帧数","评分位置数",
            *["人工标注"+c+"位置数" for c in CLASSES],
            *[l+" (%)" for l in LABELS],"联合减相机_误判道路率变化(百分点)","联合减相机_道路召回变化(百分点)",
            "预测道路位置数","不可通行区误判道路数","正确预测道路数",
            *[f"真{c}预测{p}数" for c in CLASSES for p in CLASSES]]
    target=HERE/CSV
    with target.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(header)
        for g in groups:
            ref=scores["runs"][str(seeds[0])]["camera"][g]
            for arm in arms:
                for seed in ["mean",*seeds]:
                    m=data[g,arm,seed]
                    delta=[None,None]
                    if arm=="joint":
                        delta=[None if v is None or a is None else 100*(v-a)
                               for v,a in zip(m[:2],data[g,"camera",seed][:2])]
                    counts=[None]*19
                    if seed!="mean":
                        rec=scores["runs"][str(seed)][arm][g]
                        matrix=rec["confusion"]
                        counts=[sum(row[1] for row in matrix),matrix[3][1],matrix[1][1],
                                *[n for row in matrix for n in row]]
                    w.writerow([g,group_name(g),NAMES[arm],"三种子均值" if seed=="mean" else "单种子",
                                "" if seed=="mean" else seed,scores["frames"][g],scores["frames_with_scored_support"][g],ref["total"],*ref["support"],
                                *[None if v is None else v*100 for v in m],*delta,*counts])
    with target.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.reader(f))
    assert len(rows)==1+len(groups)*len(arms)*(1+len(seeds)) and all(len(row)==len(header) for row in rows)


def table(headers, rows):
    return ('<div class="scroll"><table><thead><tr>'+''.join('<th scope="col">'+escape(h)+'</th>' for h in headers)
        +'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)
        +'</tbody></table></div>')


def delta(data,group,seed,metric):
    a=data[group,"camera",seed][metric]; b=data[group,"joint",seed][metric]
    return None if a is None or b is None else b-a


def describe(v):
    return ("上升 " if v>0 else "下降 " if v<0 else "变化 ")+f"{100*abs(v):.2f} 个百分点"


STYLE = '''
*{box-sizing:border-box}body{margin:0;background:#f5f5ef;color:#142923;font:16px/1.62 "PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:1190px;margin:0 auto;padding:36px 4vw 70px}header{border-top:5px solid #205544;padding:26px 0 18px}
h1{font-size:clamp(29px,4vw,49px);letter-spacing:-.035em;line-height:1.2;margin:.1em 0 .26em}
h2{font-size:26px;line-height:1.3;letter-spacing:-.03em;margin:0 0 12px}
h3{font-size:19px;margin:22px 0 7px}p,figure{margin:.6em 0 1em}section{padding:28px 0;border-top:1px solid #b7c5bc}
a{color:#155b50;text-decoration-thickness:1px;text-underline-offset:3px}a:hover{color:#923f12}.links{display:flex;gap:8px 22px;flex-wrap:wrap}
.meta,figcaption,.note{color:#4b6056;font-size:14px}p.lead{font-size:clamp(18px,2.3vw,23px);max-width:58ch}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;background:#fff;line-height:1.45;font-variant-numeric:tabular-nums}
th,td{padding:9px 11px;text-align:right;border-bottom:1px solid #e0e5dc;white-space:nowrap}th{color:#304d40;background:#e7ece4;font-size:13px;border-top:1px solid #819989}
th:first-child,td:first-child{text-align:left}tbody tr:last-child td{border-bottom:1px solid #819989}
img{display:block;max-width:100%;height:auto;margin:10px auto;border:1px solid #dae2da}figure{margin:14px 0}details{margin:16px 0}summary{cursor:pointer;color:#155b50}
@media(max-width:640px){main{padding:18px 14px}td,th{padding:7px 8px}section{padding:22px 0}}
'''


def main():
    plan,scores=read("protocol.json"),read("scores.json")
    seeds,arms,groups,data=collect(scores,plan)
    export_csv(scores,seeds,arms,groups,data)
    registered=read("verify_probe.json")["curve"]
    assert registered["path"]==CURVES and hashlib.sha256((HERE/CURVES).read_bytes()).hexdigest()==registered["sha256"]
    a={g:scores["runs"][str(seeds[0])]["camera"][g] for g in groups}
    d=delta(data,"all","mean",0);r=delta(data,"all","mean",1)
    good=sum(delta(data,"all",s,0)<0 and delta(data,"all",s,1)>=0 for s in seeds)
    terrain=read("terrain_audit.json")["splits"]["validation"]
    main_counts=a["all"]["support"]
    html=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>车辆地表融合诊断</title><style>'+STYLE+'</style><main>',
          '<header><h1>车辆地表融合诊断</h1><div class="meta">AutoHar · 四类田间语义分割 · 南区验证</div>',
          '<p class="lead">在同一批实测位置上，与相机相比，联合输入使不可通行区误判道路率'+describe(d)+'，道路召回率'+describe(r)+'。</p>',
          f'<p>南区 370 帧均完成推理，{scores["frames_with_scored_support"]["all"]} 帧贡献 {count(a["all"]["total"])} 个带人工类别的实测位置，其中道路 {count(main_counts[1])} 个、不可通行区 {count(main_counts[3])} 个。三个种子中有 {good} 个同时降低不可通行区误判道路率并维持或提高道路召回率。</p>',
          '<nav class="links">'+link(CSV,'下载逐种子与均值 CSV',True)+link("scores.json","混淆矩阵与逐位置预测变化")+link("visual_index.html","11 个样本同屏对照")+link("visual_distributions.html","地表特征分布")+'</nav></header>',
          '<section><h2>三种方法 · 南区总体</h2><p>先对每个种子汇总同一组已标注实测位置，再对三个种子的指标取算术平均。下表单位为 %。</p>',
          table(["输入","误判道路率 ↓","道路召回率 ↑","道路精确率 ↑",*[c+" IoU" for c in CLASSES],"mIoU"],
                [[NAMES[arm],*[pct(x) for x in data["all",arm,"mean"]]] for arm in arms]),
          f'<p>单用激光雷达时，误判道路率为 {pct(data["all","lidar","mean"][0])}%，同时只找回 {pct(data["all","lidar","mean"][1])}% 的真实道路。相机单用时找回 {pct(data["all","camera","mean"][1])}%。将两项指标放在一起，才能区分危险位置误报减少与道路检出减少。</p>',
          '<details><summary>展开所有预测道路的人工类别来源</summary><p>每列为对应人工类别被预测为道路的位置数，显示三个种子各自计数的算术均值；真道路列为正确识别，其余三列为误报来源。</p>',
          table(["输入",*CLASSES],[[NAMES[arm],*[format(statistics.mean(scores["runs"][str(s)][arm]["all"]["confusion"][c][1] for s in seeds),",.1f") for c in range(4)]] for arm in arms]),'</details>',
          '<p class="note">误判道路率的分母为人工标注不可通行区的位置数。道路召回率的分母为真实道路位置数，道路精确率的分母为所有预测道路的位置数。四类 IoU 的分母分别是该类预测与标注的并集。无分母显示为“—”，三种子均可计算时报告均值。</p></section>',
          '<section><h2>同种子配对变化</h2><p>同一随机种子下，三组训练使用相同的帧序和抽样位置。下表为联合减相机的百分点差值，误判道路率下降表示更多不可通行位置避免被报成道路。</p>',
          table(["种子",*LABELS],[[str(s),*[pct(delta(data,"all",s,i),True) for i in range(len(RATES))]] for s in [*seeds,"mean"]]).replace('<td>mean</td>','<td>三种子均值</td>'),
          '<h3>哪些位置改变了道路判定</h3>',
          table(["种子","纠正的不可通行区误报","新增的不可通行区误报","找回的真道路","新漏掉的真道路"],
            [[str(s),*[count(i) for i in scores["joint_vs_camera"][str(s)]["all"]]] for s in seeds]),
          '<p class="note">“纠正”是指联合模型将该位置改判为道路以外的类别；其最终类别可能仍与人工标注不同。</p></section>',
          '<section><h2>距离、场景及录包</h2><p>每个距离层和录包先分别累计混淆矩阵。下表帧数为贡献有效标注实测位置的帧，一帧可贡献多个距离层。同帧双类子集要求道路和不可通行区各至少有一个人工标注的实测位置。</p>',
          '<p class="note">帧 '+escape("、".join(scores["no_valid_overlap"]))+' 已完成推理，但雷达支持与有效标注没有交集，对混淆矩阵的贡献为零。</p>']
    small=["both_classes_same_frame","distance_0_10","distance_10_20","distance_20_plus"]
    sessions=[g for g in groups if g.startswith("session/")]
    html.append(f'<p>三个距离层中，联合减相机的不可通行区误判道路率变化依次为 {pct(delta(data,small[1],"mean",0),True)}、{pct(delta(data,small[2],"mean",0),True)} 和 {pct(delta(data,small[3],"mean",0),True)} 个百分点。只看同一帧内两种类别都有实测位置的 150 帧，误判道路率相差 {pct(delta(data,small[0],"mean",0),True)} 个百分点，道路召回率相差 {pct(delta(data,small[0],"mean",1),True)} 个百分点。</p>')
    for header,sg in [("同帧双类子集与距离层",small),("南区各录包",sessions)]:
        html.extend(['<h3>'+header+'</h3>',table(["范围","帧数","实测标注数","真道路","真不可通行区",
            "相机误判道路率 %","联合误判道路率 %","变化 / 百分点","相机道路召回 %","联合道路召回 %","变化 / 百分点"],
            [[group_name(g),scores["frames_with_scored_support"][g],count(a[g]["total"]),count(a[g]["support"][1]),count(a[g]["support"][3]),
            pct(data[g,"camera","mean"][0]),pct(data[g,"joint","mean"][0]),pct(delta(data,g,"mean",0),True),
            pct(data[g,"camera","mean"][1]),pct(data[g,"joint","mean"][1]),pct(delta(data,g,"mean",1),True)] for g in sg])])
    html+=['<details><summary>展开全部分层的三种方法与四类 IoU</summary>',
           table(["范围","输入",*LABELS],[[group_name(g),NAMES[arm],*[pct(v) for v in data[g,arm,"mean"]]]
             for g in [*small,*sessions] for arm in arms]),'</details>',
           '<p class="note">录包之间的标注类别、帧数和实测密度不同。像素数反映评分位置数，相邻像素和同一录包的帧存在相关性。三个种子描述本次训练波动。</p></section>']
    entries=read("visual_selection.json")["samples"]
    idx,scene=max(enumerate(entries,1),key=lambda p:min(p[1]["road_and_blocked_support_in_crop"]))
    paths=[f"visual_panels/{idx:02d}_{suffix}.png" for suffix in ("full","crop")]
    boundary=read("boundary_review.json")
    border_names={"class_interior":"同类内部","near_opposite":"邻近另一类","other_or_unlabelled_edge":"其他边缘或未标注边缘"}
    report_rows=[]
    for cls in (3,1):
        for key,title in border_names.items():
            n,cam,joint,*_=boundary["by_session"]["all"][str(cls)][key]
            rate1,rate2=ratio(cam,n),ratio(joint,n)
            report_rows.append([CLASSES[cls],title,count(n),pct(rate1),pct(rate2),
                                pct(None if not n else rate2-rate1,True)])
    interior=boundary["by_session"]["all"]["3"]["class_interior"]
    edge=boundary["by_session"]["all"]["3"]["near_opposite"]
    html.extend(['<section><h2>道路判定改变的位置</h2><p>种子 2411 的结果按人工标签的 7×7 工作像素邻域细分。以下“判为道路”对真实不可通行区是误报，对真实道路是正确识别。各行百分比均以该类该位置分组的标注实测像素为分母。</p>',
        table(["人工类别","位置","标注实测数","相机判为道路 %","联合判为道路 %","变化 / 百分点"],report_rows),
        f'<p>真不可通行区内部的误报由 {count(interior[1])} 个变为 {count(interior[2])} 个（{interior[2]-interior[1]:+,} 个）。紧邻道路处由 {count(edge[1])} 个变为 {count(edge[2])} 个（{edge[2]-edge[1]:+,} 个）。内部与交界处的变化方向不同，还需检查内部纹理、局部地表和标注范围。</p>',
        '<p class="note">同类内部要求整个邻域都是中心的人工类别；邻近另一类表示局部含道路与不可通行区的交界。其余中心位置归入第三组。'+link("boundary_review.json","查看逐录包边界复核")+'</p></section>'])
    distributions=read("diagnose_distributions.json")["cohorts"]
    props={"hag_m":"离地高度 (m)","roughness_m":"去坡度粗糙度 (m)","reflectivity":"反射率","reflectivity_mean":"局部平均反射率"}
    pair="road_camera_road__blocked_camera_road"
    hist=[]
    for field,name in props.items():
        measured=distributions["all"]["all_points"][field]["groups"]
        road,blocked=measured["road_camera_road"],measured["blocked_camera_road"]
        overlaps=[distributions[k]["matched"][field][pair]["histogram_overlap"] for k in ("all","dual")]
        hist.append([name,count(road["valid"]),format(road["median"],".3f"),count(blocked["valid"]),
                     format(blocked["median"],".3f"),*[format(x,".3f") for x in overlaps]])
    html.extend(['<section><h2>相机判为道路时，两类地表有何不同</h2><p>固定种子 2411，只比较相机都判为道路的真道路与真不可通行区。中位数按各特征的有效位置计算。直方图重叠系数在共同距离和点密度层内计算后加权汇总，取值从 0 到 1，越大表示分布越相似。</p>',
        table(["特征","真道路有效数","真道路中位数","真不可通行区有效数","真不可通行区中位数","总体分层重叠","双类同帧分层重叠"],hist),
        '<p class="note">完整分布显示，道路粗糙度中位数低于已收区，但第 95 百分位高于已收区。原始点复查发现，粗糙度最高的 5% 左右道路位置中，96.95% 的米制邻域出现了其他人工类别。在道路召回同为 90% 时，仅相机与联合方法的不可通行区误报率分别为 13.64% 和 19.58%（三个种子均值）。'+link("visual_distributions.html","查看四类实测范围、误报分布、原图极值样本与同召回率比较")+'</p></section>'])
    html.extend(['<section><h2>地表与分割同屏对照</h2><p>代表图使用种子 2411，按预先固定的标注与实测覆盖规则筛选。打开全图可对齐原图、人工标注、实测范围、地表特征和三组预测。以下放大区域同时含道路和不可通行区。</p>',
           f'<figure><a href="{quote(paths[0])}"><img loading="lazy" src="{quote(paths[1])}" alt="同一局部区域的原图、人工标注、地表特征及三组预测"></a><figcaption>{escape(scene["sample_id"])}，框内道路及不可通行区分别有 {scene["road_and_blocked_support_in_crop"][0]}、{scene["road_and_blocked_support_in_crop"][1]} 个标注实测位置。灰色地表值表示拟合无效，棋盘底纹表示无实测位置。</figcaption></figure>',
           '<p>图 04 道路近处的人形区域被标为不可通行。图 08 道路近处的两个人形区域显示为灰色未标注，评分时剔除。两帧的标注范围不同，遇到相似目标时应同时查看标注和实测覆盖。</p>',
           '<p class="links">'+link("visual_panels/04_full.png","图 04 · 人形区域有不可通行区标注")+link("visual_panels/08_full.png","图 08 · 两个人形区域未标注")+'</p>',
           '<p class="links">'+link(paths[0],"直接打开同屏全图")+link(paths[1],"直接打开放大图")+link("visual_index.html","查看全部 11 个样本和原幅图")+link("visual_distributions.html","分层的地表统计与分布图")+link("diagnose_distributions.json","查看地表分布原始统计")+link("visual_selection.json","样本与固定裁切坐标")+'</p></section>',
           '<section><h2>三个种子的训练曲线</h2><p>各方法共训练 80 轮。曲线为训练集按类别权重汇总的逐轮交叉熵，第 80 轮权重统一冻结后才评南区。</p>',
           f'<figure><img src="{quote(CURVES)}" alt="三个种子各自的相机、激光雷达和联合输入训练损失随 80 轮变化"><figcaption>纵轴为加权交叉熵的对数刻度。实线为相机，虚线为雷达，点划线为相机与雷达联合输入。</figcaption></figure>',
           '<p class="links">'+link(CURVES,"下载训练曲线",True)+''.join(link(f"runs/{s}/{name}.csv",f"{s} "+title) for s in seeds for name,title in (("epochs","逐轮损失"),("steps","逐批损失")))+'</p></section>',
           '<section><h2>实验条件与解释范围</h2>',
           '<p>相机单独使用当前 RGB 的冻结通用 DINOv2-S/14 特征。雷达单独使用当前实测点的车体系和地表特征，联合模型在同一工作像素读取两类特征。三组均在雷达有可见实测回波、且人工标注有效的位置评分；相机组也按此共同范围计数。每个工作像素保留最近可见回波，人工标注 255 跳过。该结果衡量测到的地表位置，稠密整图表现须另行评估。</p>',
           '<p>三种方法均使用同一分类头结构，在 1,333 帧训练数据上拟合。每个有效训练帧每轮带放回均匀抽取 128 个已标注的实测位置，按训练位置的类别频数倒平方根加权，采用相同种子与训练样本序列。</p>',
           f'<p>车体坐标采用双履带接地中心中点，轴向前、左、上。实测安装关系的原记录明确适用于 2026 年 10 月 8 日的 37 分钟录包，将同一安装关系应用到其他会话是本轮假设。南区 {terrain["motion_methods"]["recorded_GNSS_IMU_direct"]} 帧使用导航支持的逐点运动补偿，{terrain["motion_methods"]["static_R2"]} 帧使用静态 R2。各日期共用人工调定的相机与雷达 R2 外参，缺少逐日独立地标重投影误差。</p>',
           f'<p>南区全部 {count(terrain["measured_pixels"])} 个实测工作像素中，局部地面拟合有效 {count(terrain["ground_valid_pixels"])} 个（{pct(terrain["ground_valid_share_of_measured"])}%），粗糙度有效 {count(terrain["roughness_valid_pixels"])} 个（{pct(terrain["roughness_valid_share_of_measured"])}%）。这里的分母含未标注的实测位置。拟合失败的连续值填零并保留有效位。新作业区还需验证不同路况、地表覆盖和安装条件下的误判道路率与道路召回。</p>',
           '<p class="links">'+link("protocol.json","实验协议")+link("weights_lock.json","第 80 轮权重锁定")+link("camera_audit.json","相机特征")+link("terrain_audit.json","车体与地表核验")+link("diagnose_plan.json","图集和分布分析方案")+'</p></section></main></html>'])
    page=HERE/REPORT
    page.write_text('\n'.join(html),encoding="utf-8")
    verify_links(page)


class Targets(HTMLParser):
    def __init__(self):
        super().__init__(); self.targets=[]
    def handle_starttag(self,tag,attrs):
        items=dict(attrs)
        for key in ("href","src"):
            if items.get(key):
                self.targets.append(unquote(items[key]))


def verify_links(page):
    p=Targets();p.feed(page.read_text())
    missing=[s for s in p.targets if not (page.parent/s).is_file()]
    if missing:
        raise FileNotFoundError(f"Awaiting report assets: {missing}")
    print(f"{len(p.targets)} relative links and images verified",flush=True)


if __name__=="__main__":
    main()
