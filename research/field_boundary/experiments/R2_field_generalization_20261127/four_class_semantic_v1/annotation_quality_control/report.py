"""Write the paper project's read-only report and its native-resolution training charts."""
import csv
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

HERE=Path(__file__).resolve().parent
def read(p):
    return json.loads((HERE/p).read_text())

NAMES=["未收割作物","道路","已收区","不可通行区"]
SEEDS=[2411,7351,9817]
POLICIES={"archived":"全部 1361 张（历史）","keep":"前 1334 张","screened":"前 1334 张，忽略争议像素"}
AREAS={"validation":"南区验证","test":"北区测试"}
METHODS=[("dense_camera","camera","仅相机 · 整图"),("measured","camera","仅相机 · 实测点位置"),("measured","joint","相机加当前点云 · 实测点位置")]

def score_matrix(region,key,arm,policy):
    return 100*np.array([[r["miou"],*r["iou"]] for seed in SEEDS
             for r in [region[key][f"{seed}/{policy}_{arm}"]]])

def table(headers, rows):
    def tr(tag,values):
        return "<tr>"+"".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in values)+"</tr>"
    return "<div class='scroll'><table><thead>"+tr("th",headers)+"</thead><tbody>"+"".join(tr("td",r) for r in rows)+"</tbody></table></div>"

def draw_curves():
    font="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if Path(font).exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=font).get_name()
    fig,axes=plt.subplots(1,2,figsize=(10.8,4.1),constrained_layout=True)
    for ax,arm,title in zip(axes,("camera","joint"),("仅相机","相机加当前点云")):
        for policy,color,label in [("keep","#2864a2","前 1334 张"),("screened","#a84719","另忽略争议像素")]:
            data=[]
            for seed in SEEDS:
                with (HERE/"runs"/str(seed)/"epochs.csv").open() as f:
                    data.append([float(r[policy+"_"+arm]) for r in csv.DictReader(f)])
            arr=np.asarray(data);x=np.arange(1,81)
            ax.fill_between(x,arr.min(0),arr.max(0),color=color,alpha=.15)
            ax.plot(x,arr.mean(0),color=color,label=label,linewidth=1.8,linestyle="-" if policy=="keep" else "--")
        ax.set(xlabel="训练轮次",ylabel="按类别加权的交叉熵",title=title,xlim=(1,80))
        ax.grid(axis="y",alpha=.2);ax.legend(frameon=False)
    fig.savefig(HERE/"三种子训练曲线.png",dpi=180);plt.close(fig)

def main():
    scores=read("留出评分.json")["regions"];audit=read("时序核验.json");receipt=read("重标包签收.json")
    verification=read("交付核验.json")
    queued=[json.loads(v) for v in (HERE/"待重标排除清单.jsonl").read_text().splitlines()]
    active=[json.loads(v) for v in (HERE/"当前训练清单.jsonl").read_text().splitlines()]
    missing={r["session"] for r in queued}-{r["session"] for r in active}
    assert len(missing)==3 and sum(r["session"] in missing for r in queued)==24
    draw_curves()
    tables=[];delta_rows=[];paired={};numeric={}
    for r_key,area in AREAS.items():
        region=scores[r_key];paired[r_key]={};numeric[r_key]={}
        lines=[]
        for support,arm,method in METHODS:
            matrices={p:score_matrix(region,support,arm,p) for p in POLICIES}
            numeric[r_key][method]={p:m.mean(0).tolist() for p,m in matrices.items()}
            for policy,data in matrices.items():
                lines.append([method,POLICIES[policy],*[f"{x:.2f}" for x in data.mean(0)]])
            paired[r_key][method]={}
            for name,after,before in [("仅剔除 27 张","keep","archived"),("再忽略争议像素","screened","keep")]:
                dif=matrices[after]-matrices[before]
                paired[r_key][method][name]=dict(mean=dif.mean(0).tolist(),per_seed=dif.tolist())
                delta_rows.append([area,method,name,*[f"{x:+.2f}" for x in dif[:,0]],f"{dif[:,0].mean():+.2f}"])
        tables.append(f"<h3>{area}，{region['frames']} 帧</h3><p>整图有效标注 {sum(region['support_dense']):,} 个像素，其中 {sum(region['support_measured']):,} 个位置有当前实测点。</p>"+
                      table(["评分范围","训练标签","mIoU (%)",*[n+" IoU (%)" for n in NAMES]],lines))
    detail=dict(order=["mIoU",*NAMES],units="百分比或百分点",seeds=SEEDS,results=numeric,paired=paired)
    (HERE/"配对与四类IoU.json").write_text(json.dumps(detail,indent=2,ensure_ascii=False),encoding="utf-8")
    hist=verification["previous_dense_training"]
    n_pixels=sum(audit["quarantined_by_class"]);total=sum(audit["original_labeled_by_class"])
    audit_table=table(["训练标注计数",*NAMES],[[caption,*[f"{x:,}" for x in audit[key]]] for caption,key in [
        ("原有有效像素","original_labeled_by_class"),("暂时忽略","quarantined_by_class"),("清理后有效像素","retained_by_class")]])
    previews=[]
    for ex in audit["examples"]:
        a,b,c=ex["a"],ex["b"],ex["count"]
        name=f"时序复核样例/{a:04d}_{b:04d}.jpg"
        previews.append(f"<figure><a href='{name}'><img loading='lazy' src='{name}' alt='第 {a}、{b} 张原图及标签'></a><figcaption>第 {a} → {b} 张 · {c:,} 个对应位置</figcaption></figure>")
    logs=" · ".join(f"种子 {s} <a href='runs/{s}/steps.csv'>逐批</a> / <a href='runs/{s}/epochs.csv'>逐轮</a>" for s in SEEDS)
    north=numeric["test"]["仅相机 · 整图"]
    doc=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>训练标注核查与分割对照</title><style>
body{{margin:30px auto 64px;padding:0 18px;max-width:1160px;color:#21352d;font:16px/1.65 system-ui,'Noto Sans CJK SC',sans-serif}}h1,h2,h3{{line-height:1.3}}h1{{font-size:32px}}h2{{margin-top:34px}}p{{max-width:90ch}}a{{color:#19614d}}.scroll{{overflow:auto}}table{{border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap;margin:10px 0 20px;font-size:14px;border-top:2px solid #314a41;border-bottom:2px solid #314a41}}th{{border-bottom:1px solid #75867f}}td,th{{padding:6px 10px;text-align:right}}td:first-child,th:first-child,td:nth-child(2){{text-align:left}}.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,310px),1fr));gap:18px}}figure{{margin:0}}img{{width:100%;height:auto}}figcaption{{font-size:14px}}.chart{{max-width:890px}}</style>
<main><h1>训练标注核查与分割对照</h1>
<p>当前训练池为图册第 1–1334 张。第 1334 张 S21 仅在局部标注不可通行区。第 1335–1361 张在 Jetson 桌面等待重标。
<a href="AutoHar_训练集重标_1335-1361.zip">重标包</a> · <a href="当前训练清单.jsonl">当前训练清单</a> · <a href="待重标排除清单.jsonl">排除清单</a></p>
<h2>训练数据</h2><p>按同一录制内的相机采样时刻排序，检查不超过 5 秒的相邻训练帧。候选 {audit['eligible_pairs']:,} 对，其中 {audit['tracked_pairs']} 对有足够的可靠对应。{audit['one_sided_pairs']} 对出现仅一侧有标注，沿用该侧的有效标注。{audit['different_pairs']} 对存在两侧类别不同且连续的区域，涉及 {audit['frames_masked']} 张图。清理版仅把匹配到的两侧争议位置暂设为 255，合计 {n_pixels:,} 个，占原有效标注的 {100*n_pixels/total:.3f}%。</p>
<p>对应关系使用双向光流。5 × 5 像素邻域须有二维纹理，前后往返误差至多 0.6 工作像素，局部 RGB 平均绝对差至多 7/255，位移至多 45 像素。每对至少 1200 个对应位置，剔除标签边缘两像素，仅将同一对类别且连续达到 48 个像素的冲突列入清理。未可靠匹配的位置未获跨帧核实，遮挡、运动或收割进度也可造成真实变化。</p>
{audit_table}<p><a href="相邻帧核对明细.jsonl">逐对明细</a> · <a href="时序核验.json">核验计数</a> · <a href="训练监督">清理后 416 × 320 标注</a></p>
<h2>剔除问题帧后，分割怎样变化</h2><p>固定同一冻结的 DINOv2-S/14 图像特征、父类分类头、三个种子、每轮 42 次更新、每帧 128 个采样位置。所有头在有人工类别和实测回波的位置接受监督。仅相机模型的整图分数覆盖全部有效人工标注像素；相机加点云模型只在具有当前实测回波的位置评分。每个区域分别累计混淆矩阵，再计算四类 IoU。表中均值按三个种子等权计算。</p>
<p>历史全量模型读取已锁定权重，新模型只读取当前训练池。第 1334 张每轮保持历史采样位置，清理掉的 27 个帧次用原冻结训练帧补齐。各训练方案固定第 80 轮，在新的南北评分之前锁定，以匹配历史补样实验。先前整图前融合和中融合每次训练均只有 1,333 张，见运行记录（{hist['pixel_early_fusion80']['selected_run_records']} 与 {hist['encoder_middle_fusion80']['selected_run_records']} 份）。</p>
{''.join(tables)}<h3>同种子 mIoU 配对差值（百分点）</h3>{table(['作业区','评分范围','训练改动',*map(str,SEEDS),'均值'],delta_rows)}
<p><a href="配对与四类IoU.json">各类均值、各类逐种子差值</a> · <a href="留出评分.json">各次评分及混淆矩阵</a> · <a href="权重锁定.json">权重清单</a></p>
<h2>训练曲线</h2><p>实线与虚线表示两种新训练监督。色带覆盖三个种子的逐轮最小值和最大值。</p><img class="chart" src="三种子训练曲线.png" alt="按相机输入和相机加点云展示每种数据处理方式的训练损失"><p>{logs}</p>
<h2>相邻帧实图</h2><p>按连续冲突位置数列出前 12 对。上排为原图，下排为人工标签，粉红线圈出候选争议区域。黄为未收割作物，蓝为道路，绿为已收区，紫为不可通行区。第 647、648 张显示了沟状区域在两帧间由紫变蓝。</p><div class="gallery">{''.join(previews)}</div>
<h2>总结</h2><p>删去末尾 27 张，北区仅相机整图 mIoU 从 {north['archived'][0]:.2f}% 降至 {north['keep'][0]:.2f}%，道路 IoU 从 {north['archived'][2]:.2f}% 降至 {north['keep'][2]:.2f}%。再忽略前 1334 张中筛出的争议像素，整图 mIoU 为 {north['screened'][0]:.2f}%。27 张中有 24 张来自三个随剔除而退出训练的录制段。现有对照同时改变了场景覆盖和所用标签。待人工重标后，在相同 1361 张原图、采样和训练预算下复测，才能判断改正这些标签能带来多少提升。</p></main></html>"""
    (HERE/"标注核查与训练对照.html").write_text(doc,encoding="utf-8")

if __name__=="__main__":
    main()
