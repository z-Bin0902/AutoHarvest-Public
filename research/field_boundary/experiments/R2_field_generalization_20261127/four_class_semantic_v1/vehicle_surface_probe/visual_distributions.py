"""Validation feature distributions in the operating data and the camera error stratum."""
from html import escape
from os import getpid
from PIL import Image, ImageDraw

from diagnose_inputs import HERE, read
from range_review.presentation import sections
from visual_surfaces import font, BG, INK, MUTED


FEATURES = {"hag_m":"离地高度（米）", "roughness_m":"去坡度粗糙度（米）",
            "reflectivity":"设备反射率", "reflectivity_mean":"邻域平均反射率"}
GROUPS = {"road":"真道路", "blocked":"真不可通行", "road_camera_road":"真道路 → 道路",
          "blocked_camera_road":"真不可通行 → 道路", "blocked_camera_blocked":"真不可通行 → 不可通行"}
COLORS = ["#2a7195","#a24476","#2a7195","#ba7044","#a24476"]
PAIRS = {"road__blocked": "真道路与真不可通行", "road_camera_road__blocked_camera_road": "相机均判为道路的两类"}


def fmt(x,k):
    return "—" if x is None else (f"{x:.3f}" if k.endswith("_m") else f"{x:.1f}")


def charts(cohort, data):
    name = "南区全部验证帧" if cohort=="all" else "道路与不可通行区同帧有实测标注的子集"
    canvas = Image.new("RGB",(1500,1060),BG)
    d = ImageDraw.Draw(canvas)
    d.text((30,16),name,font=font(31,True),fill=INK)
    d.text((30,66),f'{data["frame_count"]} 帧   ·   线段为第 25–75 百分位，圆点为中位数。箭头从人工类别指向仅相机模型的预测。',font=font(19),fill=MUTED)
    for idx,(feature,title) in enumerate(FEATURES.items()):
        col,row = idx%2,idx//2
        x0,y0 = 30+col*745,127+row*462
        d.text((x0,y0),title,font=font(26,True),fill=INK)
        report = data["all_points"][feature]["groups"]
        lo=min(report[k]["q25"] for k in GROUPS)
        hi=max(report[k]["q75"] for k in GROUPS)
        span=hi-lo if hi>lo else 1
        lo,hi = lo-.07*span,hi+.07*span
        l,r=x0+220,x0+436
        def sx(v):
            return l+(r-l)*(v-lo)/(hi-lo)
        d.text((x0+465,y0+47),"中位数 [Q1, Q3]",font=font(17),fill=MUTED)
        d.text((x0+634,y0+47),"有效点",font=font(17),fill=MUTED)
        for i,(k,label) in enumerate(GROUPS.items()):
            y=y0+93+45*i
            item=report[k]
            d.text((x0,y-14),label,font=font(18),fill=INK)
            v1,v2,v3=[sx(item[q]) for q in ("q25","median","q75")]
            d.line((l,y,r,y),fill="#d6d8d2",width=1)
            d.line((v1,y,v3,y),fill=COLORS[i],width=5)
            for v in (v1,v3):
                d.line((v,y-6,v,y+6),fill=COLORS[i],width=2)
            d.ellipse((v2-5,y-5,v2+5,y+5),fill=COLORS[i])
            text = f'{fmt(item["median"],feature)} [{fmt(item["q25"],feature)}, {fmt(item["q75"],feature)}]'
            d.text((x0+455,y-12),text,font=font(14),fill=INK)
            d.text((x0+631,y-12),f'{item["valid"]:,}',font=font(15),fill=INK)
        y=y0+320
        d.text((x0,y),"距离和点密度分层匹配后，直方图重叠系数",font=font(18,True),fill=INK)
        for i,(p,label) in enumerate(PAIRS.items()):
            score=data["matched"][feature][p]["histogram_overlap"]
            d.text((x0,y+36+29*i),f"{label}   {score:.3f}",font=font(17),fill=MUTED)
    d.text((30,1020),"系数为同层归一化直方图共享的概率质量（0–1），随分箱而变。高度和粗糙度仅纳入各自拟合有效点。",font=font(17),fill=MUTED)
    canvas.save(HERE / f"visual_distributions_{cohort}.png")


def page(result):
    density=result["density"]["density_tertiles_per_m2"]
    parts=['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
    '<title>南区地表分布与道路误判</title><style>body{max-width:1450px;margin:25px auto;padding:0 15px;font:16px/1.55 sans-serif;color:#172c35;background:#f6f5ef}img{max-width:100%;height:auto}details{margin:12px 0}summary{cursor:pointer}table{border-collapse:collapse;margin:12px 0;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #c8ccc7;padding:6px 15px;text-align:right}td:first-child,th:first-child{text-align:left}a{color:#126080}</style>',
    '<h1>南区地表分布与道路误判</h1><p><a href="visual_index.html">查看同位置地表与三种模型预测</a></p>',
    f'<p>距离分为 &lt;10、10–&lt;20、≥20 米。点密度以 1,333 张训练帧的全部实测点为准，按 {density[0]:.2f} 和 {density[1]:.2f} 点/平方米分成三档。各层比较两类归一化直方图，再按两组有效点数的较小者加权。两种反射率均为设备量值。</p>']
    parts[3:3] = [*sections(), '<h2>四分位数与距离、密度分层</h2>']
    for cohort,title in [("all","全部验证帧"),("dual","双类同帧实测子集")]:
        data=result["cohorts"][cohort]
        parts.extend([f'<h2>{title}（{data["frame_count"]} 帧）</h2>',
             f'<a href="visual_distributions_{cohort}.png"><img alt="四项地表特征的中位数和四分位区间" src="visual_distributions_{cohort}.png"></a>'])
        for feature,label in FEATURES.items():
            parts.append(f'<details><summary>{escape(label)} · 查看九层同距离、同密度比较</summary>')
            parts.append('<table><thead><tr><th>距离 / 密度</th><th>真道路<br>有效点 / 中位数 [Q1, Q3]</th><th>真不可通行<br>有效点 / 中位数 [Q1, Q3]</th><th>不可通行被相机判道路<br>有效点 / 中位数 [Q1, Q3]</th><th>两真类<br>重叠系数</th><th>相机均判道路<br>重叠系数</th></tr></thead><tbody>')
            for i in range(9):
                km=["&lt;10","10–&lt;20","≥20"][i//3]
                den=["低","中","高"][i%3]
                obj=data["by_stratum"][str(i)][feature]
                cells=[f"{km} 米 / {den}"]
                for k in ("road","blocked","blocked_camera_road"):
                    s=obj["groups"][k]
                    cells.append(f'{s["valid"]:,} / {fmt(s["median"],feature)} [{fmt(s["q25"],feature)}, {fmt(s["q75"],feature)}]')
                for p in PAIRS:
                    v=obj["pairs"][p]
                    cells.append(f'{v["histogram_overlap"]:.3f}' if v else "—")
                parts.append("<tr>"+"".join("<td>"+v+"</td>" for v in cells)+"</tr>")
            parts.append("</tbody></table></details>")
    parts.append('<p>完整结果含各组有效计数、四分位距、分层重叠及带平局修正的排序概率。<a href="diagnose_distributions.json">下载数值</a> · <a href="diagnose_plan.json">抽样与统计规则</a></p></html>')
    destination = HERE / "visual_distributions.html"
    temporary = HERE / f".visual_distributions.{getpid()}.tmp"
    temporary.write_text("\n".join(parts), encoding="utf-8")
    temporary.replace(destination)


if __name__ == "__main__":
    result=read(HERE/"diagnose_distributions.json")
    for name,data in result["cohorts"].items():
        charts(name,data)
    page(result)
