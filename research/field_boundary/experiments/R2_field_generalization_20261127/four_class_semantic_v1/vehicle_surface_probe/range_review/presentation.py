"""Build the range-first sections of the existing southern distribution report."""
from html import escape
import json
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
F = {"hag_m": "离地高度（m）", "roughness_m": "去坡度粗糙度（m）", "reflectivity": "单点反射强度",
     "reflectivity_mean": "邻域平均反射强度", "reflectivity_std": "邻域反射强度标准差",
     "range_m": "测距（m）", "vehicle_z_m": "车体高度（m）", "density_per_m2": "点密度（点/m²）",
     "ground_z_m": "估计地面高度（m）", "ground_fit_rmse_m": "地面拟合残差（m）", "ground_support_cells": "地面支持网格数"}
G = {"crop": "未收割作物", "road": "道路", "harvested": "已收区", "blocked": "不可通行区",
     "road_camera_road": "真道路判为道路", "blocked_camera_road": "不可通行区误判为道路",
     "blocked_camera_blocked": "不可通行区判对"}
QA, QB = "road_camera_road", "blocked_camera_road"
ARMS = {"camera": "仅相机", "lidar": "仅点云", "joint": "相机＋点云"}


def read(name):
    return json.loads((OUT / name).read_bytes())


def fmt(val, key):
    if val is None:
        return "—"
    places = 4 if key.endswith("_m") else 3
    return f"{val:.{places}f}".rstrip("0").rstrip(".").replace("-", "−")


def band(group, key, bounds):
    if not group["valid"]:
        return "—"
    return " 至 ".join(fmt(group[q], key) for q in bounds)


def table(headers, rows, caption=""):
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    cap = "<caption>" + caption + "</caption>" if caption else ""
    return ('<div class="range-scroll"><table>' + cap + "<thead><tr>" +
            "".join("<th>" + title + "</th>" for title in headers) + "</tr></thead><tbody>" + body +
            "</tbody></table></div>")


def detail(label, content):
    return "<details><summary>" + label + "</summary>" + content + "</details>"


def complete_feature_table(summary, feature):
    rows = []
    for g, name in G.items():
        p = summary[feature]["groups"][g]
        rows.append([name, f'{p["valid"]:,}', f'{p["unavailable"]:,}',
                     *[fmt(p[k], feature) for k in ("min", "p01", "p05", "p25", "p50", "p75", "p95", "p99", "max")]])
    return table(["组别", "有效点", "指标缺失", "最小", "P1", "P5", "P25", "P50", "P75", "P95", "P99", "最大"], rows)


def class_section(data):
    c = data["cohorts"]["all"]["summary"]
    fields = ["hag_m", "roughness_m", "reflectivity", "reflectivity_mean"]
    lines = []
    for g in data["class_order"]:
        cells = [G[g]]
        for k in fields:
            p = c[k]["groups"][g]
            cells.append(band(p, k, ("min", "max")) + "<br><small>" + band(p, k, ("p05", "p95")) + "</small>")
        lines.append(cells)
    all_details = "".join(detail(name, complete_feature_table(c, k)) for k, name in F.items())
    same = data["cohorts"]["dual"]["summary"]
    dual_details = "".join(detail(F[k], complete_feature_table(same, k)) for k in F)
    roads, harvested = (c["roughness_m"]["groups"][g] for g in ("road", "harvested"))
    return ['<section id="class-ranges"><h2>四类地表的实测范围</h2>',
        f'<p>南区 {data["frames"]} 帧中，{data["frames_with_support"]} 帧提供了 {data["southern_measured_labeled"]:,} 个同时有激光点和人工标注的位置。每个单元格上行为观测到的最小值至最大值，下行为第 5 至第 95 百分位（中间 90%）。每个工作像素最多计一次，拟合失败的点仅从对应指标中剔除。</p>',
        table(["人工类别", *[F[k] for k in fields]], lines),
        '<figure><a href="range_review/four_class_ranges.png"><img src="range_review/four_class_ranges.png" alt="四类离地高度、粗糙度和反射强度的最小值、最大值及中间九成区间"></a></figure>',
        f'<p>道路粗糙度中位数为 {roads["p50"]:.3f} 米，低于已收区的 {harvested["p50"]:.3f} 米。到第 95 百分位，道路达到 {roads["p95"]:.3f} 米，高于已收区的 {harvested["p95"]:.3f} 米。两类的大小顺序随所看的分位而变。</p>',
        '<p>离地高度相对估计的局部地面，负值表示点低于该平面。反射强度为设备记录值。去坡度粗糙度为约 1 米邻域内所有可见回波到拟合平面的竖直残差均方根。所有范围均取自标准化和裁剪前的有效读数。</p>',
        detail("查看 11 项指标的完整分位数、有效点数与缺失数", all_details),
        detail("查看两类同帧出现的 150 帧子集", dual_details), '</section>']


def tail_section(source, neighborhoods):
    q = neighborhoods
    n, m = q["road_tail_points"], q["valid_labeled_road"]
    w = q["witness"]
    h = w["representative_label_counts"]
    interior = source["annotation_zones"]["interior"]["roughness_m"]["groups"]["road"]
    return ['<section id="neighborhood"><h2>道路粗糙度的高值来自哪里</h2>',
        f'<p>在 {m:,} 个粗糙度有效的真道路位置中，{100*q["with_other_class"]/m:.2f}% 的 1 米邻域还测到其他已标注类别。以道路第 95 百分位 {q["roughness_p95_m"]:.4f} 米为界，高值组共有 {n:,} 个位置（包含并列），其中 {q["with_other_class_in_tail"]:,} 个、即 {100*q["with_other_class_in_tail"]/n:.2f}% 的邻域测到其他类别。中心周围 7×7 个图像像素都标为道路时，粗糙度第 95 百分位仍有 {interior["p95"]:.4f} 米。图像标注内部与三维邻域覆盖的范围不同。</p>',
        table(["道路点的米制邻域", "粗糙度有效点", "最小值（m）", "P5", "P50", "P95", "最大值（m）"],
              [[label, f'{q["groups"][key]["n"]:,}', *[fmt(x, "roughness_m") for x in q["groups"][key]["roughness_quantiles_m"]]]
               for key, label in (("other_label_observed", "含其他已标注类别"), ("only_road_among_labeled", "有标注的代表点全为道路"))]),
        f'<p>最大值样本的中心点标为道路。原始邻域有 {w["native_visible_returns"]} 个回波，{h[1]} 个处于道路标注、{h[3]} 个处于不可通行区标注、{h[4]} 个未标注。从原始 XYZ 重新拟合得到 {w["raw_plane_rms_m"]:.4f} 米，与缓存一致。这里的读数包含多种表面的高度差。类别来自可见代表点投影处的人工标注，检查邻域时才使用。</p>',
        '<figure><a href="range_review/maximum_road_roughness.png"><img src="range_review/maximum_road_roughness.png" alt="道路最大粗糙度样本的相机原图、带人工类别的投影与车体系高度侧视图"></a></figure></section>']


def errors_section(source):
    entries = ['<section id="errors"><h2>哪些地表指标能区分相机报为道路的两组点</h2>',
        '<p>固定种子 2411，比较相机判对的真道路与相机报成道路的不可通行区。表中区间取各组原始有效值；最后一列用判对道路的 P5–P95 作参照，计数误报组有多少有效点落入该区间（含端点）。</p>']
    for cohort in ("all", "dual"):
        item = source["cohorts"][cohort]
        t = []
        for k in source["histogram_width"]:
            d = item["summary"][k]
            row = [F[k]]
            for group in (QA, QB):
                v = d["groups"][group]
                row.extend([band(v, k, ("min","max")), band(v, k, ("p05","p95")), f'{v["valid"]:,}'])
            row.append(f'{100*d["pairs"][QA+"__"+QB]["fraction_second_in_first_p05_p95"]:.1f}%')
            t.append(row)
        tab = table(["指标", "真道路全距", "真道路 P5–P95", "真道路有效点", "误报全距",
                     "误报 P5–P95", "误报有效点", "误报落入真道路 P5–P95"], t)
        image = (f'<figure><a href="range_review/feature_cdf_{cohort}.png">'
                 f'<img loading="lazy" src="range_review/feature_cdf_{cohort}.png" alt="五项地表指标在全范围及道路常见区间内的累计分布"></a>'
                 '<figcaption>每条曲线按本组有效点数归一化。右列放大左图横轴，纵轴保留全部有效点作分母。</figcaption></figure>')
        if cohort == "all":
            entries += [tab, image]
        else:
            entries.append(detail("同帧有道路和不可通行区的 150 帧 · 区间与曲线", tab + image))
    adj = source["cohorts"]["all"]["matched"]
    pair = QA + "__" + QB
    entries.append(f'<p>在距离和点密度相当的层内，按两组有效点数的较小者加权，误报点的粗糙度有 {100*adj["roughness_m"][pair]["fraction_second_in_first_p05_p95"]:.1f}% 落在判对道路的中间 90% 范围，邻域平均反射强度的对应比例为 {100*adj["reflectivity_mean"][pair]["fraction_second_in_first_p05_p95"]:.1f}%。邻域平均强度对这两组的区分更明显。该比较只使用了种子 2411 的相机误报样本。</p>')
    tab = table(["指标", "有共同数据的层数", "加权直方图重叠", "同层内误报落入真道路 P5–P95",
                 "同层内误报点数值更大的概率（平局计半）"], [
           [F[k], str(v["common_strata"]), f'{v["histogram_overlap"]:.3f}',
            f'{100*v["fraction_second_in_first_p05_p95"]:.1f}%', f'{100*v["prob_second_larger_half_ties"]:.1f}%']
           for k, pairs in adj.items() for v in [pairs[QA+"__"+QB]]])
    entries += [detail("匹配距离和点密度以后", "<p>在每层独立计算量值，再按两组有效点数的较小者加权。直方图重叠为两组共有的概率质量，分箱宽度见原始数据。</p>" + tab)]
    sessions = []
    for s, item in source["sessions"].items():
        d = item["summary"]["roughness_m"]["groups"]
        sessions.append([escape(s), str(item["frames"]), *[f'{d[g]["valid"]:,}' for g in (QA,QB)],
                         *[band(d[g], "roughness_m", ("p05","p95")) for g in (QA,QB)]])
    entries += [detail("逐录包的粗糙度区间", table(["南区录包", "帧数", "判对道路有效点", "误报有效点",
                                                    "判对道路 P5–P95（m）", "误报 P5–P95（m）"], sessions)), '</section>']
    return entries


def operating_section(scores):
    headings = ["道路召回目标", *[x+"误报率" for x in ARMS.values()], "联合减相机（百分点）"]
    tables = {}
    for name, cohort in scores["cohorts"].items():
        runs = cohort["runs"]
        summary, detail_rows = [], []
        for k, label in (("0.80","80%"), ("0.90","90%"), ("0.95","95%"), ("camera_default_recall", "同种子相机默认召回")):
            rates = {}
            for arm in ARMS:
                points = [r[arm]["operating_points"][k] for r in runs.values()]
                rates[arm] = mean(p["blocked_as_road_rate"] for p in points)
            summary.append([label, *[f"{rates[arm]*100:.2f}%" for arm in ARMS],
                            f'{100*(rates["joint"]-rates["camera"]):+.2f}'])
            for seed, methods in runs.items():
                pts = [methods[arm]["operating_points"][k] for arm in ARMS]
                detail_rows.append([label, str(seed), *[f'{100*p["blocked_as_road_rate"]:.2f}%' for p in pts],
                                    f'{100*(pts[2]["blocked_as_road_rate"]-pts[0]["blocked_as_road_rate"]):+.2f}'])
        tables[name] = table(headings, summary) + detail("逐种子配对结果", table([headings[0], "种子", *headings[1:]], detail_rows))
    return ['<section id="equal-recall"><h2>相同道路召回率下的不可通行区误报</h2>',
        '<p>道路得分取道路输出减去其余三类的最高输出。每个方法、种子分别按真道路得分排序，选取达到目标召回所需的阈值，并纳入同分点。误报率的分母为全部有实测标注的不可通行位置。下表为三个种子的算术均值。</p>',
        tables["all"], detail("同帧双类子集单独比较", tables["dual"]),
        '<p>这项事后比较在南区验证数据上读取操作点，用于比较排序能力。原九组权重与原四分类默认判定均已复核。新作业区的部署阈值仍需独立验证。</p></section>']


def elevation_section():
    data = read("elevation_check.json")
    road, cut = (data["classes"][k]["scopes"] for k in ("road", "harvested"))
    all_road, far = road["all"], road["far_and_off_level"]
    high = all_road["n_above_all_class_p95"]
    unknown_tail = road["height_unknown"]["n_above_all_class_p95"]
    def row(label, key):
        r, c = road[key], cut[key]
        return [label, f'{r["n"]:,}', fmt(r["roughness_m"][3], "roughness_m"),
                f'{c["n"]:,}', fmt(c["roughness_m"][3], "roughness_m"),
                f'{r["n_above_all_class_p95"]:,}', f'{100*r["n_above_all_class_p95"]/high:.2f}%']
    headers = ["纳入位置", "道路位置数", "道路 P95（m）", "已收区位置数", "已收区 P95（m）",
               "全区道路高值落在此组的数量", "占全部道路高值"]
    main = [row(label, key) for label, key in (("全部", "all"), ("高差可估计", "height_known"),
            ("仅高差在 ±0.20 m 内", "level"), ("小于 10 m 且高差在 ±0.20 m 内", "near_and_level"),
            ("至少 20 m 且高差超出 ±0.20 m", "far_and_off_level"),
            ("高差可估计，剔除上一行", "known_excluding_far_and_off_level"), ("高差未知", "height_unknown"))]
    cross = [row(distance + "，" + height, d + "_" + h)
             for d, distance in (("under10","小于 10 m"),("10to20","10 至不足 20 m"),("20plus","至少 20 m"))
             for h, height in (("below","低于 −0.20 m"), ("level","±0.20 m 内"),
                              ("above","高于 +0.20 m"), ("unknown","高差未知"))]
    matched = data["matched_frame_range_elevation"]
    combos = []
    for key, name in (("known", "全部已知高差"),("at_level","地面高差在 ±0.20 m 内"),
                      ("near_at_level","小于 10 m 且同高"),("middle_at_level","10 至不足 20 m 且同高"),
                      ("far_at_level","至少 20 m 且同高")):
        m = matched[key]
        combos.append([name, str(m["common_frames"]), str(m["common_cells"]), f'{m["matched_mass_each"]:,}',
                       *[fmt(m["classes"][c]["weighted_roughness_m"][3], "roughness_m") for c in ("road","harvested")]])
    flatten = data["classes"]["road"]["subtract_local_ground"]["all"]["all_returns"]
    return ['<section id="elevation"><h2>远处地面比车辆高或低，会抬高道路粗糙度吗</h2>',
            f'<p>用曝光时的姿态，以穿过履带接地中心的重力水平面为零，计算各点所在位置的估计地面高差。{data["validation_frames"]} 帧中 {data["frames_with_pose"]} 帧有对应姿态。道路的有效地面高差跨 {all_road["level_ground_m"][0]:.2f} 至 {all_road["level_ground_m"][-1]:+.2f} 米。远近采用雷达发射时斜距。±0.20 米为本次诊断取的同高区间。</p>',
            f'<p>道路高值按全区道路粗糙度第 95 百分位 {all_road["roughness_m"][3]:.4f} 米划定，含并列。{high:,} 个高值中，{far["n_above_all_class_p95"]:,} 个同时满足至少 20 米和已知地面高差超出 ±0.20 米。另有 {unknown_tail:,} 个高值的地面高差未知。{road["10to20_level"]["n_above_all_class_p95"]:,} 个位于 10 至不足 20 米且地面高差在 ±0.20 米内。各组道路与已收区的第 95 百分位分别重算。</p>',
            table(headers, main), detail("展开距离与正负高差的全部交叉分组", table(headers, cross)),
            '<h3>按同一帧、距离档和高差档匹配道路与已收区</h3>',
            '<p>保留同一帧同一分档中两类都有实测位置的情况。每档两类都按点数较少的一类加权，再从加权分布读取第 95 百分位。共同帧和两类在各档的权重完全相同。</p>',
            table(["共同范围", "共同帧", "共同分档数", "各类权重总和", "道路 P95（m）", "已收区 P95（m）"], combos),
            f'<p>原粗糙度来自每个 1 米邻域内的拟合平面残差。给整片回波统一升高或降低 1 米，或叠加平面坡度，重算道路和已收区时误差均小于 0.000001 米。此外，在邻域内每个回波都有地面估计的 {flatten["n"]:,} 个道路位置上，对完全相同的实测回波逐点扣除所在处的估计地面高度后，道路第 95 百分位从 {flatten["raw_m"][3]:.4f} 变为 {flatten["after_ground_subtraction_m"][3]:.4f} 米。估计地面仍有误差，1 米内的折坡、路坎和不同物体可共同影响残差。</p>',
            '<p><a href="range_review/elevation_check.json">各组极值及分位数、不同距离与高差阈值、同帧匹配及逐点扣地面复算</a> · <a href="layer_ablation80/近地表与上方结构消融.html">分开计算近地表起伏与上方结构后的配对重训成绩</a></p></section>']


def sections():
    data = read("feature_ranges.json")
    neighborhood = read("road_neighborhood.json")
    scores = read("road_operating_points.json")
    return ['<style>.range-scroll{overflow:auto}.range-scroll td,.range-scroll th{white-space:nowrap}.range-scroll small,figcaption{color:#4c6570}section{border-top:1px solid #c8ccc7;margin-top:24px;padding-top:6px}figure{margin:15px 0}figure img{display:block;max-width:100%;height:auto}figure a{display:inline-block}nav a{display:inline-block;margin-right:20px}summary{color:#19596f}tr:hover{background:#eaf0ed}</style>',
            '<nav aria-label="分布报告章节"><a href="#class-ranges">四类实测范围</a><a href="#elevation">车地高差与距离</a><a href="#neighborhood">道路粗糙度高值</a><a href="#errors">相机误报的分布</a><a href="#equal-recall">同召回率对照</a></nav>',
            *class_section(data), *elevation_section(), *tail_section(data, neighborhood), *errors_section(data), *operating_section(scores),
            '<p><a href="range_review/feature_ranges.json">全部极值、分位数与样本坐标</a> · <a href="range_review/road_neighborhood.json">原始回波邻域复核</a> · <a href="range_review/road_operating_points.json">阈值、计数、精确率与排序面积</a></p>']
