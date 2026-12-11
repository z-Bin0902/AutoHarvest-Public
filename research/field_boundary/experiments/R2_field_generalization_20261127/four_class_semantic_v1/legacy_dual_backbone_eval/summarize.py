"""Pool verified frame confusion matrices for each explicitly identified support."""
from datetime import datetime, timezone
from html import escape

import numpy as np

from legacy_paths import HERE, PAPER, rows, read, save, sha

CLASS_NAMES = ["未收割作物", "道路", "已收区", "不可通行区"]
METRICS = {"point_fused": "融合头 · 共同标注点", "point_rgb": "图像辅助头 · 同一批点",
           "full_overlay": "实测位置写回 · 整图", "full_rgb": "图像辅助头 · 整图",
           "supported_fused": "融合头 · 实测支持像素", "supported_rgb": "图像辅助头 · 同一批像素"}
MODELS = {"single": "单帧", "temporal": "五帧", "single_matched": "单帧（五帧可用子集）"}
ROLES = {"validation": "南区验证", "test": "北区测试"}


def pack(records):
    assert records
    out = {}
    for key in METRICS:
        cm = sum(np.array(r["confusion"][key], dtype=np.int64) for r in records)
        assert cm.shape == (4, 4) and np.all(cm >= 0)
        counts = cm.sum(1)
        intersection = cm.diagonal()
        union = counts + cm.sum(0) - intersection
        iou = intersection / union
        assert np.isfinite(iou).all()
        out[key] = {"confusion": cm.tolist(), "class_support": counts.tolist(),
                    "total": int(cm.sum()), "iou": iou.tolist(), "miou": iou.mean().item()}
    for a, b in [("full_rgb", "full_overlay"), ("supported_fused", "supported_rgb"), ("point_rgb", "point_fused")]:
        assert out[a]["class_support"] == out[b]["class_support"]
    # Outside the supported pixels the adapted output equals the image auxiliary prediction.
    assert np.array_equal(np.subtract(out["full_overlay"]["confusion"], out["full_rgb"]["confusion"]),
                          np.subtract(out["supported_fused"]["confusion"], out["supported_rgb"]["confusion"]))
    return {"frames": len(records), "scores": out, "supported_fraction": out["supported_fused"]["total"]/out["full_rgb"]["total"]}


def describe(role):
    records = rows(role)
    results = {}
    by_variant = {}
    skipped = {}
    seal = read(HERE / "权重锁定.json")
    for variant in ("single", "temporal"):
        good = {}
        for row in records:
            sid = row["sample_id"]
            item = read(HERE / "frames" / variant / role / (sid + ".json"))
            assert item["sample_id"] == sid and item["role"] == role and item["session"] == row["session"]
            assert item["weights_sha256"] == seal["models"][variant]["sha256"]
            if item["status"] == "scored":
                good[sid] = item
            else:
                assert variant == "temporal" and item["status"] == "incomplete_five_frames"
                skipped[sid] = item["reason"]
        by_variant[variant] = good
        results[variant] = pack(good.values())
    assert len(by_variant["single"]) == len(records)
    assert len(by_variant["temporal"]) + len(skipped) == len(records)
    results["single_matched"] = pack([by_variant["single"][sid] for sid in by_variant["temporal"]])
    assert results["single"]["scores"]["full_rgb"]["class_support"] == read(
        PAPER / "camera_history_current_lidar80/targets" / (role + ".json"))["class_pixels"]
    for metric in METRICS:
        assert results["temporal"]["scores"][metric]["class_support"] == results["single_matched"]["scores"][metric]["class_support"]
    return {"manifest_frames": len(records), "five_frame_missing": skipped, "results": results}


def tables(data, scopes):
    header = "<tr>" + "".join(f"<th>{s}</th>" for s in ["数据集","模型","帧","输出与评分范围","mIoU",*CLASS_NAMES,"计分点或像素"]) + "</tr>"
    body = []
    for role, result in data.items():
        for variant, summary in result["results"].items():
            for m in scopes:
                item = summary["scores"][m]
                fields = [ROLES[role], MODELS[variant], str(summary["frames"]), METRICS[m],
                          *[f"{v*100:.2f}%" for v in [item["miou"], *item["iou"]]], f'{item["total"]:,}']
                body.append("<tr>" + "".join(f"<td>{escape(s)}</td>" for s in fields) + "</tr>")
    return "<table><thead>" + header + "</thead><tbody>" + "".join(body) + "</tbody></table>"


def main():
    stats = {role: describe(role) for role in ROLES}
    image_status = read(HERE / "image_cache/status.json")
    assert image_status["stage"] == "done" and image_status["current_ready"] == image_status["temporal_processed"] == 530
    assert image_status["temporal_complete"] == sum(r["results"]["temporal"]["frames"] for r in stats.values())
    camera_audit = read(HERE / "image_cache/verification.json")
    assert camera_audit["original_fixture"]["exact"] and read(HERE/"inference_parity.json")["all_exact"]
    assert read(HERE/"geometry_parity.json")["passed"]
    meta = dict(classes=CLASS_NAMES, class_ids=[0,1,2,3], ignore=255, confusion_axes=["true", "predicted"],
                transfer="frozen October validation-selected weights applied to November recordings",
                output_descriptions=METRICS, results=stats, seal_sha256=sha(HERE/"权重锁定.json"),
                audit_sha256=sha(HERE/"split_audit.json"), completed_utc=datetime.now(timezone.utc).isoformat())
    save(HERE / "迁移评估.json", meta)
    detail = []
    for role, stat in stats.items():
        valid = stat["results"]["temporal"]["frames"]
        count = stat["manifest_frames"]
        coverage = stat["results"]["single"]["supported_fraction"]
        detail.append(f"{ROLES[role]}有 {valid}/{count} 帧满足五帧条件；单帧全集的可见实测点覆盖有效标注像素的 {coverage:.2%}。")
        old = camera_audit["roles"][role]
        assert old["current"] == count and old["complete_five"] == valid
        same = old["penultimate_matches_audited_previous"]
        detail.append(f"完整五帧中有 {same}/{valid} 帧的最近历史图像与论文 A/B 输入一致。")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>十月双骨干权重在十一月作业区的迁移评估</title><style>
body{font:16px/1.55 system-ui,sans-serif;color:#182e29;max-width:1320px;margin:32px auto;padding:0 24px}
h1{font-size:2em}h2{font-size:1.35em;margin-top:28px}p{max-width:94ch}div{overflow:auto}
table{border-collapse:collapse;width:100%;font-size:.88rem;border-top:2px solid #28443b;border-bottom:2px solid #28443b}
th,td{white-space:nowrap;padding:7px 10px;text-align:right}th{background:#edf2ed;border-bottom:1px solid #466454}td:nth-child(-n+4),th:nth-child(-n+4){text-align:left}tr:nth-child(even){background:#f7f9f7}a{color:#175f48}</style><main>
<h1>十月双骨干权重在十一月作业区的迁移评估</h1>
<p>单帧版使用十月第 8 轮最佳权重，五帧版使用第 44 轮最佳权重。两者均从十月验证集锁定，直接应用于十一月南区验证和北区测试。两个版本分别由冻结的 DINOv2-S/14、图像头、Point Transformer Lite 和逐点融合头组成。</p>
<p>四类 IoU 由同一分区全部有效标注的混淆矩阵累计计算，再对四类等权取均值。五帧版要求同一相机连续五帧，帧间隔不超过 150 毫秒，各历史帧在当前帧接收时已到达。另列相同子集的单帧模型供配对查看。</p>"""
    html += "<p>" + "".join(detail) + "</p><p>五帧模型采用自身十月的采样节律，历史长度与论文 A/B 有别。A/B 的前帧另受 350 毫秒接收间隔门限约束。</p><p>本次使用论文冻结的 R2 相机—雷达外参。它与十月训练的外参有小幅平移和旋转差异，内参相同。此次迁移同时涉及新作业区和标定版本。</p>"
    html += "<h2>原网络的逐点输出</h2><p>融合头对每个实测点输出四类概率。保留全扫描中入选的点参与邻域编码，对所有分块投票，按共同视场内有有效标签的点计分。图像辅助头也在这些点对应的投影位置取预测。</p><div>" + tables(stats, ["point_fused","point_rgb"]) + "</div>"
    html += "<h2>按论文整图标注评分</h2><p>图像辅助头提供全图预测。为在论文的 416 × 320 网格上查看融合效果，另生成一张组合图，每个有实测支持的位置取最近可见点的融合类别，其他位置沿用图像头类别。几何选点只依赖投影与深度。组合图属于本次适配，原融合头直接输出逐点类别。两种读出来自同一已训练权重，其差值不能单独估计训练时添加雷达的因果增益。</p><div>" + tables(stats,["full_rgb","full_overlay"]) + "</div>"
    html += "<h2>只看有实测点覆盖的像素</h2><p>每个有效工作像素只计一次，直接采用论文的像素标注。本表可与逐点表分开解读，同一像素可能接收多个点，原生点标签也跳过标注边界附近的位置。</p><div>" + tables(stats,["supported_fused","supported_rgb"]) + "</div>"
    html += '<p>十月的 655 个训练帧和 124 个选模帧均落在论文训练侧，南北区帧均独立于这批历史模型的训练和选模输入。论文北区在此前方法开发中已多次评分。</p><p><a href="权重锁定.json">两份最佳权重及文件校验</a> · <a href="split_audit.json">划分与同源审计</a> · <a href="迁移评估.json">完整混淆矩阵、帧数与缺历史清单</a> · <a href="image_cache/verification.json">相机特征与五帧复核</a> · <a href="geometry_parity.json">点云几何复核</a> · <a href="inference_parity.json">与十月原验证程序逐格复核</a></p></main></html>'
    path=HERE/"双骨干迁移评估.html"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(html)
    tmp.replace(path)


if __name__ == "__main__":
    main()
