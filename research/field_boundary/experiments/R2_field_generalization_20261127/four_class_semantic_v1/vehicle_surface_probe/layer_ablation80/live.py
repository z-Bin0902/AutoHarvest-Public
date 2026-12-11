from pathlib import Path
import os

OUT = Path(__file__).resolve().parent


def update(stage, seed=None, epoch=0, batch=0, recent_steps=(), recent_epochs=()):
    seeds = (2411,7351,9817)
    charts = []
    for title, values in (("最近批次", recent_steps), ("最近轮次", recent_epochs)):
        if values:
            body = "".join("<tr>" + "".join(f"<td>{item}</td>" for item in row) + "</tr>" for row in values)
            charts.append(f"<h2>{title}</h2><table><tr><th>轮次</th><th>批次</th><th>原融合</th><th>近地表</th><th>近地表及上方结构</th></tr>{body}</table>")
    links = []
    for s in seeds:
        cells = [str(s)]
        for name,label in (("steps.csv","逐批损失"),("epochs.csv","逐轮损失")):
            p = Path("runs")/str(s)/name
            cells.append(f'<a href="{p}">{label}</a>' if (OUT/p).is_file() else "等待读数")
        links.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    status = f"种子 {seed} · 第 {epoch}/80 轮 · 第 {batch}/42 批" if seed else ""
    doc = ("""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>地面与障碍分层训练进度</title><style>body{font:16px/1.6 system-ui,sans-serif;max-width:900px;margin:32px auto;padding:0 16px;color:#213841}table{border-collapse:collapse}td,th{border-bottom:1px solid #c7d1d2;padding:6px 16px;text-align:right}a{color:#145a70}</style>""" +
           ('<meta http-equiv="refresh" content="5">' if stage != "训练完成" else "") +
           f"<h1>地面与上方结构分层训练</h1><p>{stage}　{status}</p>" +
           "<p>每批损失为按类别加权的交叉熵。各方法使用相同的图像和采样位置。</p>" +
           "<table><tr><th>种子</th><th>批次日志</th><th>轮次日志</th></tr>" + "".join(links) + "</table>" +
           "".join(charts) + "</html>")
    p = OUT/f".progress.{os.getpid()}.tmp"
    p.write_text(doc,encoding="utf-8")
    p.replace(OUT/"训练进度.html")
