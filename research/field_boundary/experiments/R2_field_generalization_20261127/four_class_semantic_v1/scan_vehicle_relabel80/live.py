"""Publish a local, auto-refreshing view of the real batch and epoch journals."""
import csv
import html
from collections import deque

from fusion_data import HERE, SEEDS, read, run_dir
from config import utc

TITLES = {"loading":"载入中", "training":"训练中", "validating":"南区验证中", "complete":"已完成"}


def table(headers, rows):
    def row(values, tag):
        return "<tr>" + "".join(f"<{tag}>{v}</{tag}>" for v in values) + "</tr>"
    return "<div class='scroll'><table><thead>" + row(headers, "th") + "</thead><tbody>" + "".join(
        row(values, "td") for values in rows) + "</tbody></table></div>"


def batch_tail(path):
    if not path.exists():
        return []
    with path.open("rb") as f:
        header = f.readline().decode().strip().split(",")
        start = f.tell()
        f.seek(0, 2)
        mark = max(start, f.tell() - 3300)
        f.seek(mark)
        if mark > start:
            f.readline()
        records = [s.decode() for s in f.readlines() if s.endswith(b"\n")]
    return [r for r in csv.DictReader(records, fieldnames=header) if r["batch_loss"]][-8:]


def publish():
    overview, batches, epochs = [], [], []
    for seed in SEEDS:
        for arm in ("F", "M"):
            folder = run_dir(arm, seed)
            group = f"{dict(F='前融合',M='中融合')[arm]} · {seed}"
            live = read(folder / "live.json") if (folder / "live.json").exists() else {}
            records = read(folder / "history.json")["epochs"] if (folder / "history.json").is_file() else []
            phase = TITLES.get(live.get("phase"), "等待")
            charts = []
            for name, filename in (("逐批 CSV","steps.csv"),("逐轮 CSV","epochs.csv")):
                if (folder / filename).exists():
                    charts.append(f'<a href="{folder.relative_to(HERE)}/{filename}">{name}</a>')
            overview.append([group, phase, f"{len(records)} / 80", f"{live.get('epoch',0)} / {live.get('batch',0)}",
                             f"{live.get('update',0):,}", " · ".join(charts)])
            if records:
                for v in records[-3:]:
                    val = v["validation"]
                    epochs.append([group,v["epoch"],f'{v["train_loss"]:.5f}',f'{val["loss"]:.5f}',
                                   *[f"{100*x:.2f}" for x in [val["miou"],*val["iou"]]]])
            if live and live.get("phase") != "complete":
                for r in batch_tail(folder / "steps.csv"):
                    batches.append([group, r["utc"], r["epoch"],r["batch"],r["update"],r["frames_in_batch"],
                                    f'{float(r["batch_loss"]):.5f}',f'{float(r["epoch_loss_so_far"]):.5f}'])
    state = read(HERE / "queue_state.json") if (HERE / "queue_state.json").exists() else {}
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="10"><title>前融合与编码器中融合 · 训练实况</title>
<style>body{font:15px/1.55 system-ui,sans-serif;color:#1b3035;max-width:1150px;margin:28px auto;padding:0 18px}
h2{margin:25px 0 9px;font-size:20px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;border-block:2px solid #28464a}
thead{border-bottom:1px solid #52696d}th,td{padding:6px 9px;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}
a{color:#096766}p{color:#405457}</style><main><h1>前融合与编码器中融合 · 训练实况</h1>
<p>前融合在首层卷积接入雷达，中融合在编码器第三级接入。两组共享当前 RGB、前帧教师概率和车体系雷达特征，包括同线差分、三维邻域以及有独立标记的近距补深度。每轮遍历 1,361 帧，仅有效且无已识别争议的像素参与损失，进行 171 次有效参数更新，再验证全部南区 370 帧。</p>"""
    page += "<p>记录时间 " + html.escape(utc()) + "（UTC）。每 10 秒刷新一次。</p>"
    if state.get("error"):
        page += "<p>训练队列需检查。" + html.escape(str(state["error"])) + "</p>"
    page += table(["组 · 种子","状态","已验证轮数","当前轮 / 批","有效更新","完整记录"], overview)
    if batches:
        page += "<h2>当前训练的最近 8 批</h2>" + table(["组 · 种子","UTC","轮","批","有效更新","帧","批损失","本轮累计损失"], batches)
    if epochs:
        page += "<h2>各次训练的最近 3 轮</h2>" + table(["组 · 种子","轮","训练损失","南区损失","mIoU %","未收割 %","道路 %","已收 %","不可通行 %"], epochs)
    page += "</main></html>"
    path = HERE / "训练实况.html"
    tmp = path.with_suffix(".part.html")
    tmp.write_text(page, encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    publish()
