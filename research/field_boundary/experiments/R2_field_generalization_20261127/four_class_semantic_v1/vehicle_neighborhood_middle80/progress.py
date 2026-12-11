"""Local auto-refreshing view with atomic copies of complete lines in the journals."""
import csv
from datetime import datetime, timezone
from html import escape
import io
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DEST=ROOT/"实时记录"
SEEDS=(2411,7351,9817)

def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def read(path, default):
    return json.loads(path.read_bytes()) if path.exists() else default

def table(head,rows):
    def row(values,tag):
        return "<tr>"+"".join(f"<{tag}>{x}</{tag}>" for x in values)+"</tr>"
    return "<div><table><thead>"+row(head,"th")+"</thead><tbody>"+"".join(row(r,"td") for r in rows)+"</tbody></table></div>"

def atomic_bytes(path, data):
    tmp=path.with_suffix(path.suffix+".part")
    tmp.write_bytes(data)
    tmp.replace(path)

def publish():
    DEST.mkdir(exist_ok=True)
    overview=[]; batches=[]; epochs=[]
    state=read(ROOT/"queue_state.json",{})
    for seed in SEEDS:
        folder=ROOT/"runs"/f"seed_{seed}"
        dest=DEST/f"seed_{seed}";dest.mkdir(exist_ok=True)
        live=read(folder/"live.json",{})
        history=read(folder/"history.json",{}).get("epochs",[])
        links=[]
        for name,target in (("steps.csv","逐批.csv"),("epochs.csv","逐轮.csv")):
            source=folder/name
            if not source.exists(): continue
            copy=dest/target
            if not copy.exists() or copy.stat().st_size!=source.stat().st_size:
                data=source.read_bytes()
                data=data[:data.rfind(b"\n")+1]
                if data:atomic_bytes(copy,data)
            if copy.exists():
                links.append(f'<a href="seed_{seed}/{target}">{target}</a>')
            if name=="steps.csv" and copy.exists():
                with copy.open("rb") as f:
                    header=f.readline().decode().strip().split(",")
                    start=f.tell();f.seek(0,2);pos=max(start,f.tell()-1800);f.seek(pos)
                    if pos>start:f.readline()
                    tail=f.read().decode()
                rr=list(csv.DictReader(io.StringIO(tail),fieldnames=header))[-5:]
                for r in rr:
                    batches.append([seed,r["epoch"],r["batch"],r["update"],r["frames_in_batch"],f'{float(r["batch_loss"]):.5f}',f'{float(r["epoch_loss_so_far"]):.5f}'])
        phase={"loading":"载入数据","training":"训练中","validating":"南区验证中","complete":"完成"}.get(live.get("phase"),"等待")
        overview.append([seed,phase,f"{len(history)} / 80",live.get("batch",0),f'{live.get("update",0):,}'," · ".join(links)])
        for v in history[-3:]:
            val=v["validation"]
            epochs.append([seed,v["epoch"],f'{v["train_loss"]:.5f}',f'{val["loss"]:.5f}',*[f"{100*x:.2f}" for x in (val["miou"],*val["iou"])]])
    content="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta http-equiv="refresh" content="12"><meta name="viewport" content="width=device-width,initial-scale=1"><title>车辆三维邻域中融合训练</title><style>body{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:30px auto;padding:0 18px;color:#1b3831}h1{font-size:25px}h2{font-size:18px}div{overflow:auto}table{width:100%;border-collapse:collapse;border-block:2px solid #28574d;font-variant-numeric:tabular-nums}thead{border-bottom:1px solid #526c62}td,th{text-align:right;padding:5px 9px;white-space:nowrap}a{color:#176454}</style><main><h1>车辆三维邻域中融合训练</h1>"""
    content+=f"<p>每轮 1,361 帧、171 批，随后验证南区全部 370 帧。记录时间 {escape(stamp())}。当前阶段为 {escape(state.get('phase','准备'))}。</p>"
    if state.get("error"): content+=f'<p>{escape(str(state["error"]))}</p>'
    content+=table(["种子","状态","已验证轮数","当前轮批次","有效更新","完整记录"],overview)
    if batches:content+="<h2>各训练最近 5 批</h2>"+table(["种子","轮","批","更新","帧数","批损失","本轮累计损失"],batches)
    if epochs:content+="<h2>各训练最近 3 轮</h2>"+table(["种子","轮","训练损失","南区损失","mIoU %","未收割 %","道路 %","已收 %","不可通行 %"],epochs)
    if (ROOT/"北区配对报告.html").exists():content+='<p><a href="../北区配对报告.html">北区四类 IoU、曲线与同屏视频</a></p>'
    atomic_bytes(DEST/"训练实况.html",(content+"</main></html>").encode())

if __name__=="__main__":
    publish()
