"""Select scenes by recording and ground truth, then render registered validation panels."""
import argparse
from collections import defaultdict
from functools import lru_cache
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import cm

from diagnose_inputs import HERE, BASE, H, W, read, rows, save, targets, inputs, digest


OUT = HERE / "visual_panels"
PALETTE = np.array([[235,174,56], [83,164,225], [74,170,116], [215,112,163]], dtype="u1")
PANEL_W, PANEL_H = 416, 320
BG, INK, MUTED = "#f6f5ef", "#172c35", "#49616b"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"


@lru_cache(maxsize=16)
def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size=size, index=2)


def crop_box(mask, flat):
    support = np.zeros((H, W), bool)
    support.ravel()[flat] = True
    w, h = 128, 96
    def windows(k):
        t = cv2.integral(np.uint8(support & (mask == k)))
        return t[h:, w:] - t[:-h, w:] - t[h:, :-w] + t[:-h, :-w]
    a, b = windows(1), windows(3)
    small = np.minimum(a, b)
    yy, xx = np.nonzero(small == small.max())
    total = (a+b)[yy, xx]
    yy, xx = yy[total == total.max()], xx[total == total.max()]
    distance = (2*xx + w-W)**2 + (2*yy + h-H)**2
    i = np.argmin(distance)
    x, y = int(xx[i]), int(yy[i])
    return [x, y, x+w, y+h], [int(a[y,x]), int(b[y,x])]


def selection():
    truth = targets()
    records = rows("validation")
    groups = defaultdict(lambda: {"all": [],"dual": []})
    for i, row in enumerate(records):
        with np.load(HERE / "terrain_cache" / (row["sample_id"]+".npz"), allow_pickle=False) as z:
            flat = z["flat"]
        y = truth[i].ravel()[flat]
        lists = groups[row["session"]]
        lists["all"].append(i)
        if (y == 1).any() and (y == 3).any():
            lists["dual"].append(i)
    chosen = {}
    for name, lists in sorted(groups.items()):
        for group, ix in lists.items():
            if not ix:
                continue
            ix.sort(key=lambda i: records[i]["camera_stamp_ns"])
            i = ix[(len(ix)-1)//2]
            rec = records[i]
            if i not in chosen:
                with np.load(HERE / "terrain_cache" / (rec["sample_id"]+".npz"), allow_pickle=False) as z:
                    box, support = crop_box(truth[i], z["flat"])
                chosen[i] = {"row": i, "sample_id": rec["sample_id"], "session": name, "selected_by": [],
                             "crop_xyxy": box,"road_and_blocked_support_in_crop": support}
            chosen[i]["selected_by"].append(group)
    result = {"input": "训练所得预测、地表特征值和对照成绩不参与筛选。",
              "plan_sha256": digest(HERE / "diagnose_plan.json"),
              "eligible_per_recording": {s:{k:len(v) for k,v in l.items()} for s,l in groups.items()},
              "samples": [chosen[k] for k in sorted(chosen)]}
    save(HERE / "visual_selection.json", result)
    return result


def checker(c1, c2):
    yy, xx = np.indices((H,W))
    return np.where(((xx//4 + yy//4)%2)[...,None], c1, c2).astype("u1")


def support_canvas():
    return checker((30,36,42), (37,44,50))


def feature_map(flat, geom, key, valid, cmap, low, high):
    canvas = support_canvas()
    values = geom[key]
    ok = (geom[valid] > 0) if valid else np.ones(len(flat), bool)
    out = canvas.reshape(-1,3)
    out[flat[~ok]] = [142,148,153]
    out[flat[ok]] = cm.get_cmap(cmap)(np.clip((values[ok]-low)/(high-low),0,1),bytes=True)[:,:3]
    return Image.fromarray(canvas)


def registered_panels(rgb, mask, flat, g, preds):
    gt = checker((120,119,111),(153,151,141))
    valid = mask < 4
    gt[valid] = PALETTE[mask[valid]]
    sup = support_canvas()
    sup.reshape(-1,3)[flat] = [214,227,234]
    panels = [("当前 RGB",Image.fromarray(rgb)),("人工标注", Image.fromarray(gt)),("几何实测支持",Image.fromarray(sup))]
    for key, valid, title, name, lo, hi in [
            ("hag_m","ground_valid","离地高度","cividis",-.2,1.0),
            ("roughness_m","roughness_valid","去坡度粗糙度","magma",0,.30),
            ("reflectivity",None,"设备反射率","viridis",0,255)]:
        panels.append((title, feature_map(flat,g,key,valid,name,lo,hi)))
    for key, title in [("camera","仅相机"),("lidar","仅点云"),("joint","相机＋点云")]:
        canvas = support_canvas()
        canvas.reshape(-1,3)[flat] = PALETTE[preds[key]]
        panels.append((title,Image.fromarray(canvas)))
    return panels


def draw_panel_grid(sample, panels, zoom, dest, serial):
    x0, y0, x1, y1 = sample["crop_xyxy"]
    outer, gap, top, pitch = 24, 17, 116, 376
    size = (2*outer+3*PANEL_W+2*gap,top+3*pitch-5)
    canvas = Image.new("RGB",size,BG)
    d = ImageDraw.Draw(canvas)
    d.text((outer,8), "南区地表与分割  /  " + ("局部放大" if zoom else "整幅对照"),font=font(29,True),fill=INK)
    d.text((outer+475,17),f"{serial:02d}   {sample['sample_id']}",font=font(17),fill=MUTED)
    d.text((outer,51),"颜色为类别；预测只在当前实测回波位置显示。",font=font(16),fill=MUTED)
    x = outer
    for label,color in zip(["未收割作物","道路","已收区","不可通行区","未标注（人工图）","无实测","地表拟合无效"],
                           [*PALETTE,[140,138,128],[32,39,45],[142,148,153]]):
        d.rectangle((x,86,x+16,101),fill=tuple(map(int,color)))
        d.text((x+22,79),label,font=font(16),fill=INK)
        x = x+37+int(d.textlength(label,font=font(16)))
    for j,(title,pic) in enumerate(panels):
        row,col = divmod(j,3)
        left, top0 = outer+col*(PANEL_W+gap),top+row*pitch
        d.text((left,top0),title,font=font(20,True),fill=INK)
        if j in (3,4,5):
            cmap,label = {3:("cividis","−0.20 至 1.00 m"),4:("magma","0 至 0.30 m"),5:("viridis","0 至 255")}[j]
            arr = cm.get_cmap(cmap)(np.linspace(0,1,75),bytes=True)[None,:,:3]
            bar = Image.fromarray(arr).resize((75,8))
            canvas.paste(bar,(left+176,top0+12))
            d.text((left+258,top0+1),label,font=font(15),fill=MUTED)
        drawpic = pic.copy()
        if zoom:
            resampling = Image.Resampling if hasattr(Image, "Resampling") else Image
            drawpic = drawpic.crop((x0,y0,x1,y1)).resize((PANEL_W,PANEL_H),
                        resampling.BILINEAR if j == 0 else resampling.NEAREST)
        elif j == 0:
            pen = ImageDraw.Draw(drawpic)
            pen.rectangle((x0-1,y0-1,x1,y1),outline="black",width=3)
            pen.rectangle((x0,y0,x1-1,y1-1),outline="white",width=1)
        canvas.paste(drawpic,(left,top0+37))
    dest.parent.mkdir(parents=True,exist_ok=True)
    canvas.save(dest)
    with Image.open(dest) as f:
        f.load()
        assert f.size == size


def render(index):
    assert index["plan_sha256"] == digest(HERE / "diagnose_plan.json")
    root = BASE / "camera"
    audit = read(BASE / "camera_audit.json")["splits"]["validation"]
    cam_path = root / "validation_rgb.npy"
    assert digest(cam_path) == audit["files"][cam_path.name]
    rgb = np.load(cam_path,mmap_mode="r")
    gt = targets()
    assert rgb.shape == (len(gt),H,W,3)
    entries = []
    for serial, sample in enumerate(index["samples"],1):
        sid, i = sample["sample_id"], sample["row"]
        flat, geom, _, preds = inputs(sid,gt[i])
        panels = registered_panels(rgb[i], gt[i], flat, geom, preds)
        for zoom in (False,True):
            name = f"{serial:02d}_{'crop' if zoom else 'full'}.png"
            draw_panel_grid(sample,panels,zoom,OUT/name,serial)
        entries.append((serial,sample))
    html = ['<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<title>南区同位置地表与分割对照</title><style>body{max-width:1350px;margin:24px auto;background:#f6f5ef;color:#172c35;padding:0 16px;font:17px/1.6 sans-serif}h1{font-size:28px;margin-bottom:4px}p{margin:8px 0 16px}nav{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:12px 0}select,button,a{font:inherit}select,button{padding:5px 9px}img{max-width:100%;height:auto}small{color:#49616b}</style>',
        '<h1>南区同位置地表与分割对照</h1><p>每段录包选时间中位帧；在同时包含道路与不可通行区实测标注的帧中另选中位帧。放大框按这两类真值的实测覆盖选取。三组预测固定种子 2411，使用相同的实测位置。</p>',
        '<p><a href="visual_distributions.html">查看离地高度、粗糙度和反射率的分层分布</a></p><nav><label for="scene">录包样本</label><select id="scene">']
    opening = max(entries, key=lambda entry: min(entry[1]["road_and_blocked_support_in_crop"]))[0]
    for n,s in entries:
        desc = "、".join("全录包" if k=="all" else "双类实测" for k in s["selected_by"])
        default = " selected" if n == opening else ""
        html.append(f'<option value="{n:02d}"{default}>{n:02d}　{escape(s["sample_id"])}　{desc}中位帧</option>')
    html.extend(['</select><button id="full">整幅</button><button id="crop">放大白框</button><a id="download">打开图片</a></nav>',
        '<small>图上色标固定。实测位置的灰色表示当前地表拟合无效；深色棋盘表示无实测。放大使用同一原始像素窗口。反射率为设备记录的数值。</small>',
        '<img id="panel" alt="当前原图、标注、实测覆盖、地表特征与三路分割的同位置九图">',
        '<script>const s=document.querySelector("#scene"),img=document.querySelector("#panel"),a=document.querySelector("#download");let m="full";function show(){const url="visual_panels/"+s.value+"_"+m+".png";img.src=url;a.href=url;}s.onchange=show;document.querySelector("#full").onclick=()=>{m="full";show()};document.querySelector("#crop").onclick=()=>{m="crop";show()};show();</script></html>'])
    (HERE/"visual_index.html").write_text("\n".join(html),encoding="utf-8")
    print("Rendered",len(entries)*2,"registered grids",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--select",action="store_true")
    a = p.parse_args()
    if a.select:
        selection()
    else:
        ix = HERE/"visual_selection.json"
        render(read(ix) if ix.exists() else selection())
