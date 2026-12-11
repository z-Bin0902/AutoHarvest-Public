"""Publish the locked paired comparison, tables, learning curves and four-panel video."""
import csv
import json
import subprocess
import sys
from html import escape
from html.parser import HTMLParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from study import CAMERA, HERE, H, RELEASE, SEEDS, SPEC, W, digest, read, rows, run_dir, save_json

sys.path.insert(0, str(RELEASE / "tools"))
from fusion import boundary_mask

CLASSES = SPEC["classes"]
LABELS = [*CLASSES, "mIoU"]
METRICS = [*(f"iou_{i}" for i in range(4)), "miou"]
ROLES = {"validation": "南区验证", "test": "北区测试"}
PALETTE = np.array([[228,174,62], [101,135,178], [73,151,108], [150,116,153]], dtype=np.uint8)
COLORS = {"A": "#a55227", "B": "#006c6c"}
REPORT = "同前帧雷达配对报告.html"
CURVE = "三种子训练曲线.png"
VIDEO = "北区四格分割对照.mp4"
TEX = "论文三线表.tex"
EDGE = "北区作业边界_2411.npz"
PRED = "北区预测_2411.npz"
TRIPLE = "南北区逐种子成绩.csv"
PAIRED = "同种子配对差值.csv"
LOCK = "评测权重锁定.json"
PREVIEW = "北区四格分割示例.png"


def csv_data(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def get_numbers():
    selected = {(m["arm"], m["seed"]): m for m in read(HERE / LOCK)["models"]}
    assert set(selected) == {(a,s) for a in "AB" for s in SEEDS}
    records = csv_data(TRIPLE)
    assert len(records) == 12
    by_key = {(r["role"], r["arm"], int(r["seed"])): r for r in records}
    paired = csv_data(PAIRED)
    assert len(paired) == 6
    differences = {(r["role"], int(r["seed"])): r for r in paired}
    scores, delta, valid = {}, {}, {}
    for role in ROLES:
        valid[role] = set()
        for arm in "AB":
            block = []
            for seed in SEEDS:
                r = by_key[role,arm,seed]
                assert int(r["frames"]) == SPEC["splits"][role] and int(r["epoch"]) == selected[arm,seed]["epoch"]
                valid[role].add(int(r["valid_pixels"]))
                numbers = [float(r[k])*100 for k in METRICS]
                assert np.isclose(np.mean(numbers[:4]), numbers[-1]) and np.all(np.isfinite(numbers))
                block.append(numbers)
            scores[role,arm] = np.array(block)
        assert len(valid[role]) == 1
        valid[role] = valid[role].pop()
        delta[role] = scores[role,"B"] - scores[role,"A"]
        checked = np.array([[float(differences[role,s][k+"_pp"]) for k in METRICS] for s in SEEDS])
        np.testing.assert_allclose(delta[role], checked, atol=1e-9, rtol=0)
    return selected, scores, delta, valid


def choose_font():
    path = subprocess.check_output(["fc-match","-f","%{file}","Noto Sans CJK SC:lang=zh-cn"], text=True).strip()
    assert Path(path).is_file()
    plt.rcParams.update({"font.family":FontProperties(fname=path).get_name(), "axes.unicode_minus":False,
                         "axes.spines.right":False, "axes.spines.top":False, "font.size":10})
    return path


def curves(selected):
    fig, axes = plt.subplots(3, 3, figsize=(12.2,8.4), sharex=True, sharey="row", layout="constrained")
    for col, seed in enumerate(SEEDS):
        for arm in "AB":
            history = read(run_dir(arm,seed) / "history.json")["epochs"]
            assert [r["epoch"] for r in history] == list(range(1,81))
            values = [[r["train_loss"] for r in history], [r["validation"]["loss"] for r in history],
                      [100*r["validation"]["miou"] for r in history]]
            best = selected[arm,seed]["epoch"]
            assert best == int(np.argmax(values[2]))+1
            for row, y in enumerate(values):
                axes[row,col].plot(range(1,81), y, color=COLORS[arm], lw=1.25,
                                   ls="-" if arm=="A" else "--", label=arm)
            axes[2,col].plot(best, values[2][best-1], "o", ms=6, mec=COLORS[arm], mfc="white", mew=1.4)
        axes[0,col].set_title(f"种子 {seed}")
        axes[0,col].set_yscale("log")
        axes[2,col].set_xlabel("训练轮次")
    for row, title in enumerate(("训练损失（对数刻度）","南区验证损失","南区整图 mIoU（%）")):
        axes[row,0].set_ylabel(title)
        for ax in axes[row]:
            ax.set_xlim(0,81)
            ax.set_xticks([1,20,40,60,80])
            ax.grid(axis="y", alpha=.2)
    axes[0,0].legend(frameon=False)
    target = HERE / CURVE
    tmp = target.with_suffix(".part.png")
    fig.savefig(tmp, dpi=160, facecolor="white")
    plt.close(fig)
    tmp.replace(target)


def overlay(rgb, label, edge):
    valid = label < 4
    result = np.full_like(rgb, [47,55,61])
    result[valid] = np.rint(.35*rgb[valid]+.65*PALETTE[label[valid]]).astype(np.uint8)
    result[(edge != 255) & (edge > 0)] = [255,255,255]
    return result


def video(selected, valid, font_path):
    rr = rows("test")
    ids = [r["sample_id"] for r in rr]
    assert len(ids) == len(set(ids)) == 160
    rgb = np.load(CAMERA / "test_rgb.npy", mmap_mode="r")
    truth = np.load(HERE / "targets" / "test.npy", mmap_mode="r")
    with np.load(HERE / PRED, allow_pickle=False) as f:
        assert f["sample_id"].tolist() == ids
        maps = {"truth": truth, "A": f["A"], "B": f["B"]}
    assert all(im.shape == (160,H,W) and im.dtype == np.uint8 for im in maps.values())
    assert np.sum(truth < 4) == valid["test"] and set(np.unique(truth)) <= {0,1,2,3,255}
    assert all((m[:,1:-1] < 4).all() for m in [maps["A"],maps["B"]])
    maps = {k:np.array(a, copy=True) for k,a in maps.items()}
    for array in maps.values():
        array[:, [0,-1]] = 255
    edges = {key:np.stack([boundary_mask(a) for a in arr]) for key,arr in maps.items()}
    edge_tmp = HERE / "edges.part.npz"
    np.savez_compressed(edge_tmp, sample_id=np.array(ids), **edges)
    edge_tmp.replace(HERE / EDGE)
    order = sorted(range(len(rr)), key=lambda i:(rr[i]["session"], rr[i]["camera_stamp_ns"]))
    fonts = {n:ImageFont.truetype(font_path,n) for n in (15,16,17,20,24)}
    width, height = 1024, 954
    tile_w, tile_h = 490, 374
    positions = [(16,114),(518,114),(16,532),(518,532)]
    titles = ["当前 RGB", "人工区域标注", "A   当前 RGB 与前帧概率", "B   增加当前实测点"]
    epochs = [selected[a,2411]["epoch"] for a in "AB"]
    sequence = []
    out = HERE / VIDEO
    tmp = out.with_suffix(".part.mp4")
    cmd = ["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",
           f"{width}x{height}","-r","4","-i","pipe:0","-an","-c:v","libx264","-threads","3","-preset","veryfast",
           "-crf","16","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    encoder = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for k, idx in enumerate(order, 1):
            r = rr[idx]
            sample = r["sample_id"]
            sequence.append(sample)
            im = Image.new("RGB", (width,height), "#f8faf9")
            draw = ImageDraw.Draw(im)
            draw.text((16,8), "北区四类分割", font=fonts[24], fill="#17383b")
            draw.text((210,13), f"种子 2411    A 第 {epochs[0]} 轮    B 第 {epochs[1]} 轮", font=fonts[17], fill="#294f50")
            draw.text((899,13), f"{k:03d} / 160", font=fonts[17], fill="#294f50")
            for j,(label,color) in enumerate(zip([*CLASSES,"未标注","作业边界"], [*PALETTE,[47,55,61],[255,255,255]])):
                x = [16,189,308,450,625,775][j]
                draw.rectangle((x,57,x+15,72), fill=tuple(map(int,color)), outline="#526060")
                draw.text((x+22,51), label,font=fonts[17],fill="#243d40")
            panels = [rgb[idx], *(overlay(rgb[idx], maps[key][idx], edges[key][idx]) for key in ("truth","A","B"))]
            for panel,title,(x,y) in zip(panels,titles,positions):
                draw.text((x,y-29),title,font=fonts[20],fill="#19383b")
                im.paste(Image.fromarray(panel[1:-1]).resize((tile_w,tile_h),Image.Resampling.NEAREST),(x,y))
            draw.text((16,912), sample, font=fonts[16], fill="#273e40")
            draw.text((520,912), f"相机时间 {r['camera_stamp_ns']} ns",font=fonts[16],fill="#273e40")
            if k == 80:
                im.save(HERE / PREVIEW)
            encoder.stdin.write(im.tobytes())
    finally:
        encoder.stdin.close()
        rc = encoder.wait()
    if rc:
        raise RuntimeError(f"ffmpeg exit {rc}")
    probe = json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
                       "-show_entries","stream=width,height,codec_name,nb_read_frames,avg_frame_rate,duration","-of","json",str(tmp)]))["streams"][0]
    assert (probe["width"],probe["height"],probe["codec_name"],int(probe["nb_read_frames"])) == (width,height,"h264",160)
    assert probe["avg_frame_rate"] == "4/1" and abs(float(probe["duration"])-40) < .01
    tmp.replace(out)
    save_json(HERE / "分割视频索引.json",dict(seed=2411,epochs=dict(zip("AB",epochs)),display_fps=4,
              order=sequence,still_sample_id=sequence[79],probe=probe,prediction_file_sha256=digest(HERE/PRED),
              boundaries={"archive":EDGE,"keys":["truth","A","B"],"bit_1":"未收割与已收","bit_2":"作物/已收与道路",
                          "bit_4":"作物/已收与不可通行","ignore":255,"interior":0,"source_sha256":digest(RELEASE/"tools"/"fusion.py")}))


def make_tables(scores, delta):
    whole, pairs = [], []
    for role, title in ROLES.items():
        for arm in "AB":
            block = scores[role,arm]
            whole.append([title,arm,*[f"{mean:.2f} ± {sd:.2f}" for mean,sd in zip(block.mean(0),block.std(0,ddof=1))]])
        for seed, values in zip(SEEDS, delta[role]):
            pairs.append([title,str(seed),*[f"{v:+.2f}" for v in values]])
        pairs.append([title,"三种子均值",*[f"{v:+.2f}" for v in delta[role].mean(0)]])
    headings=(["区域","组",*LABELS],["区域","种子",*LABELS])
    data = [whole,pairs]
    captions=["四类整图 IoU 与 mIoU（三种子均值 ± 样本标准差，%）","同种子配对变化（B 减 A，百分点）"]
    tex = ["% 中文 LaTeX；表格使用 booktabs。"]
    html_tables = []
    for n,(header,lines,caption) in enumerate(zip(headings,data,captions),1):
        table = f"<div class='scroll'><table><caption>表 {n}　{escape(caption)}</caption><thead><tr>"
        table += "".join("<th scope='col'>"+escape(s)+"</th>" for s in header)+"</tr></thead><tbody>"
        for row in lines:
            table += "<tr>"+"".join("<td>"+escape(s)+"</td>" for s in row)+"</tr>"
        html_tables.append(table+"</tbody></table></div>")
        latex = lambda s: s.replace("±",r"$\pm$").replace("%",r"\%")
        tex.extend([r"\begin{table*}[t]", r"\centering", r"\caption{"+latex(caption)+"}",
                    r"\label{tab:paired-current-lidar-"+str(n)+"}", r"\small", r"\begin{tabular}{llrrrrr}",
                    r"\toprule", " & ".join(header)+r" \\", r"\midrule"])
        tex.extend(" & ".join(map(latex,r))+r" \\" for r in lines)
        tex.extend([r"\bottomrule",r"\end{tabular}",r"\end{table*}",""])
    (HERE / TEX).write_text("\n".join(tex),encoding="utf-8")
    return html_tables


def link(filename, text):
    return f'<a href="{escape(filename,quote=True)}">{escape(text)}</a>'


def report(selected, scores, delta, valid):
    whole,paired = make_tables(scores,delta)
    ave = delta["test"].mean(0)
    nord = [f"{k} {v:+.2f}" for k,v in zip(CLASSES,ave[:4])]
    agrees = []
    for j,c in enumerate(CLASSES):
        changes = delta["test"][:,j]
        rising, falling = int((changes>0).sum()), int((changes<0).sum())
        agrees.append(f"{c}有 {rising} 个种子上升、{falling} 个下降"+(f"、{3-rising-falling} 个持平" if rising+falling<3 else ""))
    audit = read(HERE/"camera_audit.json")["splits"]
    counts = [audit[r]["available"] for r in ("train","validation","test")]
    years = [read(HERE/"posterior_audit.json")["seeds"][str(s)] for s in SEEDS]
    reused = [sum(y[r]["counts"].get("verified_reuse",0) for r in y) for y in years]
    recovered = [sum(y[r]["counts"].get("recalculated_recovered",0) for r in y) for y in years]
    assert len(set(reused)) == len(set(recovered)) == 1
    nmissing = {r:audit[r]["frames"]-audit[r]["available"] for r in audit}
    counts_html = "、".join(map(str,counts))
    old = read(HERE/"归档核验.json")["old_copy_north"]["均值"]
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>相同相机历史下，当前雷达点对四类分割的贡献</title>
<style>body{{font:16px/1.72 system-ui,sans-serif;color:#203538;max-width:1024px;margin:36px auto;padding:0 22px}}h1,h2{{line-height:1.35}}h2{{margin:32px 0 9px}}p{{margin:10px 0}}a{{color:#00665f}}figure{{margin:18px 0}}img,video{{max-width:100%;height:auto}}figcaption{{font-size:.91rem;color:#4b5f61}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;border-top:2px solid #243d40;border-bottom:2px solid #243d40;margin:12px 0;font-variant-numeric:tabular-nums;white-space:nowrap}}caption{{text-align:left;font-weight:bold;margin-bottom:5px}}thead{{border-bottom:1px solid #243d40}}th,td{{padding:6px 8px;text-align:right}}th:nth-child(-n+2),td:nth-child(-n+2){{text-align:left}}@media print{{a{{color:inherit}}video{{display:none}}.scroll{{overflow:visible}}body{{font-size:11pt}}}}</style><main>
<h1>相同相机历史下，当前雷达点对四类分割的贡献</h1>
<p>北区 160 帧上，加入当前实测点后，三种子平均整图 mIoU 从 {scores['test','A'].mean(0)[-1]:.2f}% 变为 {scores['test','B'].mean(0)[-1]:.2f}%（{ave[-1]:+.2f} 个百分点）。四类 IoU 的平均配对变化分别为{'、'.join(nord)}，单位均为百分点。</p>
<p>{'；'.join(agrees)}。北区来自两段录包，分别含 10 和 150 帧，此前已参与多轮方法比较。各类别变化的方向与幅度，以及它们能否推广到其他作业区，都需要用独立新作业区复验。三个种子的变异反映训练随机性。</p>
<h2>整图与逐种子成绩</h2>
<p>A 使用当前 RGB 和前帧 RGB 教师的四类概率，B 在同样输入上增加当前扫描的实测点。每个种子先按全区有效像素累计混淆矩阵，再计算四类 IoU 及算术平均 mIoU。南区有效 {valid['validation']:,} 像素，北区有效 {valid['test']:,} 像素。A、B 使用同一有效标注范围。</p>
{whole}
{paired}
<p>差值由取整前的 IoU 计算。{link(TEX,'LaTeX 三线表')} · {link(TRIPLE,'逐种子原始成绩')} · {link(PAIRED,'配对差值')} · {link('分区混淆矩阵.json','分区与录包混淆矩阵')}</p>
<h2>曲线与选模</h2>
<p>每组从共同初值训练 80 轮，每轮 167 次有效更新。每轮以全部南区 370 帧验证，按未取整的最高整图 mIoU 选权重，并列取较早轮次。六个模型统一锁定后评北区。{link(LOCK,'六个权重的轮次与 SHA-256')} · {link('训练实况.html','逐批和逐轮原始记录')}</p>
<figure><img src="{CURVE}" alt="三个种子的训练损失、南区验证损失与整图 mIoU"><figcaption>每列对应一个种子。A 为橙色实线，B 为绿色虚线。空心圆标出各自锁定的轮次。</figcaption></figure>
<h2>北区同帧预测与作业边界</h2>
<figure><video controls preload="metadata" poster="{PREVIEW}" src="{VIDEO}"></video><figcaption>预定种子 2411。左上为相机画面，右上为人工标注，下方依次为 A、B 的稠密预测。每秒展示 4 张标注图像，按录包和成像时间排序。深灰色为未标注区域。白线为四邻域中未收割与已收、作业区与道路、作业区与不可通行区的交界。</figcaption></figure>
<p>{link(VIDEO,'下载四格分割视频')} · {link('分割视频索引.json','视频顺序与编码核查')} · {link(EDGE,'人工与预测的逐像素作业边界')} · {link(PRED,'两组完整预测')}</p>
<h2>配对输入的来源</h2>
<p>训练 1,333 帧、南区验证 370 帧、北区测试 160 帧。仅从当前帧所在录包的同一相机话题选择前帧。较早图像须在成像时间 150 毫秒窗口内，且在当前相机消息接收前的 350 毫秒内收到。按成像时间取最新合格消息。训练、南区、北区各有 {counts_html} 帧可用历史。其余 {nmissing['train']}、{nmissing['validation']}、{nmissing['test']} 帧均由当前分支回退。</p>
<p>同种子的纯 RGB 教师取预先确定的第 80 轮，以原始前帧 RGB 推断。逐行重放后，每个种子复用了 {reused[0]:,} 行完全一致的前帧输出，并为 {recovered[0]} 个重新找回的前帧生成预测。当前及历史画面都等比缩至 416 × 318 并上下补零。两组读取同位置概率，在相同相机内容范围应用同一门结构，同种子共享门初值、图像主干初值、增强和样本顺序。A 的隔离测试以相机数据独立推理，核对了缺历史和迟到消息的回退。</p>
<p>B 加入 R2 同一扫描的点坐标、距离、强度、左右实测邻点差分及其有效位。按发布流程完成几何校正的扫描在预处理中使用过 GNSS/IMU 运动补偿。旧 copy 仅在历史雷达和导航支持的像素写入，其北区 {float(old):.2f}% 作为历史参考。{link('protocol.json','冻结协议')} · {link('camera_audit.json','原包时间与相机像素核查')} · {link('posterior_audit.json','教师缓存核查')} · {link('输入核验.json','配对输入与纯相机推理核验')}</p>
</main></html>"""
    page = page.replace("；","。")
    tmp = (HERE / REPORT).with_suffix(".part.html")
    tmp.write_text(page,encoding="utf-8")
    tmp.replace(HERE / REPORT)


def verify_publication():
    class Resources(HTMLParser):
        def __init__(self):
            super().__init__()
            self.paths = set()

        def handle_starttag(self, tag, attrs):
            self.paths.update(v for k,v in attrs if k in ("href","src","poster") and v)

    resources = Resources()
    resources.feed((HERE / REPORT).read_text())
    assert all((HERE / name).is_file() for name in resources.paths)
    with Image.open(HERE / CURVE) as figure:
        assert figure.width >= 1800 and figure.height >= 1000
        curve_wh = list(figure.size)
        figure.verify()
    with Image.open(HERE / PREVIEW) as still:
        assert still.size == (1024,954)
        still.verify()
    index = read(HERE / "分割视频索引.json")
    source = [r["sample_id"] for r in rows("test")]
    rgb = np.load(CAMERA / "test_rgb.npy", mmap_mode="r")
    truth = np.load(HERE / "targets" / "test.npy", mmap_mode="r")
    sample_frames = [0, 9, 10, 79, 159]
    select = "select=" + "+".join(f"eq(n\\,{i})" for i in sample_frames)
    frames = subprocess.check_output(["ffmpeg","-loglevel","error","-i",str(HERE / VIDEO),"-vf",select,
                 "-vsync","0","-an","-f","rawvideo","-pix_fmt","rgb24","pipe:1"])
    sheets = np.frombuffer(frames, dtype=np.uint8).reshape(len(sample_frames),954,1024,3)
    tile_size = (490,374)
    positions = [(16,114),(518,114),(16,532),(518,532)]
    checks = []
    with np.load(HERE / PRED, allow_pickle=False) as f:
        predictions = {arm:f[arm] for arm in "AB"}
    for frame, actual in zip(sample_frames,sheets):
        sid = index["order"][frame]
        i = source.index(sid)
        views = [rgb[i]]
        for arr in (truth,predictions["A"],predictions["B"]):
            lab = np.array(arr[i],copy=True)
            lab[[0,-1]] = 255
            views.append(overlay(rgb[i],lab,boundary_mask(lab)))
        error = []
        for im, (x,y) in zip(views,positions):
            expected = np.array(Image.fromarray(im[1:-1]).resize(tile_size,Image.Resampling.NEAREST),dtype=np.int16)
            got = actual[y:y+tile_size[1],x:x+tile_size[0]].astype(np.int16)
            error.append(float(np.abs(got-expected).mean()))
        assert max(error) < 8, (sid,error)
        checks.append(dict(display_frame=frame+1, sample=sid, mean_absolute_rgb_error=error))
    return dict(report_links=sorted(resources.paths), curve_px=curve_wh, decoded_panel_checks=checks)


def main():
    completed = read(HERE / "评分完成.json")
    assert completed["seal_sha256"] == digest(HERE / LOCK) and completed["successful_updates"] == 6*13360
    assert all(digest(HERE / name) == sha for name,sha in completed["files"].items())
    assert digest(HERE / "targets" / "test.npy") == completed["target_sha256"]
    selected, scores, delta, valid = get_numbers()
    font = choose_font()
    curves(selected)
    video(selected, valid, font)
    report(selected, scores, delta, valid)
    names = [REPORT,TEX,CURVE,VIDEO,EDGE,PREVIEW,"分割视频索引.json",TRIPLE,PAIRED,PRED,LOCK]
    save_json(HERE / "报告交付核验.json", dict(files={n:digest(HERE / n) for n in names},
              epochs_per_run=80,effective_updates=6*80*167,valid_pixels=valid,
              north_video_frames=160,preselected_video_seed=2411,publication=verify_publication()))


if __name__ == "__main__":
    main()
