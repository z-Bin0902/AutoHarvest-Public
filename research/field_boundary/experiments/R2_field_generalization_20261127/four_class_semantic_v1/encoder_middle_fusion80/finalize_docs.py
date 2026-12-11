"""Publish the experiment note and project navigation after all scores and media have been certified."""
from html import escape

from config import HERE, ARMS, SEEDS, digest, read, run_dir, save_json, utc
from report_new import (CLASSES, CURVE, EDGE, LABELS, LOCK, PAIRED, REPORT, ROLES,
                        TEX, TRIPLE, VIDEO, get_numbers)

INDEX_DIR = HERE.parents[2]
PAPER = INDEX_DIR.parent
NOTE = "实验说明.md"


def replace_unique(body, old, new):
    if new in body:
        assert body.count(new) == 1
        return body
    if body.count(old) != 1:
        raise ValueError("Cannot identify one expected section: " + old)
    return body.replace(old, new, 1)


def publish(path, before, after):
    if path.exists():
        current = path.read_text()
        if current == after:
            return
        if current != before:
            raise RuntimeError(f"Concurrent change during publication: {path}")
    tmp = path.with_name(path.name + ".midfusion.tmp")
    tmp.write_text(after, encoding="utf-8")
    tmp.replace(path)


def number(v):
    return f"{v:+.2f}".replace("-", "−")


def main():
    delivery = read(HERE/"delivery_complete.json")
    assert delivery["effective_updates"] == 80160 and delivery["north_video_frames"] == 160
    for name, sha in delivery["files"].items():
        assert digest(HERE/name) == sha, name
    scoring = read(HERE/"评分完成.json")
    assert scoring["successful_updates"] == 80160 and scoring["seal_sha256"] == digest(HERE/LOCK)
    for name, sha in scoring["files"].items():
        assert digest(HERE/name) == sha
    choices, scores, deltas, valid = get_numbers()
    protocol = read(HERE/"protocol.json")
    assert protocol["seeds"] == list(SEEDS)
    for (arm, seed), choice in choices.items():
        folder = run_dir(arm, seed)
        done = read(folder/"complete.json")
        assert done["epochs"] == 80 and done["updates"] == 13360 and done["best_sha256"] == choice["sha256"]
        hist = read(folder/"history.json")["epochs"]
        assert choice["epoch"] == max(hist, key=lambda h:h["validation"]["miou"])["epoch"]
    avg = {(r,a): m.mean(0) for (r,a),m in scores.items()}
    diff = {r:d.mean(0) for r,d in deltas.items()}
    overview = {
        r: f"{avg[r,'F'][-1]:.2f}% → {avg[r,'M'][-1]:.2f}%（{number(diff[r][-1])} 个百分点）"
        for r in ROLES
    }
    north = "、".join(f"{c} {number(v)}" for c,v in zip(CLASSES,diff["test"][:4]))
    signs = "、".join(f"{c} {int((deltas['test'][:,i]>0).sum())}/3" for i,c in enumerate(CLASSES))
    south = "、".join(number(v) for v in diff["validation"][:4])
    reproducibility = ("沿用三种子 2411、7351、9817，训练 1,333 帧，南区验证 370 帧，北区测试 160 帧。"
        "每组训练 80 轮、13,360 次有效更新。按完整南区验证的未取整整图 mIoU 选权重，平局取最早一轮。"
        "六份权重全部封存并重放南区成绩后统一评北区。")
    method = ("F 在第一个图像卷积归一化之前加入实测雷达通道的线性卷积结果，与七通道拼接卷积等价。"
        "M 独立编码同一雷达栅格，将步长 16 的雷达特征加到图像编码器的第三级输出，再送入第四级和多尺度解码器。"
        "两组各新增 6,272 个雷达权重，采用相同的融合学习率。M 的雷达编码含非线性变换，两个设计的跨模态交互深度也不同。")
    common = ("两组逐帧共用当前 RGB、同种子纯 RGB 教师的前帧四类概率及有效位、当前雷达栅格和人工标签。"
        "雷达四通道依次为实测光学深度、雷达坐标系高度、反射强度和测量有效位。前帧按同录包相机成像和接收时刻选择，"
        "成像间隔不超过 150 毫秒、接收间隔不超过 350 毫秒，二者均须大于零。缺前帧时使用当前观测。")
    table = ["| 指标 | 南区 F / M（%） | 南区 M−F | 北区 F / M（%） | 北区 M−F | 北区 2411 | 北区 7351 | 北区 9817 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for i,k in enumerate(LABELS):
        line = [k]
        for role in ROLES:
            line += [f"{avg[role,'F'][i]:.2f} / {avg[role,'M'][i]:.2f}", number(diff[role][i])]
        line.extend(number(v) for v in deltas["test"][:,i])
        table.append("| " + " | ".join(line) + " |")
    epochs = "、".join(f"{s} 为 {choices['F',s]['epoch']}/{choices['M',s]['epoch']} 轮" for s in SEEDS)
    limits = ("北区的 160 帧来自两段录包，分别为 10 帧和 150 帧。北区已用于多轮方法比较。"
        "三个种子反映训练随机性。融合位置对各类区域的影响仍需在新的独立作业区验证。")
    note = [
        "# 同前帧、同雷达输入下的像素前融合和编码器中融合",
        "本轮比较两种使用相同传感器信息的分割模型。北区 F → M 的整图 mIoU 为 " + overview["test"] +
        "。两种模型在南区的对应结果为 " + overview["validation"] + "。",
        "## 输入与融合位置", common, method,
        "上一轮 B 在完整图像主干之后，通过空间注意力把稀疏点特征引入解码器读取的第三级特征。"
        "本轮 F、M 均使用同一张四通道雷达栅格和相同的相机前帧门，分别重新训练。"
        "[冻结方案](protocol.json) · [输入校验](input_proof.json) · [网络校验](输入核验.json) · [模型实现](models.py)",
        "## 训练和选模", reproducibility + " 各种子的南区最佳轮次按 F/M 顺序，" + epochs + "。"
        "[逐批和逐轮日志](训练实况.html) · [权重封存](评测权重锁定.json)",
        "## 整图及四类 IoU", "F / M 为三种子均值，M−F 及最后三列均以百分点计，使用取整前的数值求差。"
        + f"南区和北区每个模型的有效像素数分别为 {valid['validation']:,} 和 {valid['test']:,}。",
        "\n".join(table),
        "北区各类别中融合优于前融合的种子数为" + signs + "。南区各类别平均变化按表中顺序为 " + south +
        " 个百分点。" + limits,
        "[完整报告]("+REPORT+") · [逐种子成绩]("+TRIPLE+") · [同种子差值]("+PAIRED+") · "
        "[论文三线表]("+TEX+") · [曲线]("+CURVE+") · [北区四格视频]("+VIDEO+") · [分割图导出的作业边界]("+EDGE+")"]
    note_body = "\n\n".join(note) + "\n"
    note_path = HERE/NOTE
    note_prev = note_path.read_text() if note_path.exists() else None

    handoff = PAPER/"项目交接.md"
    current = handoff.read_text()
    prefix = HERE.relative_to(PAPER).as_posix()
    entry = (f"同前帧、同实测雷达栅格的融合位置对照已完成。北区三种子平均整图 mIoU 为 "
             f"{overview['test']}。[前融合与中融合报告]({prefix}/{REPORT})")
    header = "## 研究目标与监督"
    handoff_body = replace_unique(current, header, entry + "\n\n" + header)
    details = (f"## 像素前融合与编码器中融合\n\n{method} 北区四类 M−F 依次为{north} 个百分点。"
               f"南区整图 mIoU 为 {overview['validation']}。{limits} "
               f"[实验说明]({prefix}/{NOTE}) · [逐种子差值]({prefix}/{PAIRED}) · [四格视频]({prefix}/{VIDEO})")
    heading = "## 解释结果时要保留的边界"
    handoff_body = replace_unique(handoff_body, heading, details + "\n\n" + heading)

    index = INDEX_DIR/"实验索引.html"
    index_prev = index.read_text()
    index_body = replace_unique(index_prev, "六批四类分割对照均已完成。", "七批四类分割对照均已完成。")
    prefix = HERE.relative_to(INDEX_DIR).as_posix()
    def link(name, title):
        return f'<a href="{escape(prefix)}/{escape(name)}">{escape(title)}</a>'
    item = (f"<tr><td>同输入的像素前融合与编码器中融合</td><td>北区整图 mIoU {overview['test']}。</td>"
            f"<td>当前 RGB、前帧概率与实测雷达栅格相同。雷达分别接入第一个图像卷积和第三级编码器输出。"
            f"北区四类 M−F 为{north} 个百分点。</td><td>{link(REPORT,'报告与三线表')} · "
            f"{link(NOTE,'实验说明')} · {link(PAIRED,'配对差值')} · {link(VIDEO,'视频')}</td></tr>")
    closing = "</tbody></table></div>"
    index_body = replace_unique(index_body, closing, item + "\n" + closing)
    publish(note_path, note_prev, note_body)
    publish(handoff, current, handoff_body)
    publish(index, index_prev, index_body)
    assert all((HERE/x).is_file() for x in (REPORT,NOTE,TRIPLE,PAIRED,TEX,CURVE,VIDEO,EDGE,"输入核验.json"))
    save_json(HERE/"docs_complete.json", dict(utc=utc(), delivery_sha256=digest(HERE/"delivery_complete.json"),
        files={str(path.relative_to(PAPER)):digest(path) for path in (note_path,handoff,index)}))
    print("Verified and updated experiment notes, project handover, and experiment index.",flush=True)


if __name__ == "__main__":
    main()
