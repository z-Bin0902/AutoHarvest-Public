"""A local, self-contained guide to the short pilot and the measured 40-epoch comparison."""
import base64
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
TYPES=('接茬线','道路边','不可通行区边')
NAMES={'old':'旧边界标签','restored':'恢复后的边界标签'}


def image(name):
    return 'data:image/png;base64,'+base64.b64encode((ROOT/name).read_bytes()).decode()


def generate():
    audit=json.loads((ROOT/'训练曲线核验.json').read_text())
    arms=audit['arms']
    assert all(arm['epoch_points']==40 and arm['updates']==6680 for arm in arms.values())
    histories={k:json.loads((ROOT/k/'history.json').read_text())['epochs'] for k in NAMES}
    components=[]
    for i,name in enumerate(TYPES):
        before=arms['old']['checkpoints']['40']
        after=arms['restored']['checkpoints']['40']
        cells=[name,str((5,2,6)[i])]
        for metric in ('precision','recall','bf1'):
            cells.append(f'{100*before[metric][i]:.2f}% → {100*after[metric][i]:.2f}%')
        cells.append(f'{100*(after["bf1"][i]-before["bf1"][i]):+.2f}')
        components.append('<tr><th>'+cells[0]+'</th>'+''.join('<td>'+n+'</td>' for n in cells[1:])+'</tr>')
    loss_rows=[]
    for arm,name in NAMES.items():
        history=histories[arm]
        lowest=min(history[1:],key=lambda r:r['validation']['loss']['joint'])
        peak=arms[arm]['best_by_validation_macro_bf1_epoch']
        final=history[-1];v=final['validation']
        loss_rows.append(f'<tr><th>{name}</th><td>{history[1]["train_loss"]:.3f} → {final["train_loss"]:.3f}</td>'+
                    f'<td>{lowest["validation"]["loss"]["joint"]:.3f}（第 {lowest["epoch"]} 轮）</td>'+
                    f'<td>{v["loss"]["joint"]:.3f}</td><td>{v["semantic_miou"]*100:.2f}%</td>'+
                    f'<td>{v["boundary_macro_f1"]*100:.2f}%</td>'+
                    f'<td>{history[peak]["validation"]["boundary_macro_f1"]*100:.2f}%（第 {peak} 轮）</td></tr>')
    html="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RGB训练曲线与结论</title>
<style>*{box-sizing:border-box}body{max-width:1190px;margin:auto;padding:26px clamp(14px,3vw,45px) 44px;color:#1d3632;background:#fafbf8;font:16px/1.65 'PingFang SC','Microsoft YaHei',system-ui,sans-serif}h1{font-size:clamp(28px,4vw,43px);line-height:1.22;margin:0 0 10px}h2{font-size:23px;line-height:1.3;margin:0 0 10px}header{border-bottom:2px solid #21483f;padding-bottom:12px}section{margin:28px 0}.note{color:#4b625b;font-size:14px}p{margin:8px 0}img{display:block;max-width:100%;height:auto;border:1px solid #dee6df;background:white}.table{overflow:auto}table{border-collapse:collapse;min-width:720px;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:left;border-bottom:1px solid #ced9d1;padding:8px 10px;white-space:nowrap}thead{background:#ecf1eb}a{color:#006e5b;text-underline-offset:3px}.links{display:flex;gap:10px 20px;flex-wrap:wrap}</style></head><body>
<header><h1>1,333 张图训练 40 轮，换到南区表现怎样？</h1>
<p>本实验保留四类区域分割，在同一个 RGB 模型上增加三路边界预测，比较两种从区域标注生成边界训练标签的做法。</p></header>
<section><h2>人工标的是区域，训练用的线怎样得到</h2>
<p>原始人工标注的四类区域是未收割作物、道路、已收割区域、不可通行区域。以 11.12xunlian 这批原件为例，80 份 LabelMe 文件含 605 个多边形，全部属于这四类。</p>
<p>工程的无图收边规划文档用“接茬线”描述未收割作物与已收区的交界。本次实验将这段交界作为一个边界预测目标，另两路分别对应作业面与道路、作业面与不可通行区的交界。图例中的“旧边界标签”由四类区域掩膜中直接相邻的像素生成，“恢复后的边界标签”又补回了能由原始多边形共边确认的线段。两组都用了新增的边界预测头。</p>
<p>历史 SegFormer 的四类 mIoU 衡量区域分割。这份报告另外用边界 F1 衡量预测线和南区 AI 独立描线的吻合程度。四类历史模型与新增边界预测头的模型尚缺同一评测条件下的直接对照。</p></section>
<section><h2>一次训练轮次是怎样算的</h2><p>一次完整轮次会用到全部 1,333 张训练图，每批最多 8 张，最后一批 5 张，每轮更新参数 167 次。两组各训练 40 轮，每组完成 6,680 次更新。它们从相同的预训练图像编码器和相同初始预测头出发，共用图像、语义标签、学习率、随机种子 2411 和每轮样本顺序，从第一轮起就更新整个网络。</p>
<p>验证时只让模型看南区的 36 张实拍，再比较预测与事先锁定的参考标注。这些图来自 8 段录包。边界由 AI 独立描线，不确定的区域按类别跳过，能确定没有边界的区域也参与计分。北区留出集保持封存。</p></section>
<section><h2>训练损失与南区验证指标</h2><img src="__LONG__" alt="旧标签与恢复标签逐轮训练损失、南区验证损失、区域分割和三类边界成绩"><p class="note">横轴为完整整网训练轮数，第 0 轮是训练开始前。损失越低越好。区域分割看四类区域掩膜之间的平均交并比（mIoU），作业边界看预测精确率与召回率的调和平均数（F1），两者都是越高越好。训练与验证的有效标注范围和损失汇总方式不同，各自沿轮次观察趋势。</p></section>
<section><h2>第 40 轮的三类边界结果</h2><div class="table"><table><thead><tr><th>类别</th><th>有确认线的验证图</th><th>精确率</th><th>召回率</th><th>F1</th><th>F1 变化（百分点）</th></tr></thead><tbody>__TYPE_ROWS__</tbody></table></div><p class="note">箭头从旧标签指向恢复标签。评测覆盖每类已核准的区域，模型阈值固定为 0.5，允许边界偏差 2 个工作像素。道路边只有 2 帧可确认，不可通行区边和接茬线的正例也有限。</p></section>
<section><h2>固定最后一轮与验证成绩高点</h2><div class="table"><table><thead><tr><th>训练标签</th><th>第 1 → 40 轮训练损失</th><th>最低验证损失</th><th>最后验证损失</th><th>最后区域 mIoU</th><th>最后三类平均 F1</th><th>最高三类平均 F1</th></tr></thead><tbody>__LOSS_ROWS__</tbody></table></div><p class="note">两组主比较都用预先固定的第 40 轮。根据同一批南区验证图选出的最高点也有独立的权重文件。正式跨地块推断还需更多独立作业区及人工核准正例。</p></section>
<section><h2>上一次为什么只有一至两轮</h2><p>上次的目标是快速检查，从原始多边形补回标签后，模型的预测是否会改变。每组先固定编码器，训练解码器和输出头约 2.02 轮，再微调整网约 1.01 轮。这是人为设定的短预算。只有最后一步的验证结果，原日志能还原下面的训练损失曲线。40 轮实验的冻结策略与学习率安排也有变化，标签效果应在同一训练设定下比较。另一次在 8 张图上反复学习的检查用于判断训练代码能否学到已有标签，那 8 张只用于这项诊断。</p><img src="__PILOT__" alt="六次短程预实验的实际损失曲线"></section>
<div class="links"><a href="RGB逐轮训练与验证曲线.png">40 轮曲线原图</a><a href="逐轮训练与验证指标.csv">下载逐轮指标</a><a href="短程预实验损失记录.csv">下载短程损失记录</a><a href="训练曲线核验.json">查看权重与分数复核</a><a href="../南区边界标签对照报告.html">上次短训的逐帧对照</a></div></body></html>"""
    for key,value in {'__TYPE_ROWS__':''.join(components),'__LOSS_ROWS__':''.join(loss_rows),
                      '__PILOT__':image('短程RGB训练损失.png'),'__LONG__':image('RGB逐轮训练与验证曲线.png')}.items():
        assert html.count(key)==1
        html=html.replace(key,value)
    target=ROOT/'训练曲线与结论.html'
    stage=target.with_suffix('.part')
    stage.write_text(html,encoding='utf-8');os.replace(stage,target)


if __name__=='__main__':
    generate()
