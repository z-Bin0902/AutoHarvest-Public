"""Standalone progress page, generated from real optimizer and validation records."""
import csv
import html
import json
import os
from pathlib import Path

from experiment import HERE,METHODS,NAMES,SEEDS,read,run_dir,utc

STATES={'preflight':'训练前核验','training':'训练中','retrying':'正在从整轮检查点恢复',
        'testing':'评测已锁定权重','complete':'评测结束','failed':'任务中断','validating':'南区验证中',
        'loading':'装载数据','waiting':'等待输入','queued':'排队中'}
PALETTE=['#007d79','#bf590a','#394eae']
def get(p,default=None):
    return read(p) if p.is_file() else default

def chart(items,title,percentage=False):
    if not items:
        return '<p>首轮完整南区验证结束后显示曲线。</p>'
    top=max(v for _,_,series in items for v in series)*1.08 or 1.
    if percentage: top=1.
    shapes=[]
    for j in range(5):
        y=18+j*38
        num=top*(1-j/4)
        label=f'{num*100:.0f}%' if percentage else f'{num:.2f}'
        shapes.append(f'<path d="M52 {y}h616" stroke="#dde4e4"/><text x="45" y="{y+4}" text-anchor="end">{label}</text>')
    for epoch in (1,20,40,60,80):
        x=52+(epoch-1)*616/79
        shapes.append(f'<text x="{x}" y="192" text-anchor="middle">{epoch}</text>')
    for name,color,series in items:
        coords=[(52+i*616/79,170-152*v/top) for i,v in enumerate(series)]
        pts=' '.join(f'{x:.1f},{y:.1f}' for x,y in coords)
        x,y=coords[-1]
        shapes.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/><circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{color}"/>')
    legend='　'.join(f'<span style="color:{color}">{name}</span>' for name,color,_ in items)
    return f'<h3>{title}</h3><svg viewBox="0 0 690 200" aria-label="{title}" role="img">'+''.join(shapes)+'</svg><p>'+legend+'　横轴为训练轮次</p>'

def render():
    state=get(HERE/'queue_state.json',{})
    coverage=get(HERE/'geometry_progress.json',{})
    rows=[]
    charts=[]
    focus=state.get('seed',SEEDS[0])
    for seed in SEEDS:
        for m in METHODS:
            p=run_dir(m,seed)
            live=get(p/'live.json',{})
            hist=get(p/'history.json',{}).get('epochs',[])
            rel=p.relative_to(HERE).as_posix()
            if seed==focus and hist:
                charts.append((m,hist))
            loss=f"{hist[-1]['train_loss']:.4f}" if hist else '—'
            val=f"{hist[-1]['validation']['loss']:.4f}" if hist else '—'
            miou=f"{hist[-1]['validation']['miou']*100:.2f}%" if hist else '—'
            status=STATES.get(live.get('phase','queued'),live.get('phase','queued'))
            paths=' · '.join(f'<a href="{rel}/{file}">{label}</a>' for file,label in
                             [('steps.csv','逐批'),('epochs.csv','逐轮')] if (p/file).is_file())
            rows.append(f"<tr><td>{NAMES[m]}</td><td>{seed}</td><td>{status}</td><td>{len(hist)}/80</td>"
                        f"<td>{live.get('update',0):,}</td><td>{loss}</td><td>{val}</td><td>{miou}</td><td>{paths}</td></tr>")
    phase=STATES.get(state.get('phase','waiting'),state.get('phase',''))
    geom='　'.join(f"{name} {coverage[key]['eligible']}/{coverage[key]['expected']}" for key,name in
                   [('train','训练'),('validation','南区'),('test','北区')] if key in coverage)
    metrics=[(NAMES[m],PALETTE[METHODS.index(m)],[e['validation']['miou'] for e in hist]) for m,hist in charts]
    active=state.get('method','copy')
    active_hist=next((h for m,h in charts if m==active),[])
    loss_data=([('训练损失',PALETTE[0],[e['train_loss'] for e in active_hist]),
                ('南区损失',PALETTE[1],[e['validation']['loss'] for e in active_hist])]
               if active_hist else [])
    final='<p><a href="北区配对结果.csv">北区配对测试汇总</a> · <a href="分区评测明细.json">分类别与交界评测</a></p>' if (HERE/'北区配对结果.csv').exists() else ''
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="12"><title>四类语义分割 · 时序实验</title><style>body{margin:36px auto;padding:0 22px;max-width:1160px;font:16px/1.65 system-ui;color:#183032}h1{font-size:29px}h2{font-size:21px;margin-top:28px}h3{font-size:17px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;border-top:2px solid;border-bottom:2px solid}th{border-bottom:1px solid}td,th{text-align:left;padding:5px 8px}section{overflow-x:auto}svg{max-width:700px;width:100%;font:13px system-ui}a{color:#005f71}p,small{color:#456066}</style><main>'''
    page+=f'<h1>车辆运动与四类语义分割</h1><p>{phase}　最近更新 {utc()}（UTC）</p>'
    page+=f'<p>历史运动投影至少覆盖一个像素的帧数　{geom}</p><p>每轮遍历 1,333 张训练图并验证南区 370 张。表中损失和 mIoU 来自最近完整轮，“逐批”记录每次参数更新。</p>'
    page+='<section><table><thead><tr>'+''.join(f'<th>{x}</th>' for x in ['方法','种子','状态','完成轮次','成功更新','训练损失','验证损失','南区 mIoU','记录'])+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></section>'
    page+=final+f'<h2>种子 {focus} 的训练曲线</h2>'+chart(metrics,'四类南区 mIoU',True)+chart(loss_data,NAMES[active]+'的损失')
    page+='<p><a href="protocol.json">实验设置</a> · <a href="geometry_complete.json">数据覆盖</a></p></main></html>'
    target=HERE/'训练实况.html'
    temp=target.with_suffix('.part.html')
    temp.write_text(page,encoding='utf-8')
    temp.replace(target)

if __name__=='__main__':
    render()
