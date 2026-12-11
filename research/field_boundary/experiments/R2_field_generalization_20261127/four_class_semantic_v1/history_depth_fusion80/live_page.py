"""Publish the current verified epoch/batch and link the auto-updating raw logs."""
from html import escape
from history_spec import OUT,SEEDS,folder,read,utc
from progress import STYLE,atomic_html

def publish(phase,detail=''):
    body=['<!doctype html><html lang="zh-CN"><meta charset="utf-8">']
    if phase!='已完成':
        body.append('<meta http-equiv="refresh" content="20">')
    body.append('<title>历史点云深度训练实况</title><style>'+STYLE+'</style><main><h1>历史点云深度训练实况</h1>')
    body.append(f'<p>{escape(phase)}　{escape(detail)}</p><p>每组固定 80 轮，每轮 1,333 张训练图、167 次参数更新。每轮结束后用南区 370 张图验证。</p>')
    body.append('<table><thead><tr>'+''.join('<th>'+x+'</th>' for x in ('种子','完成轮次','当前批次','训练损失','南区损失','南区 mIoU','训练记录'))+'</tr></thead><tbody>')
    for seed in SEEDS:
        f=folder('history',seed)
        h=read(f/'history.json')['epochs'] if (f/'history.json').exists() else []
        l=read(f/'live.json') if (f/'live.json').exists() else {}
        stage='完成' if l.get('phase')=='complete' else (f"{l['epoch']} 轮 {l.get('batch',0)}/167" if l.get('batch') else '等候')
        stats=[f"{h[-1]['train_loss']:.4f}",f"{h[-1]['validation']['loss']:.4f}",f"{h[-1]['validation']['miou']:.2%}"] if h else ['—']*3
        href=f'runs/seed_{seed}'
        links=f'<a href="{href}/steps.csv">逐批</a>　<a href="{href}/epochs.csv">逐轮</a>' if (f/'steps.csv').exists() else '—'
        cells=[seed,f'{len(h)}/80',stage,*stats,links]
        body.append('<tr>'+''.join('<td>'+str(x)+'</td>' for x in cells)+'</tr>')
    body.append('</tbody></table>')
    if (OUT/'历史深度分割报告.html').exists():
        body.append('<p><a href="历史深度分割报告.html">打开训练曲线、逐类成绩和测试视频</a></p>')
    body.append('<p>最近更新 '+utc()+'（UTC）</p></main></html>')
    atomic_html(OUT/'训练实况.html',''.join(body))
