"""A self-contained, refreshing local training page with real step and epoch data."""
from html import escape
import os

from pixel_spec import ARMS, NAMES, OUT, SEEDS, folder, read, utc

STYLE = """body{font:16px system-ui,sans-serif;color:#183139;background:#fff;max-width:1080px;margin:36px auto;padding:0 22px}h1{font-size:28px}p{line-height:1.6}table{border-collapse:collapse;width:100%;border-top:2px solid #203840;border-bottom:2px solid #203840;margin:20px 0}th{border-bottom:1px solid #43575d}td,th{padding:7px 8px;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}a{color:#006b67}small{color:#52666a}svg{display:block;width:100%;height:auto}"""
def atomic_html(path,s):
    temp=path.with_suffix('.tmp.html')
    temp.write_text(s,encoding='utf-8')
    os.replace(temp,path)

def spark(histories):
    width,height=900,205
    coords=lambda e,v:(57+(e-1)*812/79,166-(v-.30)*131/.40)
    rows=['<svg viewBox="0 0 900 205" role="img" aria-label="南区逐轮验证 mIoU 曲线">']
    for val in (.30,.40,.50,.60,.70):
        _,y=coords(1,val)
        rows.append(f'<path d="M57 {y}h812" stroke="#d4ddde"/><text x="7" y="{y+4}" font-size="12">{val:.0%}</text>')
    for e in (1,20,40,60,80):
        x,_=coords(e,.3)
        rows.append(f'<text x="{x}" y="190" text-anchor="middle" font-size="12">{e}</text>')
    for method,seed,records in histories:
        color={'rgb':'#74848a','measured':'#007b75','local_fill':'#bf5e23'}[method]
        dash={2411:'none',7351:'6 3',9817:'2 3'}[seed]
        xy=' '.join('%.1f,%.1f'%coords(row['epoch'],row['validation']['miou']) for row in records)
        rows.append(f'<polyline points="{xy}" fill="none" stroke="{color}" stroke-width="1.7" stroke-dasharray="{dash}"/>')
    return ''.join(rows)+'</svg>'

def publish():
    state=read(OUT/'queue_state.json')
    histories=[]; table=[]
    for seed in SEEDS:
        for arm in ('rgb',*ARMS):
            path=folder(arm,seed)
            epochs=read(path/'history.json')['epochs'] if (path/'history.json').exists() else []
            histories.append((arm,seed,epochs))
            curr=read(path/'live.json') if (path/'live.json').is_file() else {}
            done=path.joinpath('complete.json').is_file()
            tag='已完成' if done else {'training':'训练','validating':'南区验证','loading':'读入数据'}.get(curr.get('phase'),'等候')
            batch='—' if done or 'batch' not in curr else f"{curr.get('epoch')} 轮，第 {curr['batch']}/167 批"
            latest=epochs[-1] if epochs else None
            nums=['—']*3 if latest is None else [f"{latest['train_loss']:.4f}",f"{latest['validation']['loss']:.4f}",f"{100*latest['validation']['miou']:.2f}%"]
            prefix='../training80/rgb' if arm=='rgb' else f'runs/{arm}'
            links=f'<a href="{prefix}/seed_{seed}/epochs.csv">逐轮</a> · <a href="{prefix}/seed_{seed}/steps.csv">逐批</a>' if latest or curr.get('batch') else '—'
            table.append('<tr>'+''.join('<td>'+str(x)+'</td>' for x in (NAMES[arm],seed,tag,f'{len(epochs)}/80',batch,*nums,links))+'</tr>')
    phase={'starting':'准备','training':'训练中','scoring':'锁定权重并评测','complete':'已完成','failed':'需要检查'}.get(state['phase'],state['phase'])
    final='<p><a href="四类语义区域分割结果.html">查看最终测试与分割画面</a></p>' if (OUT/'四类语义区域分割结果.html').exists() else ''
    before='<meta http-equiv="refresh" content="25">' if state['phase'] not in ('complete','failed') else ''
    html='<!doctype html><html lang="zh-CN"><meta charset="utf-8">'+before+'<title>像素级前融合训练实况</title><style>'+STYLE+'</style><main><h1>像素级前融合训练实况</h1>'
    html+=f'<p>{phase}　{state["finished"]}/6 组新训练已完成。每组 80 轮，每轮 1,333 帧、167 次有效更新。灰色为已完成的纯 RGB 对照，青色为实测点，橙色为实测点加局部补深度。</p>'
    html+='<table><thead><tr>'+''.join('<th>'+s+'</th>' for s in ('方法','种子','状态','完成轮次','当前批次','训练损失','南区损失','南区 mIoU','原始记录'))+'</tr></thead><tbody>'+''.join(table)+'</tbody></table>'
    html+='<h2>南区验证 mIoU</h2>'+spark(histories)+'<p>横轴为轮次。实线、长虚线和点线依次为种子 2411、7351 和 9817。</p>'+final
    html+=f'<small>最近刷新 {escape(utc())}（UTC）。北区评分使用按南区 mIoU 锁定的权重。</small></main></html>'
    atomic_html(OUT/'训练实况.html',html)
