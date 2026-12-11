"""Publish real optimizer and validation records during the sequential comparison."""
import html
import json
import os
from paths import ARMS, NAMES, OUT, SEEDS, read, run_dir, utc
from dashboard import chart

COLORS={'attention':'#647474','spread':'#007e78','quality':'#bd6027'}
PHASE={'queued':'排队','loading':'载入','training':'训练','validating':'南区验证','complete':'完成','preflight':'训练前核验','assessment':'已锁定权重，正在评测','failed':'中断','retrying':'从整轮恢复'}
def optional(path):
    return read(path) if path.is_file() else {}
def stable_write(path, payload):
    # Rolling outputs on the shared volume retain their inode for remote readers.
    with path.open('r+b' if path.exists() else 'w+b') as stream:
        stream.write(payload);stream.truncate();stream.flush();os.fsync(stream.fileno())

def render(snapshot=False):
    state=optional(OUT/'queue_state.json')
    rows=[]; curves=[];observations=[]
    if snapshot:
        (OUT/'当前逐轮记录').mkdir(exist_ok=True)
    for seed in SEEDS:
        ms=[];ls=[];validation_loss=[]
        for arm in ('attention',*ARMS):
            root=run_dir(arm,seed)
            live=optional(root/'live.json')
            hist=optional(root/'history.json').get('epochs',[])
            latest=hist[-1] if hist else {}
            phase=live.get('phase','queued')
            loss=latest.get('train_loss')
            valid=latest.get('validation',{})
            src=('..'+'/motion_semantic_prior80/' if arm=='attention' else '')+f'runs/{arm}/seed_{seed}/'
            epoch_link=src+'epochs.csv'
            if snapshot and (root/'epochs.csv').is_file():
                epoch_link=f'当前逐轮记录/{arm}_{seed}.csv'
                target=OUT/epoch_link
                record=(root/'epochs.csv').read_bytes()
                if not target.exists() or target.read_bytes()!=record:
                    stable_write(target,record)
            links=(f'<a href="{epoch_link}">逐轮</a> · <a href="{src}steps.csv">逐批</a>' if (root/'steps.csv').exists() else '')
            observations.append(dict(arm=arm,seed=seed,phase=phase,completed_epochs=len(hist),batch=live.get('batch'),
                                     epoch=live.get('epoch'),update=live.get('update'),latest=latest and
                                     dict(train_loss=latest['train_loss'],val_loss=valid['loss'],miou=valid['miou'])))
            step=live.get('batch',0); active=(f"第 {live.get('epoch',0)} 轮，第 {step}/167 批" if phase in ('training','validating') else PHASE.get(phase,phase))
            cells=[NAMES[arm],str(seed),active,str(len(hist)),str(live.get('update',0)),
                   f'{loss:.4f}' if loss is not None else '—',f"{valid['loss']:.4f}" if valid else '—',
                   f"{100*valid['miou']:.2f}%" if valid else '—']
            rows.append('<tr>'+''.join('<td>'+html.escape(c)+'</td>' for c in cells)+'<td>'+links+'</td></tr>')
            if hist:
                ms.append((NAMES[arm],COLORS[arm],[r['validation']['miou'] for r in hist]))
                ls.append((NAMES[arm],COLORS[arm],[r['train_loss'] for r in hist]))
                validation_loss.append((NAMES[arm],COLORS[arm],[r['validation']['loss'] for r in hist]))
        curves.append(f'<h3>种子 {seed}</h3>'+chart(ms,'南区四类 mIoU',True)+chart(ls,'训练损失')+chart(validation_loss,'南区验证损失'))
    title='点云取点与图块权重的 80 轮对照'
    heads=['方法','种子','状态','已完成轮数','成功更新','训练损失','验证损失','南区 mIoU','原始记录']
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="15"><title>'+title+'</title><style>body{margin:32px auto;max-width:1120px;padding:0 20px;font:16px/1.6 system-ui;color:#20383b}section{overflow-x:auto}table{width:100%;border-collapse:collapse;border-block:2px solid #264247;font-variant-numeric:tabular-nums}thead{border-bottom:1px solid}th,td{text-align:left;padding:6px;white-space:nowrap}svg{max-width:640px;width:100%;font:13px system-ui}a{color:#126f6c}h1{font-size:30px}</style><main>'
    page+='<h1>'+title+'</h1><p>'+PHASE.get(state.get('phase','queued'),state.get('phase','排队'))+'　更新时间 '+utc()+'（UTC）</p>'
    page+='<p>训练 1333 帧，每轮完整验证南区 370 帧。原模型是已完成的同种子基线。损失和 mIoU 取最近完整轮，逐批记录持续更新。</p>'
    if (OUT/'分割对照结果.html').exists():
        page+='<p><a href="分割对照结果.html">南北区分割成绩与配对差值</a></p>'
    if (OUT/'south_geometry.json').exists():
        g=read(OUT/'south_geometry.json')
        page+=f"<p>南区共有 {g['total']} 个图块内部标有未收割作物和已收区直接相接。原取点能读取两侧的有 {g['baseline_both']} 个，新取点为 {g['spread_both']} 个。</p>"
    page+='<section><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in heads)+'</tr></thead><tbody>'+''.join(rows)+'</tbody></table></section>'
    page+='<h2>按种子比较训练曲线</h2>'+''.join(curves)+'<p><a href="protocol.json">固定实验设置</a></p></main></html>'
    if snapshot:
        stable_write(OUT/'训练曲线.html',page.encode('utf-8'))
        stable_write(OUT/'当前训练进度.json',(json.dumps(dict(queue=state,runs=observations,utc=utc()),ensure_ascii=False)+'\n').encode('utf-8'))
        return
    target=OUT/'训练实况.html';tmp=target.with_name(f'.progress.{os.getpid()}.html')
    tmp.write_text(page,encoding='utf-8');tmp.replace(target)

if __name__=='__main__':
    render()
