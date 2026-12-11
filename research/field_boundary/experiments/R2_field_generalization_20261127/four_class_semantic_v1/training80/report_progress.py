"""Publish an offline, automatically refreshing view of real batch and validation measurements."""
import argparse
import base64
import csv
import fcntl
import html
import io
import os
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
import numpy as np
from files import OUT, ROOT, contract, read, run_folder, utc, write_csv

font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
CLASSES = ('未收割作物','道路','已收区','不可通行区')
COLORS = ('#087a64','#d26828','#4270b1','#8958a6')
ZONE = ZoneInfo('America/New_York')
CSS = """
*{box-sizing:border-box}body{font:16px/1.55 system-ui,sans-serif;margin:0;background:#f2f5f6;color:#142d30}
main{max-width:1160px;margin:auto;padding:28px 28px 55px}h1{font-size:32px;margin:0 0 3px}h2{font-size:21px;margin:23px 0 9px}
p{margin:8px 0}.meta{color:#455e61}a{color:#096c60;text-underline-offset:3px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:12px;margin:17px 0}
.card,section{background:#fff;border:1px solid #d8e1e1;border-radius:10px;padding:13px 16px}
.card b{display:block;font-size:24px;font-variant-numeric:tabular-nums}.card span{color:#4d6264;font-size:14px}
.track{height:8px;background:#dce6e5;border-radius:6px;overflow:hidden}.track i{display:block;height:100%;background:#0a7c68}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums;border-block:2px solid #273c3d}
th,td{text-align:right;padding:7px 9px;border:0}th{color:#405759;border-bottom:1px solid #536667}th:first-child,td:first-child{text-align:left}
.scroll{overflow:auto}img{width:100%;height:auto;display:block}.links a{margin-right:14px}
@media(max-width:650px){main{padding:13px}.card{padding:8px 10px}h1{font-size:25px}}
"""

def eastern(stamp):
    return datetime.fromisoformat(stamp).astimezone(ZONE).strftime('%m-%d %H:%M:%S %Z')

def pct(x):
    return '—' if x is None else f'{100*x:.2f}%'

def dec(x):
    return '—' if x is None else f'{x:.4f}'

def link(path,title):
    return '<a href="' + quote(str(path.relative_to(OUT))) + '">' + html.escape(title) + '</a>'

def north_results(names, methods, seed_count):
    with (OUT/'北区测试汇总.csv').open(encoding='utf-8-sig', newline='') as stream:
        values = {(r['method'], r['metric']): r for r in csv.DictReader(stream)}
    rows = []
    for method in methods:
        metrics = [values[method, key] for key in ('miou', 'iou_0', 'iou_1', 'iou_2', 'iou_3')]
        if any(int(r['seeds']) != seed_count for r in metrics):
            raise ValueError('Incomplete northern test summary')
        mean, sd = (100 * float(metrics[0][key]) for key in ('mean', 'sample_sd'))
        cells = [html.escape(names[method]), f'{mean:.2f} ± {sd:.2f}']
        cells.extend(f"{100 * float(r['mean']):.2f}" for r in metrics[1:])
        rows.append('<tr>' + ''.join(f'<td>{c}</td>' for c in cells) + '</tr>')
    columns = ('方法', '四类 mIoU（%）', *(name + ' IoU（%）' for name in CLASSES))
    headings = ''.join(f'<th scope="col">{name}</th>' for name in columns)
    links = ' '.join(link(OUT/path, title) for path, title in (
        ('北区各次测试.csv', '18 次独立测试明细'), ('北区测试汇总.csv', '均值与标准差'),
        ('北区配对比较.json', '同一种子的差值')))
    media = OUT / '训练报告与分割视频'
    downloads = ' '.join(link(media / filename, label) for filename, label in (
        ('四类语义分割训练报告.pdf', '图表报告（PDF）'),
        ('四类语义分割训练报告.docx', '可编辑报告（Word）'),
        ('北区连续实录_三模型分割对照.mp4', '连续实录分割（36 秒）'),
        ('北区160张标注_六模型分割核对.mp4', '160 张人工标注核对（2 分 08 秒）'),
    ) if (media / filename).is_file())
    download_row = f'<p class="links">{downloads}</p>' if downloads else ''
    return (
        '<h2 id="north-results">北区独立测试结果</h2>'
        '<p>训练集 1,333 张，南区 370 张用于选模。每次训练完成 80 轮后，'
        '使用南区 mIoU 最高的权重，在同一批北区 160 张图上测试。</p>'
        f'{download_row}'
        f'<section class="scroll"><table><thead><tr>{headings}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></section>'
        '<p class="meta">各类别显示三个种子的平均 IoU。mIoU 的 ± 表示种子间的样本标准差。'
        '测试图来自一个作业区的两段录包，分别为 10 张与 150 张。</p>'
        f'<p class="links">{links}</p>'
    )

def publish(path,blob):
    # A stable inode also works for clients reading this directory over SMB.
    mode='r+b' if path.exists() else 'w+b'
    with path.open(mode) as f:
        f.seek(0);f.write(blob);f.truncate();f.flush()

def tail_steps(path,limit=140):
    if not path.exists():
        return []
    with path.open('rb') as f:
        first=f.readline().decode().strip().split(',')
        header=f.tell();f.seek(0,2);end=f.tell()
        f.seek(max(header,end-45000))
        if f.tell()>header:
            f.readline()
        lines=f.read().splitlines(keepends=True)
    rows=[]
    for line in lines:
        if not line.endswith(b'\n'):
            continue
        parts=line.decode().strip().split(',')
        if len(parts)==len(first):
            row=dict(zip(first,parts))
            if row.get('update','').isdigit():
                rows.append(row)
    return rows[-limit:]

def draw(folder,title,seed,history,steps):
    fig=plt.figure(figsize=(11.1,6.05),dpi=120,layout='constrained')
    grid=fig.add_gridspec(2,2,height_ratios=[1.45,1])
    loss=fig.add_subplot(grid[0,0]); iou=fig.add_subplot(grid[0,1]); batch=fig.add_subplot(grid[1,:])
    fig.suptitle(f'{title}   ·   种子 {seed}   ·   已完成 {len(history)}/80 轮',fontsize=14,fontweight='bold')
    ep=[r['epoch'] for r in history]
    for ax,t,x,y in ((loss,'完整轮次的加权交叉熵','训练轮次','损失'),
                      (iou,'南区 370 张的分割表现','训练轮次','IoU（%）'),
                      (batch,'最近的逐批训练损失','累计成功更新次数','损失')):
        ax.set(title=t,xlabel=x,ylabel=y)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True,nbins=7))
        ax.grid(axis='y',alpha=.22)
    if ep:
        loss.plot(ep,[r['train_loss'] for r in history],'-o',color='#087a64',label='训练',ms=2.5)
        loss.plot(ep,[r['validation']['loss'] for r in history],'-o',color='#ce6938',label='南区验证',ms=2.5)
        loss.legend(ncol=2,fontsize=8)
        for c,(name,color) in enumerate(zip(CLASSES,COLORS)):
            xs=[r['epoch'] for r in history if r['validation']['iou'][c] is not None]
            ys=[100*r['validation']['iou'][c] for r in history if r['validation']['iou'][c] is not None]
            iou.plot(xs,ys,'-o',color=color,label=name,lw=1.3,ms=2.2)
        iou.plot(ep,[100*r['validation']['miou'] for r in history],'k--',marker='o',ms=2.2,lw=1.5,label='四类平均')
        iou.set_ylim(0,101)
        iou.legend(ncol=3,fontsize=7,loc='upper center')
        for ax in (loss,iou):
            ax.set_xlim(.8,max(2.2,ep[-1]+.3))
    else:
        for ax in (loss,iou):
            ax.text(.5,.5,'等待首轮南区验证完成',ha='center',va='center',transform=ax.transAxes)
    if steps:
        x=[int(r['update']) for r in steps];y=[float(r['batch_loss']) for r in steps]
        batch.plot(x,y,color='#8ba9bf',lw=1,marker='.' if len(x)<10 else None,label='每批实测')
        if len(x)>=10:
            batch.plot(x[9:],np.convolve(y,np.ones(10)/10,'valid'),color='#244f71',lw=1.8,label='最近 10 批均值')
        batch.legend(ncol=2,fontsize=8)
    else:
        batch.text(.5,.5,'等待首批参数更新',ha='center',va='center',transform=batch.transAxes)
    buf=io.BytesIO();fig.savefig(buf,format='png',facecolor='white');plt.close(fig)
    raw=buf.getvalue();publish(folder/'curves.png',raw)
    return base64.b64encode(raw).decode('ascii')

def write_aggregate(jobs):
    rows=[];cols=None
    for method,seed in jobs:
        path=run_folder(method,seed)/'epochs.csv'
        if path.is_file():
            with path.open(newline='') as f:
                reader=csv.DictReader(f)
                if reader.fieldnames:
                    cols=['method','seed']+reader.fieldnames
                    rows.extend(dict(method=method,seed=seed,**r) for r in reader)
    if cols:
        write_csv(OUT/'逐轮训练指标.csv',cols,rows)

def dashboard(cache):
    p,_=contract()
    state=read(OUT/'suite_state.json')
    jobs=[tuple(j) for j in state['jobs']]
    names={m['id']:m['name'] for m in p['design']['variants']}
    active=(state.get('method',jobs[-1][0]),state.get('seed',jobs[-1][1]))
    method,seed=active
    folder=run_folder(*active)
    folder.mkdir(exist_ok=True,parents=True)
    data=read(folder/'history.json') if (folder/'history.json').exists() else {}
    history=data.get('epochs',[])
    live=read(folder/'live.json') if (folder/'live.json').exists() else {}
    steps=tail_steps(folder/'steps.csv')
    latest=steps[-1] if steps else {}
    key=(method,seed,len(history),int(latest.get('update',0))//65,bool(steps))
    if cache.get('chart_key')!=key:
        cache['image']=draw(folder,names[method],seed,history,steps)
        cache['chart_key']=key
    completed=[]
    for job in jobs:
        jobfolder=run_folder(*job)
        if (jobfolder/'complete.json').exists():
            completed.append(job)
            if job not in cache['finished']:
                jhist=read(jobfolder/'history.json')['epochs']
                draw(jobfolder,names[job[0]],job[1],jhist,tail_steps(jobfolder/'steps.csv'))
                cache['finished'].add(job)
    aggkey=(len(completed),active,len(history))
    if cache.get('agg_key')!=aggkey:
        write_aggregate(jobs);cache['agg_key']=aggkey
    cur=int(live.get('epoch',latest.get('epoch',0)))
    num=int(live.get('batch',latest.get('batch',0)))
    updates=int(live.get('update',latest.get('update',0)))
    phase={'loading':'正在加载数据','training':'正在训练','validating':'正在验证','complete':'已完成'}.get(live.get('phase'),'正在启动')
    if state['phase'] in ('failed','retrying','testing','test_failed','complete'):
        phase={'failed':'训练中断','retrying':'正在重试当前训练','testing':'正在评测北区','test_failed':'北区评测中断','complete':'全部完成'}[state['phase']]
    if state['phase']=='running':
        try: os.kill(state['pid'],0)
        except ProcessLookupError: phase='训练队列已停止'
    last=history[-1]['validation'] if history else {}
    hbest=data.get('best_epoch',0)
    btext=pct(data.get('best_miou'))+f' · 第 {hbest} 轮' if hbest else '等待验证'
    cards=[('完整轮次',f'{len(history)} / 80'),('累计有效更新',f'{updates:,}'),('当前轮训练损失',dec(live.get('train_loss_so_far',history[-1]['train_loss'] if history else None))),
           ('最近南区 mIoU',pct(last.get('miou'))),('最佳南区 mIoU',btext)]
    cards_html=''.join(f'<div class="card"><span>{k}</span><b>{v}</b></div>' for k,v in cards)
    epochrows=''
    for r in reversed(history[-10:]):
        e=r['validation']
        cells=[r['epoch'],f'{r["updates"]:,}',dec(r['train_loss']),dec(e['loss']),*[pct(x) for x in e['iou']],pct(e['miou'])]
        epochrows+='<tr>'+''.join(f'<td>{x}</td>' for x in cells)+'</tr>'
    if not epochrows:
        epochrows='<tr><td colspan="9">首轮完成后显示 370 张验证图的实测值。</td></tr>'
    batchrows=''
    for r in reversed(steps[-6:]):
        cells=[r['update'],r['epoch'],r['batch'],r['frames_this_epoch'],dec(float(r['batch_loss'])),f"{float(r['lr_encoder']):.3g}",f"{float(r['lr_decoder']):.3g}"]
        batchrows+='<tr>'+''.join(f'<td>{x}</td>' for x in cells)+'</tr>'
    queue=''
    for m in p['design']['main_comparison']:
        cells=[html.escape(names[m])]
        for s in p['training']['seeds']:
            job=run_folder(m,s)
            if (m,s) in completed:
                chk=read(job/'complete.json')
                cells.append(link(job/'curves.png','已完成')+' · '+link(job/'epochs.csv',pct(chk['best_miou'])))
            elif (m,s)==active:
                cells.append(html.escape(phase)+f' · {len(history)}/80')
            else:
                cells.append('排队中')
        queue+='<tr>'+''.join('<td>'+str(c)+'</td>' for c in cells)+'</tr>'
    links=[link(folder/name,title) for name,title in (('steps.csv','当前逐批数据 CSV'),('epochs.csv','当前逐轮数据 CSV'),('curves.png','当前曲线 PNG')) if (folder/name).is_file()]
    if (OUT/'逐轮训练指标.csv').is_file():links.append(link(OUT/'逐轮训练指标.csv','全部已完成轮次 CSV'))
    if (OUT/'北区测试汇总.csv').is_file():links.append(link(OUT/'北区测试汇总.csv','北区测试汇总'))
    if state['phase'] in ('failed','retrying','test_failed'):
        links.append(link(folder/'training.log' if state['phase']!='test_failed' else OUT/'queue.log','运行日志'))
    refresh='' if state['phase'] in ('complete','failed','test_failed') else '<meta http-equiv="refresh" content="8">'
    title = '四类语义分割训练实况'
    timing = eastern(utc()) + (' · 每 8 秒刷新' if refresh else '')
    result_table = ''
    if state['phase'] == 'complete':
        title = '四类语义分割训练结果'
        timing = '训练与测试完成于 ' + eastern(state['utc'])
        result_table = north_results(names, p['design']['main_comparison'], len(p['training']['seeds']))
    doc=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">{refresh}
<title>AutoHar · {title}</title><style>{CSS}</style></head><body><main>
<h1>{title}</h1><div class="meta">AutoHar 第一篇论文 · {timing}</div>
{result_table}
<h2>{names[method]} · 种子 {seed}</h2>
<p>{phase}　当前第 {cur} 轮，第 {num} / 167 批。整组进度 {len(completed)} / {len(jobs)} 次训练完成。</p>
<div class="track"><i style="width:{min(100.,100*updates/13360):.3f}%"></i></div><div class="cards">{cards_html}</div>
<section><img alt="当前方法的训练损失、南区逐类 IoU 与最近批次的实测损失" src="data:image/png;base64,{cache['image']}"></section>
<p class="links">{' '.join(links)}</p><h2>最近 10 个完整轮次</h2><section class="scroll"><table><thead><tr>
<th>轮次</th><th>累计更新</th><th>训练损失</th><th>验证损失</th><th>未收割 IoU</th><th>道路 IoU</th><th>已收 IoU</th><th>不可通行 IoU</th><th>mIoU</th></tr></thead><tbody>{epochrows}</tbody></table></section>
<h2>最近 6 批</h2><section class="scroll"><table><thead><tr><th>累计更新</th><th>轮次</th><th>轮内批次</th><th>本轮已见图像</th><th>本批损失</th><th>编码器学习率</th><th>解码器学习率</th></tr></thead><tbody>{batchrows}</tbody></table></section>
<h2>各次训练曲线与南区最佳 mIoU</h2><section class="scroll"><table><tr><th>方法</th><th>2411</th><th>7351</th><th>9817</th></tr>{queue}</table></section>
<p class="meta">每轮训练 1,333 张，南区验证 370 张。每种方法每个种子固定 80 轮，按南区四类平均 IoU 选模。北区 160 张用于全部选模完成后的最终评测。CSV 中的 IoU 以 0 至 1 记录。</p></main></body></html>"""
    publish(OUT/'训练实况.html',doc.encode('utf-8'))
    return state['phase'] in ('complete','failed','test_failed')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');args=parser.parse_args()
    cache={'finished':set()}
    with (OUT/'.report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                if dashboard(cache) or args.once:
                    return
            except (FileNotFoundError, ValueError, OSError) as err:
                if args.once:raise
                print(utc(),repr(err),flush=True)
            time.sleep(6)

if __name__=='__main__':
    main()
