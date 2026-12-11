"""Write the paired validation/test results and the original per-epoch trajectories."""
import csv
import html
import json
import math
from statistics import mean, stdev
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pathlib import Path
from paths import ARMS, NAMES, OUT, SEEDS, digest, read, run_dir, utc
from score import REGIONS, TITLES
from illustration import make as make_illustration

METHODS=('attention',*ARMS)
CLASSES=('未收割作物','道路','已收区','不可通行区')
COLORS={'attention':'#596c70','spread':'#00786c','quality':'#b95320'}

def save_csv(path,rows):
    with path.with_suffix('.stage').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    path.with_suffix('.stage').replace(path)

def table(head, rows):
    esc=lambda s:html.escape(str(s))
    header=''.join('<th scope="col">'+esc(c)+'</th>' for c in head)
    body=''.join('<tr>'+''.join(('<th scope="row">'+esc(c)+'</th>') if i==0 else ('<td>'+esc(c)+'</td>') for i,c in enumerate(r))+'</tr>' for r in rows)
    return '<div class="scroll"><table><thead><tr>'+header+'</tr></thead><tbody>'+body+'</tbody></table></div>'

def plot(histories,dest):
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.unicode_minus':False})
    fig,axes=plt.subplots(3,3,figsize=(12,7.7),sharex=True,sharey='row',layout='constrained')
    for col,seed in enumerate(SEEDS):
        for arm in METHODS:
            records=histories[arm,seed]
            if not records:
                continue
            xx=[r['epoch'] for r in records]
            metrics=([r['train_loss'] for r in records],[r['validation']['loss'] for r in records],[r['validation']['miou']*100 for r in records])
            for i,ys in enumerate(metrics):
                ax=axes[i,col];ax.plot(xx,ys,color=COLORS[arm],linewidth=1.3,label=NAMES[arm]);ax.grid(axis='y',alpha=.2)
                if i==2:
                    best=max(records,key=lambda r:r['validation']['miou'])
                    ax.scatter([best['epoch']],[100*best['validation']['miou']],s=26,facecolor='white',edgecolor=COLORS[arm],zorder=3)
        axes[0,col].set_title(f'随机种子 {seed}')
        axes[0,col].set_yscale('log');axes[2,col].set_xlabel('训练轮次')
        axes[2,col].set_xticks([1,20,40,60,80])
    for ax,label in zip(axes[:,0],('训练损失（对数刻度）','南区验证损失','南区验证 mIoU（%）')):
        ax.set_ylabel(label)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.savefig(dest,dpi=155,facecolor='white');plt.close(fig)

def main():
    raw=read(OUT/'results.json')
    assert raw['weight_lock']==digest(OUT/'weights_locked.json')
    result={(r['role'],r['weight']['arm'],r['weight']['seed']):r for r in raw['scores']}
    assert len(result)==18
    history={(arm,s):read(run_dir(arm,s)/'history.json')['epochs'] for arm in METHODS for s in SEEDS}
    traces=[]
    for (arm,seed),rs in history.items():
        assert len(rs)==80
        for r in rs:
            v=r['validation']
            traces.append(dict(方法=NAMES[arm],种子=seed,轮次=r['epoch'],成功更新=r['updates'],训练损失=r['train_loss'],
                南区验证损失=v['loss'],南区mIoU=v['miou'],**{c+'IoU':v['iou'][i] for i,c in enumerate(CLASSES)}))
    save_csv(OUT/'三种方法逐轮指标.csv',traces)
    plot(history,OUT/'训练曲线.png')
    example=make_illustration()
    def values(role,arm,region,idx=None):
        arr=[result[role,arm,s]['score']['regions'][region] for s in SEEDS]
        raw_values=[x['miou'] if idx is None else x['iou'][idx] for x in arr]
        return [None if value is None else 100*value for value in raw_values]
    def fmt(v):return f'{mean(v):.2f}' if v else '—'
    def average(v):return '—' if not v else f'{mean(v):.2f} ± {stdev(v):.2f}' if len(v)>1 else f'{v[0]:.2f}'
    def dif(v):return '—' if not v else f'{mean(v):+.2f}'
    series=[];tables={};perclass=[]
    for role,name in [('validation','南区验证'),('test','北区测试')]:
        rows=[]
        for reg in REGIONS:
            entries={m:values(role,m,reg) for m in METHODS}
            diffs={m:[x-y for x,y in zip(entries[m],entries['attention']) if x is not None and y is not None] for m in ARMS}
            rows.append([TITLES[reg],*[average([v for v in entries[m] if v is not None]) for m in METHODS],*[dif(diffs[m]) for m in ARMS]])
            for label,j in [('mIoU',None),*zip(CLASSES,range(4))]:
                for arm in METHODS:
                    vs=values(role,arm,reg,j)
                    ref=values(role,'attention',reg,j)
                    ds=[None if x is None or y is None else x-y for x,y in zip(vs,ref)]
                    good=[x for x in vs if x is not None];dg=[x for x in ds if x is not None]
                    series.append(dict(区域=name,评测范围=TITLES[reg],指标=label,方法=NAMES[arm],
                        **{str(s):v for s,v in zip(SEEDS,vs)},均值=mean(good) if good else '',
                        种子间标准差=stdev(good) if len(good)>1 else '',相对基线均值百分点=mean(dg) if dg else '',
                        **{'配对差值'+str(s):v for s,v in zip(SEEDS,ds)}))
            if reg in ('whole','boundary') and role=='test':
                for j,c in enumerate(CLASSES):
                    perclass.append([TITLES[reg],c,*[fmt([x for x in values(role,m,reg,j) if x is not None]) for m in METHODS]])
        tables[role]=rows
    save_csv(OUT/'南北区逐指标与配对差值.csv',series)
    ckpts=[]
    for arm in METHODS:
        ckpts.append([NAMES[arm],*[result['validation',arm,s]['weight']['epoch'] for s in SEEDS]])
    geom=[]
    for zone,file in [('南区验证','south_geometry.json'),('北区测试','north_geometry.json')]:
        g=read(OUT/file);n=g['total']
        geom.append([zone,f"{n:,}",f"{g['baseline_both']:,} ({100*g['baseline_both']/n:.2f}%)",
                     f"{g['spread_both']:,} ({100*g['spread_both']/n:.2f}%)",g['gained_both'],g['lost_both']])
    gates=[]
    for group,title in [('one_scan','所有点来自一条扫描线'),('multiple_scans','跨多条扫描线'),('under_16','1 至 15 个回波'),('full','16 个回波')]:
        g=[result['test','quality',s]['score']['gate'][group] for s in SEEDS]
        assert all(x['cells']==g[0]['cells'] for x in g)
        gates.append([title,f"{g[0]['cells']:,}",*[f"{x['mean']:.3f}" if x['mean'] is not None else '—' for x in g]])
    lead=[]
    for arm in ARMS:
        diff=lambda k:mean(np.asarray(values('test',arm,k))-np.asarray(values('test','attention',k)))
        lead.append(f"{NAMES[arm]}的北区整图 mIoU 相对原模型变化 {diff('whole'):+.2f} 个百分点，全部交界变化 {diff('boundary'):+.2f} 个百分点。")
    head=['评测范围','原模型（%）','只改取点（%）','只改权重（%）','取点差值','权重差值']
    css='''*{box-sizing:border-box}body{font:16px/1.65 system-ui;color:#20373d;background:white;margin:0}main{max-width:1160px;margin:38px auto 65px;padding:0 22px}h1{font-size:29px;line-height:1.3}h2{font-size:21px;color:#1d5455;margin-top:32px}p{margin:.6em 0}.scroll{overflow:auto;margin:14px 0 22px}table{border-collapse:collapse;border-block:2px solid #29454a;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:6px 8px;text-align:right;white-space:nowrap}th:first-child{text-align:left}thead{border-bottom:1px solid #50696b}tbody th{font-weight:500}img{width:100%;height:auto}small{color:#4e676c}a{color:#066660}summary{cursor:pointer;font-weight:650} @media print{main{margin:0;max-width:none}h2{break-after:avoid}.scroll{overflow:visible}th,td{white-space:normal}figure,table{break-inside:avoid}}'''
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>四类分割与点云对照结果</title><style>'+css+'</style><main>',
           '<h1>四类田间分割的取点与局部权重对照</h1><p>'+''.join(lead)+'</p>',
           '<p>原模型使用相机与点云的空间交叉注意力、车辆运动投影和局部时间注意力，本次沿用其已完成的三个种子。两种新设置分别重训三个种子，每次 80 轮、13360 次成功更新。训练使用 1333 帧，按南区 370 帧的整图 mIoU 选择各次权重并锁定，再评测复用的北区 160 帧。三种方法共用相机输入、历史几何、前帧语义预测、训练样本顺序与增强。</p>',
           '<p>取点对照将每个图块的回波候选范围划为 4 × 4 个子格，优先从不同位置读取实测点，并在同一子格内优先保留有效扫描线上距离或高度变化较大的点。权重对照沿用原来的格心取点方式，根据该格点数、覆盖的子格数、扫描线集中程度和有效差分比例，学习点云对图像特征的局部增量。两项改动分别相对原模型比较。</p>',
           '<h2>北区分割表现</h2><p>各项为三个种子的均值 ± 样本标准差。差值使用同种子配对，单位为百分点。交界按四类原始区域标注计算，半径为 5 个工作像素。局部 RGB 变化按每幅图交界带内 7 × 7 邻域的 RGB 梯度能量取上下四分位。</p>',table(head,tables['test']),
           '<h2>北区各类 IoU</h2>',table(['范围','类别',*[NAMES[m]+'（%）' for m in METHODS]],perclass),
           '<img src="同一北区画面的分割对照.png" alt="固定北区实录中人工四类标注与三种模型的预测，整幅与同一位置放大"><p><small>示例预先固定为上次讨论的北区画面，预测使用种子 2411 的南区最佳权重。只有有效标注区域参与统计。</small></p>',
           '<h2>实际回波能否覆盖作物交界两侧</h2><p>仅统计图块内部有未收割作物与已收区标注直接相邻的位置，按每个回波投影处的区域标注判断落点。每帧的不同回波数、各格实际读取数与原来共享点的复用次数完全相同。</p>',
           table(['作业区','相接图块数','原取点覆盖两侧','新取点覆盖两侧','新增覆盖','失去覆盖'],geom),
           '<img src="同一作物交界的取点对照.png" alt="此前讨论的同一作物交界，候选回波、原来16点与新取16点的实测对照"><p><small>回波按投影位置的人工区域标注着色。此例与训练前讨论的是同一北区图块。新取点读取未收割作物 '+str(example[2][0])+' 点，已收区 '+str(example[2][1])+' 点。</small></p>',
           '<h2>南区验证表现</h2>',table(head,tables['validation']),
           '<details><summary>各模型的选中轮次与北区局部权重</summary>',
           table(['方法',*SEEDS],ckpts),'<p>局部权重是点云对该图块特征增量的倍率，网络初始值为 1。以下为有回波图块的实测均值。</p>',
           table(['北区图块','图块数',*SEEDS],gates),'</details>',
           '<h2>训练与验证曲线</h2><img src="训练曲线.png" alt="三个种子的训练损失、验证损失及南区整图四类 mIoU"><p><small>空心圆标出南区验证 mIoU 最高的轮次。作业区与采集条件的数量有限，结果反映这次冻结划分上的表现。</small></p>',
           '<p><a href="三种方法逐轮指标.csv">各方法 80 轮的原始值</a> · <a href="南北区逐指标与配对差值.csv">分种子分区域结果</a> · <a href="protocol.json">实验设置</a></p><p><small>逐轮原始记录中的 IoU 取值为 0 至 1。分区域成绩以百分数表示，配对差值以百分点表示。</small></p></main></html>']
    page=OUT/'分割对照结果.html'
    temp=page.with_suffix('.stage.html');temp.write_text('\n'.join(parts),encoding='utf-8');temp.replace(page)
    print('Report complete',utc(),flush=True)

if __name__=='__main__':
    main()
