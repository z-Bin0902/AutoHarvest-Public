"""Render actual epoch measurements. A partial chart includes only finished epochs."""
import csv
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parent
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if not Path(FONT).is_file():FONT='/System/Library/Fonts/Hiragino Sans GB.ttc'
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=FONT).get_name(),'axes.unicode_minus':False,
                     'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
                     'text.color':'#183c3b','axes.labelcolor':'#304e4a','xtick.color':'#485e5b','ytick.color':'#485e5b',
                     'axes.edgecolor':'#a5b9b3','savefig.facecolor':'white'})
STYLES={'old':('旧边界标签','#536484','--','o'),'restored':('恢复后的边界标签','#007d6a','-','s')}
CATEGORIES=('接茬线','道路边','不可通行区边')
OUT_CSV=ROOT/'逐轮训练与验证指标.csv'
OUT_PNG=ROOT/'RGB逐轮训练与验证曲线.png'


def display(value):
    return '' if value is None else f'{value:.8f}'


def read_runs():
    out={}
    for name in STYLES:
        path=ROOT/name/'history.json'
        if not path.is_file():return {}
        v=json.loads(path.read_text());out[name]=v['epochs']
        assert [row['epoch'] for row in out[name]]==list(range(len(out[name])))
    return out


def export(rows):
    path=OUT_CSV.with_suffix('.tmp')
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        header=['训练标签','随机种子','完整轮数','累计更新步','本轮训练图数','训练联合损失',
                '验证联合损失','验证区域分割损失','验证边界损失','验证四类mIoU（%）','验证三类平均边界F1（%）']
        for kind in CATEGORIES:
            header.extend([kind+'_精确率（%）',kind+'_召回率（%）',kind+'_F1（%）',kind+'_匹配预测像素',
                           kind+'_预测像素',kind+'_匹配参考像素',kind+'_参考像素'])
        header+=['本轮末编码器学习率','本轮末解码器及预测头学习率','本轮梯度溢出重试次数','本轮模型训练用时（秒）','样本顺序SHA256']
        writer.writerow(header)
        for arm,history in rows.items():
            for row in history:
                v=row['validation'];loss=v['loss']
                line=[STYLES[arm][0],2411,row['epoch'],row['updates'],row.get('seen',0),display(row['train_loss']),
                      display(loss['joint']),display(loss['semantic']),display(loss['boundary']),
                      display(v['semantic_miou']*100),display(v['boundary_macro_f1']*100)]
                for i in range(3):
                    line.extend([display(v[k][i]*100) for k in ('boundary_precision','boundary_recall','boundary_f1')])
                    line.extend(v['boundary_counts'][i])
                line.extend([display(row.get('lr_encoder_last')),display(row.get('lr_head_last')),row.get('overflow_retries',0),
                             display(row.get('fit_seconds')),row.get('order_sha256','')]);writer.writerow(line)
    os.replace(path,OUT_CSV)


def plot(rows):
    fig,axes=plt.subplots(2,3,figsize=(13,7.9),sharex=True)
    location=lambda ax,title:ax.set_title(title,loc='left',pad=8,size=13,weight='bold')
    titles=('全训练集 · 联合损失','南区验证 · 联合损失','南区验证 · 区域分割 mIoU',
            '接茬线 F1 · 5 张有确认线','道路边 F1 · 2 张有确认线','不可通行区边 F1 · 6 张有确认线')
    labels=('损失','损失','mIoU（%）','F1（%）','F1（%）','F1（%）')
    for ax,title,label in zip(axes.flat,titles,labels):
        location(ax,title);ax.set_ylabel(label);ax.grid(axis='y',color='#dce6e1',lw=.8)
        ax.set_xlim(-.4,40.4);ax.set_xticks([0,5,10,15,20,25,30,35,40]);ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
    for arm,history in rows.items():
        _,col,line,mark=STYLES[arm]
        ep=[v['epoch'] for v in history];vals=[r['validation'] for r in history]
        xs=(ep[1:],ep,ep,ep,ep,ep)
        ys=([r['train_loss'] for r in history[1:]],[v['loss']['joint'] for v in vals],
            [100*v['semantic_miou'] for v in vals],
            *[[100*v['boundary_f1'][i] for v in vals] for i in range(3)])
        for ax,x,y in zip(axes.flat,xs,ys):
            ax.plot(x,y,color=col,ls=line,lw=1.65,marker=mark,ms=3,alpha=.95,markeredgewidth=0)
    for idx,ax in enumerate(axes.flat):
        if idx in (2,3,4,5):ax.set_ylim(0,max(1.,ax.get_ylim()[1]))
        if idx in (3,4,5):ax.set_xlabel('整网训练轮数')
    handles=[Line2D([0],[0],color=col,ls=ls,lw=2,marker=marker,ms=5,label=lab) for lab,col,ls,marker in STYLES.values()]
    fig.legend(handles=handles,ncol=2,loc='upper right',bbox_to_anchor=(.979,.985),frameon=False,fontsize=11)
    fig.text(.065,.928,'RGB 模型的逐轮训练与验证',size=21,weight='bold')
    old_epochs=rows['old'][-1]['epoch'];new_epochs=rows['restored'][-1]['epoch']
    sub=f'1,333 张训练图，每轮全部参与更新。36 张南区实拍用于验证。旧标签已完成 {old_epochs}/40 轮，恢复标签已完成 {new_epochs}/40 轮。'
    fig.text(.065,.87,sub,size=10.5)
    fig.subplots_adjust(left=.065,right=.983,top=.784,bottom=.153,wspace=.30,hspace=.44)
    fig.text(.065,.069,'第 0 轮为共同初始权重的验证结果。训练损失为实际更新批次的按图数加权均值，验证损失在固定核准区域汇总。',size=9.5)
    fig.text(.065,.032,'阈值固定为 0.5，边界匹配容差为 2 个工作像素。每个面板标有自己的纵轴刻度。两组共用随机种子 2411。',size=9.5)
    temp=OUT_PNG.with_name('.epoch_figure.part.png')
    fig.savefig(temp,dpi=165);plt.close(fig);os.replace(temp,OUT_PNG)


if __name__=='__main__':
    results=read_runs()
    if not results:raise SystemExit('Both epoch histories are needed.')
    export(results);plot(results)
