"""Plot the measured pilot loss from all six short RGB runs."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parent
PILOT=ROOT.parent
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if not Path(FONT).is_file():
    FONT='/System/Library/Fonts/Hiragino Sans GB.ttc'
font_manager.fontManager.addfont(FONT)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=FONT).get_name(),'axes.unicode_minus':False,
                     'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,
                     'text.color':'#193c3b','axes.labelcolor':'#304e4a','xtick.color':'#485e5b','ytick.color':'#485e5b',
                     'axes.edgecolor':'#a4b8b2','savefig.facecolor':'white'})
INK=['#007f76','#a35516','#53529c']
SEEDS=[2411,7351,9817]
TABLE='短程预实验损失记录.csv'
def main():
    sizes=[336,168]
    boundary=336*8/1333
    fig,axes=plt.subplots(1,2,figsize=(10.7,4.8),sharey=True)
    rows=[]
    for arm,ax,title in zip(('old','restored'),axes,('旧边界标签','恢复后的边界标签')):
        for color,seed in zip(INK,SEEDS):
            path=PILOT/'runs'/f'{seed}_{arm}'/'progress.jsonl'
            records=[json.loads(row) for row in path.read_text().splitlines()]
            for phase,total,offset in zip(('warm','fine'),sizes,(0,sizes[0])):
                selected=[r for r in records if r['phase']==phase]
                assert [r['step'] for r in selected]==list(range(32,total,32))+[total]
                steps=[offset+r['step'] for r in selected];x=[s*8/1333 for s in steps];y=[r['mean_loss'] for r in selected]
                ax.plot(x,y,color=color,lw=1.65,marker='o',ms=3.3,label=str(seed) if phase=='warm' else None)
                prev=0
                for r,xe,st in zip(selected,x,steps):
                    rows.append((arm,seed,phase,st,xe,r['step']-prev,r['mean_loss']))
                    prev=r['step']
        ax.axvspan(0,boundary,color='#eff5f2',zorder=-2)
        ax.axvline(boundary,color='#5e7973',ls='--',lw=.9)
        ax.set_xlim(0,3.1);ax.set_ylim(bottom=0)
        ax.set_xticks([0,0.5,1,1.5,2,2.5,3]);ax.grid(axis='y',color='#dde6e2',lw=.7)
        ax.set_xlabel('等效训练轮数');ax.set_title(title,loc='left',size=14,weight='bold',pad=9)
    axes[0].set_ylabel('联合训练损失')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,title=None,loc='upper right',bbox_to_anchor=(.97,.97),frameon=False)
    fig.text(.075,.895,'短程 RGB 预实验的实际训练损失',fontsize=19,weight='bold')
    fig.text(.075,.82,'浅色区只训练解码器和输出头，虚线右侧微调整个网络。三种颜色表示三个随机种子。',fontsize=10)
    fig.subplots_adjust(left=.075,right=.985,bottom=.22,top=.71,wspace=.18)
    fig.text(.075,.08,'每个点取自训练日志，是该记录窗口内的批次平均值。横轴以 1,333 张图计一轮。',fontsize=9)
    fig.text(.075,.033,'原实验仅在最后评分，未记录中途验证指标。',fontsize=9)
    fig.savefig(ROOT/'短程RGB训练损失.png',dpi=175);plt.close(fig)
    with (ROOT/TABLE).open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.writer(out);w.writerow(['训练标签','随机种子','阶段','累计更新步','等效训练轮数','该点汇总的步数','平均联合训练损失']);w.writerows(rows)
    assert len(rows)==102
if __name__=='__main__':
    main()
