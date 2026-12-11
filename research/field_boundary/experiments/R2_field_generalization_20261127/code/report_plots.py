"""Render the area split and the controlled sample-size comparisons for the local paper report."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from pathlib import Path

FC='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
if not Path(FC).is_file():FC='/System/Library/Fonts/Hiragino Sans GB.ttc'
font_manager.fontManager.addfont(FC)
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=FC).get_name(),'axes.unicode_minus':False,
                     'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white',
                     'axes.labelcolor':'#253944','axes.edgecolor':'#82939c','text.color':'#1e3641','xtick.color':'#334e5a','ytick.color':'#334e5a'})
TYPES=['接茬线','道路边','不可通行区边'];PALETTE=['#007c82','#b25a19','#495f9c']
def curves(root,results):
    names=['east_400','east_more_same','east_plus_west','all_october','all_train']
    ticks=['东区\n400','同区 / 加西区\n各 730','十月两区\n1,304','另加九月\n1,333']
    x=np.array([0,.86,1.14,2,3]);fig,axes=plt.subplots(1,3,figsize=(11.5,3.9))
    for j,(ax,col) in enumerate(zip(axes,PALETTE)):
        series=np.stack([np.array(results[('full',key)])[:,j+2] for key in names])
        means=series.mean(1);sd=series.std(1,ddof=1)
        for arm in ([0,1,3,4],[0,2,3]):
            ax.plot(x[arm],means[arm],color=col,lw=1.1,alpha=.55,zorder=1)
        for seed,dx in enumerate((-.037,0,.037)):
            ax.scatter(x+dx,series[:,seed],s=14,c=col,alpha=.43,lw=0,zorder=2)
        ax.errorbar(x,means,sd,color=col,fmt='D',elinewidth=1.4,capsize=3.5,ms=5,zorder=3)
        ax.set_title(TYPES[j],fontsize=13,loc='left',weight='bold');ax.set_xticks([0,1,2,3],ticks,fontsize=9)
        ax.set_xlim(-.28,3.27);ax.set_ylim(0,max(np.max(series)*1.17,np.max(means+sd)*1.08));ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_axisbelow(True);ax.grid(axis='y',color='#dce4e6',lw=.8)
    axes[0].set_ylabel('边界 F1（%）');fig.subplots_adjust(left=.068,right=.989,bottom=.27,top=.85,wspace=.24)
    fig.text(.068,.06,'圆点为三次训练，菱形与误差线为均值及标准差。730 帧的两组共享 400 帧起点，左侧另加东区，右侧另加西区。各面板纵轴独立。',size=9)
    fig.savefig(root/'学习曲线.png',dpi=175);plt.close(fig)
def areas(root):
    rows=list(csv.DictReader((root/'split/work_area_split.csv').open(encoding='utf-8-sig')))
    loc={r['sample_id']:r for r in csv.DictReader((root/'split/frame_locations.csv').open()) if r['latitude_deg']}
    fig,axes=plt.subplots(1,3,figsize=(10.4,3.7));styles={'sep_area':('九月训练区','#677e3d'),'oct_east':('十月东区 · 训练','#298d8c'),
        'oct_west':('十月西区 · 训练','#485f98'),'nov_north':('北区 · 封存','#946036'),'nov_south':('南区 · 验证','#9a4c77')}
    for ax,grp,title in zip(axes,[['sep_area'],['oct_west','oct_east'],['nov_south','nov_north']],['九月','十月','十一月']):
        points={g:np.array([(float(loc[r['sample_id']]['latitude_deg']),float(loc[r['sample_id']]['longitude_deg'])) for r in rows if r['area']==g and r['sample_id'] in loc]) for g in grp}
        origin=np.concatenate(list(points.values())).mean(0)
        for g,pts in points.items():
            y,x=(pts-origin).T*np.pi/180*6371008.8;x*=np.cos(origin[0]*np.pi/180)
            name,col=styles[g];ax.scatter(x,y,s=7,alpha=.77,color=col,lw=0,label=name)
        ax.set_title(title,loc='left',fontsize=13,weight='bold');ax.set_aspect('equal',adjustable='datalim');ax.grid(color='#e0e7e8',lw=.7)
        ax.set_xlabel('向东（m）');ax.legend(frameon=False,loc='best',fontsize=8.2,handlelength=1.1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4));ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].set_ylabel('向北（m）')
    fig.subplots_adjust(left=.078,right=.979,bottom=.25,top=.9,wspace=.40)
    fig.text(.078,.055,'点为带固定解的标注帧位置。每幅图使用当地原点和独立比例尺。十一月两组最近的标注位置相距 657.4 m。',fontsize=9)
    fig.savefig(root/'作业区划分.png',dpi=155);plt.close(fig)
