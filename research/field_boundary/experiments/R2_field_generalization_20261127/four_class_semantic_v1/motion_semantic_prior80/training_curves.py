"""Update standalone, readable learning curves when a complete validation epoch is committed."""
import csv
import fcntl
import io
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

from experiment import HERE,METHODS,NAMES,SEEDS,read,run_dir

font_file=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font_file.exists():
    font_manager.fontManager.addfont(str(font_file))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font_file)).get_name()
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,
                     'font.size':10,'axes.titlelocation':'left','figure.facecolor':'white'})

def publish(path,content):
    # A stable inode prevents SMB clients from reusing a cached thumbnail or another recently replaced file.
    with path.open('r+b' if path.exists() else 'w+b') as stream:
        stream.write(content)
        stream.truncate()
        stream.flush()
        os.fsync(stream.fileno())


def plot(method,seed,rows,folder):
    epochs=[int(r['epoch']) for r in rows]
    fig,(a,b)=plt.subplots(1,2,figsize=(9.5,3.35))
    fig.subplots_adjust(left=.075,right=.982,top=.79,bottom=.20,wspace=.24)
    fig.suptitle(f'{NAMES[method]}　  种子 {seed}　  已验证 {epochs[-1]} / 80 轮',x=.055,y=.98,ha='left',weight='bold',fontsize=13)
    for ax in (a,b):
        ax.set_xlabel('训练轮次')
        ax.grid(axis='y',color='#dce5e3',linewidth=.6)
        ax.set_axisbelow(True)
        ax.set_xlim(.6,max(epochs[-1]+.4,2.4))
        ax.xaxis.get_major_locator().set_params(integer=True)
    for key,label,color in [('train_loss','训练集','#167a78'),('validation_loss','南区验证集','#bc592d')]:
        a.plot(epochs,[float(r[key]) for r in rows],color=color,marker='.',markersize=4,lw=1.65,label=label)
    a.set_title('加权交叉熵损失',fontsize=10)
    a.set_ylim(bottom=0)
    a.legend(loc='best',frameon=False,fontsize=8)
    b.set_ylim(0,100)
    b.set_title('南区四类分割 mIoU（%）',fontsize=10)
    vals=[100*float(r['miou']) for r in rows]
    b.plot(epochs,vals,color='#334d98',marker='.',markersize=5,lw=1.9)
    b.text(.98,.055,f'最近一轮 {vals[-1]:.2f}%',ha='right',transform=b.transAxes,color='#334d98')
    buffer=io.BytesIO()
    fig.savefig(buffer,dpi=155,format='png')
    plt.close(fig)
    publish(folder/'训练曲线.png',buffer.getvalue())


def refresh(versions):
    cards=[]
    changed=False
    for seed in SEEDS:
        for method in METHODS:
            folder=run_dir(method,seed)
            path=folder/'epochs.csv'
            if not path.is_file():
                continue
            version=path.stat().st_mtime_ns
            if versions.get((method,seed))!=version:
                with path.open(newline='') as st:
                    rows=list(csv.DictReader(st))
                if rows:
                    plot(method,seed,rows,folder)
                    publish(folder/'逐轮指标.csv',path.read_bytes())
                    changed=True
                versions[(method,seed)]=version
            if (folder/'训练曲线.png').is_file():
                url=folder.relative_to(HERE).as_posix()
                cards.append(f'<section><img alt="{NAMES[method]} 种子 {seed} 训练与验证曲线" src="{url}/训练曲线.png?v={version}"><p><a href="{url}/逐轮指标.csv">逐轮数据</a> · <a href="{url}/steps.csv">逐批数据</a></p></section>')
    if cards and (changed or not (HERE/'训练曲线.html').exists()):
        page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta http-equiv="refresh" content="16"><title>四类语义分割训练曲线</title><style>body{margin:24px auto;max-width:1100px;padding:0 18px;font:16px/1.5 system-ui;color:#163234}img{display:block;width:100%;height:auto}section{border-top:1px solid #ccd7d5;padding:16px 0}a{color:#006665}p{margin:.35em 0 1em}</style><main><h1>四类语义分割训练曲线</h1><p>每个点对应一轮完整训练和全部 370 张南区图像的验证。按相同种子进行正式方法对比。</p><p><a href="训练实况.html">九组训练进度</a> · <a href="南区前帧传播对照.csv">南区前帧传播对照</a></p>'''
        publish(HERE/'训练曲线.html',(page+''.join(cards)+'</main></html>').encode('utf-8'))


if __name__=='__main__':
    with (HERE/'.curves.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        versions={}
        while True:
            refresh(versions)
            state=HERE/'queue_state.json'
            if state.exists() and read(state)['phase'] in ('complete','failed'):
                break
            time.sleep(14)
