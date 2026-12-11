"""Render recorded input layers, training curves, and same-frame four-class predictions."""
import collections
import os
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pixel_spec import (ARMS, CLASSES, DATASET, NAMES, OUT, SEEDS, contract, estimate_path,
                        folder, manifest, raster_path, read, save_json)

FONT=subprocess.check_output(['fc-match','-f','%{file}','Noto Sans CJK SC:lang=zh-cn'],text=True).strip()
plt.rcParams.update({'font.family':FontProperties(fname=FONT).get_name(),'axes.unicode_minus':False,
                     'font.size':10,'axes.spines.right':False,'axes.spines.top':False})
COLORS={'rgb':'#536972','measured':'#007c77','local_fill':'#bf592b'}
SEMANTIC=np.array([[228,174,62],[101,135,178],[73,151,108],[150,116,153]],dtype=np.uint8)
METHODS=('rgb',*ARMS)

def middle_record(rows):
    groups=collections.defaultdict(list)
    for row in rows:
        groups[row['session']].append(row)
    group=max(sorted(groups),key=lambda s:len(groups[s]))
    ordered=sorted(groups[group],key=lambda r:r['camera_stamp_ns'])
    return ordered[len(ordered)//2]

def working_frame(row,protocol,include_label=False):
    path=(DATASET/protocol['data']['working_cache_root']/row['cache_file']).resolve()
    with np.load(path,allow_pickle=False) as f:
        return (f['rgb'],f['sem']) if include_label else f['rgb']

def input_example():
    protocol,lock=contract()
    row=middle_record(manifest('validation',protocol,lock))
    rgb=working_frame(row,protocol)
    depth=np.load(raster_path(row),allow_pickle=False)[1:-1,:,0].astype(np.float32)*50
    estimate=np.load(estimate_path(row),allow_pickle=False)[1:-1].astype(np.float32)*50
    assert not ((depth>0)&(estimate>0)).any()
    fig,axes=plt.subplots(1,3,figsize=(13.2,4.55))
    fig.subplots_adjust(left=.022,right=.934,bottom=.16,top=.89,wspace=.055)
    axes[0].imshow(rgb[1:-1],interpolation='nearest')
    axes[0].set_title('相机 RGB')
    palette=plt.get_cmap('viridis').copy()
    palette.set_bad('#202b33')
    handle=None
    for ax,array,title in zip(axes[1:],(depth,estimate),('本帧实测深度','仅在空洞内估计的深度')):
        handle=ax.imshow(np.ma.masked_less_equal(array,0),vmin=0,vmax=35,cmap=palette,interpolation='nearest')
        ax.set_title(f'{title}（{100*np.mean(array>0):.1f}% 像素）')
    for ax in axes:
        ax.axis('off')
    cb=fig.colorbar(handle,cax=fig.add_axes([.949,.245,.011,.50]),ticks=[0,10,20,30,35],extend='max')
    cb.ax.set_title('米',fontsize=10)
    fig.text(.022,.085,'深色表示该图层无数值。中、右两图共用深度颜色；上下填边已裁掉。',fontsize=10)
    fig.text(.022,.025,'南区实录　'+row['sample_id'].replace('_',' '),fontsize=9,color='#47585e')
    fig.savefig(OUT/'前融合输入实录.png',dpi=150,facecolor='white')
    plt.close(fig)

def curves():
    fig,axes=plt.subplots(3,3,figsize=(13,8),sharex=True,sharey='row',layout='constrained')
    for j,seed in enumerate(SEEDS):
        for m in METHODS:
            hist=read(folder(m,seed)/'history.json')
            rows=hist['epochs']
            x=[r['epoch'] for r in rows]
            y=[r['validation']['miou']*100 for r in rows]
            kw={'color':COLORS[m],'linewidth':1.45,'label':NAMES[m]}
            axes[0,j].plot(x,[r['train_loss'] for r in rows],**kw)
            axes[1,j].plot(x,[r['validation']['loss'] for r in rows],**kw)
            axes[2,j].plot(x,y,**kw)
            best=hist['best_epoch']
            axes[2,j].plot([best],[y[best-1]],'o',mfc='white',mec=COLORS[m],ms=5)
        axes[0,j].set_title(f'种子 {seed}')
        axes[0,j].set_yscale('log')
        axes[2,j].set_xlabel('训练轮次')
    for i,title in enumerate(('训练损失（对数刻度）','南区验证损失','南区验证 mIoU（%）')):
        axes[i,0].set_ylabel(title)
        for ax in axes[i]:
            ax.set_xlim(.5,80.5)
            ax.set_xticks([1,20,40,60,80])
            ax.grid(axis='y',alpha=.17)
    axes[0,0].legend(loc='upper right',frameon=False,fontsize=8)
    fig.savefig(OUT/'九组训练曲线.png',dpi=145,facecolor='white')
    plt.close(fig)

def paired_iou_figure(north):
    keys=('miou','iou_0','iou_1','iou_2','iou_3')
    labels=('整图 mIoU',*CLASSES)
    comparisons=(('measured-rgb','加入实测点，相对纯 RGB','measured'),
                 ('local_fill-measured','再加入局部补深度，相对实测点','local_fill'))
    limit=max(abs(v) for name,_,_ in comparisons for k in keys for v in north['paired_points'][name][k]['seeds'])
    limit=max(1.,np.ceil(limit*1.12))
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.0),sharey=True,layout='constrained')
    for ax,(name,title,method) in zip(axes,comparisons):
        ax.axvline(0,color='#698088',lw=1)
        for i,k in enumerate(keys):
            group=north['paired_points'][name][k]
            xi=group['seeds']
            ax.hlines(i,min(xi),max(xi),color='#cedbdd',lw=2,zorder=1)
            ax.scatter(xi,[i-.17,i,i+.17],s=27,facecolors='white',edgecolors=COLORS[method],zorder=3)
            ax.scatter(group['mean'],i,s=39,marker='D',color=COLORS[method],zorder=4)
        ax.set_yticks(range(len(keys)),labels=labels)
        ax.set_ylim(len(keys)-.46,-.46)
        ax.set_xlim(-limit,limit)
        ax.set_xlabel('同种子配对差值（百分点）')
        ax.set_title(title)
        ax.grid(axis='x',alpha=.14)
        ax.tick_params(axis='y',length=0)
    fig.savefig(OUT/'北区四类IoU配对差值.png',dpi=155,facecolor='white')
    plt.close(fig)

def overlay(rgb,labels,valid):
    output=(rgb.astype(np.float32)*.32).astype(np.uint8)
    output[valid]=(.52*rgb[valid]+.48*SEMANTIC[labels[valid]]).astype(np.uint8)
    return output

def prediction_media():
    protocol,lock=contract()
    rows=manifest('test',protocol,lock)
    ids=[r['sample_id'] for r in rows]
    results={}
    for method in METHODS:
        with np.load(OUT/'北区预测'/(method+'.npz'),allow_pickle=False) as file:
            assert file['sample_id'].tolist()==ids
            results[method]=file['prediction']
    chosen=middle_record(rows)['sample_id']
    sequence=sorted(range(len(rows)),key=lambda i:(rows[i]['session'],rows[i]['camera_stamp_ns']))
    W,H=1280,806
    xs=(12,432,852); ys=(106,464)
    fonts={i:ImageFont.truetype(FONT,i) for i in (16,18,20,27)}
    output=OUT/'北区标注帧分割对照.mp4'
    partial=OUT/'video.part.mp4'
    proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{W}x{H}','-r','5','-i','pipe:0','-an','-c:v','libx264','-threads','3','-preset','veryfast',
        '-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(partial)],stdin=subprocess.PIPE)
    try:
        for idx,i in enumerate(sequence,1):
            row=rows[i]
            rgb,sem=working_frame(row,protocol,True)
            valid=sem!=255
            raster=np.load(raster_path(row),allow_pickle=False)[:,:,0]>0
            fill=np.load(estimate_path(row),allow_pickle=False)>0
            zones=(rgb.astype(np.float32)*.34).astype(np.uint8)
            zones[fill]=np.array([91,156,188],np.uint8)
            zones[raster]=np.array([240,181,66],np.uint8)
            panels=[rgb,overlay(rgb,sem,valid),zones]+[overlay(rgb,results[m][i],valid) for m in METHODS]
            names=('相机原图','人工四类标注','深度来源　黄为实测，蓝为估计','纯 RGB 预测','实测点前融合预测','实测点＋局部补深度预测')
            sheet=Image.new('RGB',(W,H),'#ffffff')
            draw=ImageDraw.Draw(sheet)
            draw.text((12,4),'北区实录　四类语义区域分割',font=fonts[27],fill='#183139')
            draw.text((706,9),f'第 {idx:03d}/160 张　{row["sample_id"]}',font=fonts[16],fill='#40555c')
            x=14
            for name,color in zip(CLASSES,SEMANTIC):
                draw.rectangle((x,52,x+15,67),fill=tuple(map(int,color)))
                draw.text((x+21,45),name,font=fonts[18],fill='#273940')
                x+=int(draw.textlength(name,font=fonts[18]))+44
            draw.text((716,45),'人工标注和预测图中的暗部为未标注区域。',font=fonts[18],fill='#40555c')
            for j,(a,name) in enumerate(zip(panels,names)):
                x,y=xs[j%3],ys[j//3]
                draw.text((x,y-31),name,font=fonts[20],fill='#183139')
                sheet.paste(Image.fromarray(a[1:-1]),(x,y))
            draw.text((12,783),'同一种子 2411 的南区最佳权重　·　按录包时间排列，每秒展示 5 张标注帧',font=fonts[16],fill='#40555c')
            if row['sample_id']==chosen:
                sheet.save(OUT/'北区同帧分割对照.png')
            proc.stdin.write(sheet.tobytes())
    finally:
        proc.stdin.close()
        code=proc.wait()
    if code:
        raise RuntimeError(f'ffmpeg exited {code}')
    os.replace(partial,output)
    save_json(OUT/'分割画面索引.json',{'still_frame':chosen,'still_rule':'temporal midpoint of the larger northern recording',
                                  'seed':2411,'fps_display':5,'sequence':[ids[i] for i in sequence]})

if __name__=='__main__':
    input_example()
