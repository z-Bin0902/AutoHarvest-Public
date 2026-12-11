"""Render the four-class comparison, support diagnostics and measured northern video."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import time
from html import escape
import numpy as np
from PIL import Image,ImageFont,ImageDraw
from history_spec import OUT,OLD,DS,SEEDS,CLASSES,contract,digest,folder,manifest,read,save_json,write_csv
from media import FONT,SEMANTIC,plt,working_frame,middle_record,overlay
from progress import STYLE,atomic_html
from train_semantic import metric

METRICS=['miou',*[f'iou_{j}' for j in range(4)]]
LABELS=['整图 mIoU',*CLASSES]
NAMES={'rgb':'纯 RGB','measured':'RGB＋当前实测','local_fill':'单帧补深度','history':'单帧＋历史深度'}
COLORS={'local_fill':'#945e29','history':'#00716f'}
PAIRED=('local_fill','history')


def fmt(v):
    return '—' if v is None else f'{100*v:.2f}'


def three(headers,rows):
    th=''.join('<th>'+escape(str(h))+'</th>' for h in headers)
    body=''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in r)+'</tr>' for r in rows)
    return '<div class="scroll"><table><thead><tr>'+th+'</tr></thead><tbody>'+body+'</tbody></table></div>'


def curves():
    fig,axes=plt.subplots(3,3,figsize=(12.2,8.1),sharex=True,sharey='row',layout='constrained')
    for j,s in enumerate(SEEDS):
        completed=0
        for m in PAIRED:
            path=folder(m,s)/'history.json'
            if not path.is_file():
                continue
            h=read(path)
            rows=h['epochs']
            if not rows:
                continue
            if m=='history':
                completed=len(rows)
            x=np.arange(1,len(rows)+1)
            ys=[[r['train_loss'] for r in rows],[r['validation']['loss'] for r in rows],[100*r['validation']['miou'] for r in rows]]
            for i,vals in enumerate(ys):
                axes[i,j].plot(x,vals,color=COLORS[m],lw=1.4,label=NAMES[m])
            b=h['best_epoch']
            axes[2,j].plot(b,ys[2][b-1],marker='o',ms=5,mec=COLORS[m],mfc='white')
        axes[0,j].set_title(f'种子 {s}　历史模型 {completed}/80 轮')
        axes[0,j].set_yscale('log')
        axes[2,j].set_xlabel('训练轮次')
    for i,y in enumerate(('训练损失（对数刻度）','南区验证损失','南区验证 mIoU（%）')):
        axes[i,0].set_ylabel(y)
        for ax in axes[i]:
            ax.set_xlim(0,81);ax.set_xticks([1,20,40,60,80]);ax.grid(axis='y',alpha=.2)
    axes[0,0].legend(fontsize=9,frameon=False)
    destination=OUT/'三种子训练曲线.png'
    temp=destination.with_name(f'curve-{os.getpid()}.tmp.png')
    fig.savefig(temp,dpi=155);plt.close(fig)
    os.replace(temp,destination)


def live_curves():
    last=None
    while True:
        counts=[]
        for seed in SEEDS:
            path=folder('history',seed)/'history.json'
            counts.append(len(read(path)['epochs']) if path.exists() else 0)
        mark=tuple(n//5 for n in counts)
        if mark!=last:
            curves()
            last=mark
        if min(counts)==80 or read(OUT/'queue_state.json')['phase']=='需要检查':
            return
        time.sleep(25)


def inputs(protocol,lock,cache):
    rows=manifest('validation',protocol,lock)
    eligible=sorted([r for r in rows if cache[r['sample_id']]['kept']],key=lambda r:(cache[r['sample_id']]['kept'],r['sample_id']))
    row=eligible[len(eligible)//2];sid=row['sample_id']
    rgb=working_frame(row,protocol)[1:-1]
    with np.load(OUT/'history_pixels'/(sid+'.npz')) as f:
        z=np.zeros(320*416,np.float32);take=f['visual']!=2
        z[f['cell'][take]]=f['depth'][take].astype(np.float32)*50
    hist=z.reshape(320,416)[1:-1]
    a=np.load(DS/'training80/lidar_raster'/(sid+'.npy'))[1:-1,:,0].astype(np.float32)*50
    b=np.load(OLD/'estimated_depth'/(sid+'.npy'))[1:-1].astype(np.float32)*50
    fig,axes=plt.subplots(2,2,figsize=(9,7.3))
    fig.subplots_adjust(left=.025,right=.898,top=.95,bottom=.092,wspace=.04,hspace=.16)
    axes[0,0].imshow(rgb,interpolation='nearest');axes[0,0].set_title('南区相机原图')
    palette=plt.get_cmap('viridis').copy();palette.set_bad('#162630')
    for ax,d,txt in zip(axes.flat[1:],[a,b,hist],['当前帧实测深度','单帧邻域补值','历史扫描补入的深度']):
        im=ax.imshow(np.ma.masked_less_equal(d,0),cmap=palette,vmin=0,vmax=35,interpolation='nearest')
        ax.set_title(f'{txt}（{100*(d>0).mean():.2f}%）')
    for ax in axes.flat: ax.axis('off')
    cb=fig.colorbar(im,cax=fig.add_axes([.92,.28,.018,.47]),extend='max');cb.ax.set_title('米',fontsize=10)
    fig.text(.027,.047,'深色表示此来源无值。图中三种深度来源互不覆盖，各图共用色标。',fontsize=10)
    fig.text(.027,.017,'南区有历史深度的帧中，按新增像素量取中位帧。',fontsize=9,color='#485961')
    fig.savefig(OUT/'三种深度来源.png',dpi=145);plt.close(fig)
    return sid


def video(p,lock):
    rows=manifest('test',p,lock)
    ids=[r['sample_id'] for r in rows]
    paths=[OLD/'北区预测/rgb.npz',OUT/'local_fill_north.npz',OUT/'history_north.npz']
    predictions=[]
    for path in paths:
        with np.load(path) as f:
            assert ids==f['sample_id'].tolist()
            predictions.append(f['prediction'])
    fonts={v:ImageFont.truetype(FONT,v) for v in (15,16,18,20,26)}
    sequence=sorted(range(len(rows)),key=lambda i:(rows[i]['session'],rows[i]['camera_stamp_ns']))
    chosen=middle_record(rows)['sample_id']
    xs=(12,432,852);ys=(106,464)
    W,H=1280,806
    tmp=OUT/'north.partial.mp4'
    proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
        '-r','5','-i','pipe:0','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','19','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
    try:
        for k,i in enumerate(sequence,1):
            row=rows[i];sid=row['sample_id'];rgb,label=working_frame(row,p,True)
            valid=label<=3
            evidence=(rgb*.43).astype(np.uint8)
            with np.load(OUT/'history_pixels'/(sid+'.npz')) as f:
                cells,flags=f['cell'],f['visual']
                evidence.reshape(-1,3)[cells[flags!=2]]=[65,232,211]
                evidence.reshape(-1,3)[cells[flags==2]]=[241,135,68]
            panels=[rgb,overlay(rgb,label,valid),evidence]+[overlay(rgb,a[i],np.ones_like(valid)) for a in predictions]
            sheet=Image.new('RGB',(W,H),'white');d=ImageDraw.Draw(sheet)
            d.text((12,3),'北区实录　四类语义分割',font=fonts[26],fill='#183139')
            d.text((745,10),f'{k:03d}/160　'+sid,font=fonts[15],fill='#40555c')
            x=14
            for name,color in zip(CLASSES,SEMANTIC):
                d.rectangle((x,51,x+15,66),fill=tuple(map(int,color)))
                d.text((x+21,44),name,font=fonts[18],fill='#273940')
                x+=int(d.textlength(name,font=fonts[18]))+42
            d.text((718,45),'历史点　青色为送入网络，橙色为图像核验剔除',font=fonts[16],fill='#29494c')
            for j,(panel,name) in enumerate(zip(panels,['相机原图','人工标注（暗处未标注）','剩余空洞中的历史实测点','纯 RGB 预测','单帧补深度预测','加入历史深度后的预测'])):
                x,y=xs[j%3],ys[j//3]
                d.text((x,y-30),name,font=fonts[20],fill='#183139');sheet.paste(Image.fromarray(panel[1:-1]),(x,y))
            d.text((12,783),'种子 2411　·　预测显示全图，仅有标注的像素计分　·　同一录包内按时间排序，每秒展示 5 张标注图像',font=fonts[16],fill='#40555c')
            if sid==chosen: sheet.save(OUT/'北区同帧分割.png')
            proc.stdin.write(sheet.tobytes())
    finally:
        proc.stdin.close()
        ret=proc.wait()
    if ret: raise RuntimeError(f'ffmpeg exit {ret}')
    target=OUT/'北区分割对照.mp4';tmp.replace(target)
    probe=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,width,height','-of','json',str(target)],text=True)
    import json
    check=json.loads(probe)['streams'][0]
    assert int(check['nb_frames'])==len(rows)==160 and (check['width'],check['height'])==(W,H)
    save_json(OUT/'分割视频索引.json',dict(seed=2411,order=[ids[i] for i in sequence],still=chosen,display_fps=5,probe=check))


def main():
    curves()
    p,lock=contract()
    idx=read(OUT/'cache_index.json')
    cache=read(OUT/'cache_complete.json')['counts']
    image_id=inputs(p,lock,idx)
    video(p,lock)
    rows=read(OUT/'scores_complete.json')['rows']
    scores={(r['role'],r['method'],r['seed']):r for r in rows}
    old=read(OLD/'结果.json')['scopes']
    for role in ('validation','test'):
        for j,s in enumerate(SEEDS):
            for m in ('rgb','measured'):
                scores[role,m,s]={key:old[role]['scores'][m][key]['seeds'][j] for key in METRICS}
    def vals(role,m):
        return np.array([[scores[role,m,s][k] for k in METRICS] for s in SEEDS])
    deltas={}
    tables={}; paired_rows=[]
    for role in ('validation','test'):
        comparisons=[]
        for m in ('rgb','measured',*PAIRED):
            a=vals(role,m)
            comparisons.append([NAMES[m],*['%.2f'%(v*100) for v in a.mean(0)],'%.2f'%(100*a[:,0].std(ddof=1))])
        delta=100*(vals(role,'history')-vals(role,'local_fill'))
        deltas[role]=delta
        comparisons.append(['历史相对单帧（百分点）',*[f'{x:+.2f}' for x in delta.mean(0)],'—'])
        tables[role]=three(['训练输入',*LABELS,'种子间 mIoU 标准差'],comparisons)
        for j,s in enumerate(SEEDS):
            paired_rows.append(dict(role=role,seed=s,**{k:delta[j,i] for i,k in enumerate(METRICS)}))
    write_csv(OUT/'同种子配对变化百分点.csv',list(paired_rows[0]),paired_rows)
    depth=read(OUT/'南区遮点深度对照.json')
    zones=read(OUT/'北区分区和固定权重对照.json')
    northern=manifest('test',p,lock)
    sessions=sorted({r['session'] for r in northern})
    session_rows=[]
    for session in sessions:
        group=[r for r in northern if r['session']==session]
        supported=sum(idx[r['sample_id']]['kept']>0 for r in group)
        values={}
        for m in PAIRED:
            records=[read(OUT/'scores'/f'test_{m}_{s}.json')['scores']['session_confusion'][session] for s in SEEDS]
            values[m]=np.array([metric(np.asarray(cm))[1] for cm in records])
        diff=100*(values['history']-values['local_fill'])
        session_rows.append([session.split('_')[0],len(group),supported,fmt(values['local_fill'].mean()),
                            fmt(values['history'].mean()),f'{diff.mean():+.2f}'])
    zones_rows=[]
    for k,label in [('all','北区整体'),('on_kept_pixels','补入历史深度的像素'),('on_vetoed_pixels','被图像核验剔除的位置'),
                    ('on_other_pixels','其余像素'),('frames_with_history','有历史深度的整帧'),('frames_without_history','无历史深度的整帧')]:
        counts=sum(zones[str(SEEDS[0])]['history'][k]['labeled_by_class'])
        values=[]
        for m in ('local_fill','history','history_off','history_no_camera_veto'):
            items=[zones[str(seed)][m][k]['miou'] for seed in SEEDS]
            values.append(None if any(x is None for x in items) else float(np.mean(items)))
        change='—' if values[1] is None else f'{100*(values[1]-values[0]):+.2f}'
        zones_rows.append([label,f'{counts:,}',*[fmt(x) for x in values],change])
    validation_rows=[]
    for k,name in [('local_only','单帧补值'),('geometry_extra','两次扫描一致后新增'),('after_camera_extra','图像核验后保留的新增点'),
                   ('camera_vetoed','图像核验剔除的点'),('local_plus_checked','单帧补值＋保留的历史点')]:
        v=depth['scores'][k]
        validation_rows.append([name,f"{v['n']:,}",f"{100*v['n']/depth['hidden']:.2f}",fmt(v['mae_m']),fmt(v['over_1m_ratio'])])
    cover=[]; layers=[]
    for k,name in [('train','训练区'),('validation','南区验证'),('test','北区测试')]:
        a=cache[k];base=a['frames']*416*318
        ages=[]; triple=0
        for sid,item in idx.items():
            if item['role']!=k or not item['kept']:
                continue
            with np.load(OUT/'history_pixels'/(sid+'.npz')) as packet:
                keep=packet['visual']!=2
                ages.append(packet['firing_age_us'][keep])
                triple+=int(np.sum(packet['support'][keep]==3))
        ages=np.concatenate(ages)/1000
        assert len(ages)==a['kept']
        layers.append([name,*[f"{100*a[key]/base:.3f}%" for key in ('measured','local','kept')],
                       f"{100*(a['measured']+a['local']+a['kept'])/base:.3f}%",
                       f"{np.median(ages):.0f} / {np.percentile(ages,90):.0f}",f"{100*triple/len(ages):.1f}%"])
        cover.append([name,a['frames'],a['with_history'],f"{100*a['kept']/base:.3f}%",f"{a['geometric']:,}",
                      f"{a['visual_consistent']:,}",f"{a['visual_abstain']:,}",f"{a['visual_veto']:,}"])
    b=read(OUT/'评测权重锁定.json')['models']
    empty_north=[read(OUT/'history_sources'/(sid+'.json')) for sid,v in idx.items() if v['role']=='test' and not v['kept']]
    no_pose=sum('navigation' in r['issues'] for r in empty_north)
    by_count=[sum('navigation' not in r['issues'] and len(r['sources'])==i for r in empty_north) for i in (0,1)]
    epochs={(r['seed'],r['method']):r['epoch'] for r in b}
    paired=three(['种子','单帧最佳轮','历史最佳轮','南区 mIoU 变化','北区 mIoU 变化',*['北区 '+s for s in CLASSES]],
                 [[s,epochs[s,'local_fill'],epochs[s,'history'],f"{deltas['validation'][i,0]:+.2f}",*[f'{v:+.2f}' for v in deltas['test'][i]]] for i,s in enumerate(SEEDS)])
    # Sign and effect sizes are generated from all retained seeds, including negative changes.
    nd,sd=deltas['test'],deltas['validation']
    mean=nd.mean(0)
    lines=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>历史点云深度与四类分割</title><style>'+STYLE+
           'body{max-width:1150px}img,video{max-width:100%;height:auto}figure{margin:20px 0}figcaption{color:#465e62;margin:8px 0}.scroll{overflow-x:auto}h2{margin-top:36px}</style><main><h1>历史点云深度与田间四类语义分割</h1>',
           f'<p><b>北区整图 mIoU 从 {100*vals("test","local_fill")[:,0].mean():.2f}% 变为 {100*vals("test","history")[:,0].mean():.2f}%（{mean[0]:+.2f} 个百分点）。</b> 三个相同种子中有 {int((nd[:,0]>0).sum())} 个提高，南区平均变化 {sd[:,0].mean():+.2f} 个百分点。北区此前已用于多轮方法对比，结果适用于该作业区划分。</p>',
           '<h2>新增深度来自哪里</h2><p>在同一录包中取此前 0.5 秒内最多三次完整扫描，依据 GNSS/IMU 位姿逐点补偿运动并投影。只有本帧实测和单帧补值均为空，且两次以上历史扫描在同一像素的深度极差不超过 0.5 米时，才取最新一笔实测。历史相机可用且图像跟踪可信时，若跟踪与位姿预测相差超过 2 个工作像素，剔除该点。弱纹理、无法验证时保留多次雷达一致的测量。新增深度单独作为第九个输入通道。来源、返回时间和核验决定逐点保存。</p>',
           three(['划分','帧数','实际有新增的帧','全图新增覆盖率','几何候选像素','图像支持','图像未能判定','图像剔除'],cover),
           three(['划分','当前实测覆盖','单帧估计新增覆盖','历史实测新增覆盖','合计覆盖','回波年龄中位 / P90（毫秒）','三次扫描均支持'],layers),
           '<p>覆盖率分母为各划分全部图像内容像素，每帧 416 × 318。回波年龄从被采用的激光点发射时间算到当前成像时间。最后一列是保留点中获得三次扫描支持的比例。历史雷达与位姿都按当前相机接收时刻截断，沿用基线的当前帧传感器配对。这里的离线试验未测整机在线延迟。</p>',
           f'<p>北区有 {len(empty_north)} 帧未补入历史深度。其中 {by_count[0]} 帧在规定的时间窗和接收条件下没有可用的完整历史扫描，{by_count[1]} 帧仅有一次扫描，{no_pose} 帧缺少足够的导航测量。这些帧均参加整图评分。</p>',
           '<p>原始数据核对中，11 月 12 日 06:32 UTC 录包的末个分片（23）无法读取。该录包的 44 张标注图来自分片 0–17，最后一张图比可读分片 22 的起点还早 340 秒，所用历史窗口均在此前。</p>',
           '<figure><img src="三种深度来源.png"><figcaption>三种深度来源在同一张南区实录上的分布。</figcaption></figure>',
           '<h2>深度误差核验</h2><p>固定南区 8 段录包的 26 张图，按 4 × 4 小块隐藏当前雷达的一部分实测点，再用隐藏值核验。平均绝对误差只在各自成功恢复的位置计算，整体方法和新增位置的样本构成不同。这项绝对误差检验适用于原本就有回波的位置。真实空洞中加入历史点对任务的价值，由后面的分割对照检验。</p>',
           three(['方法或位置','恢复或检查像素','占全部隐藏点（%）','平均绝对误差（厘米）','误差超过 1 米（%）'],validation_rows),
           '<h2>四类语义分割</h2><p>训练图像 1,333 张，南区验证 370 张，北区测试 160 张。原始四类标签、随机种子、样本顺序、颜色增强、损失和优化器采用同一套设置。每个种子训练 80 轮、13,360 次更新，按南区 mIoU 最高的轮次分别锁定权重。纯 RGB 和当前实测点结果出自已锁定的对照试验。IoU 由整个划分的有效标注像素累计，每种方法列出三个种子的均值（%）。</p>',
           '<h3>北区测试</h3>',tables['test'],'<h3>北区两段录包</h3>',
           three(['录包起始时间（UTC）','帧数','有历史深度的帧','单帧 mIoU（%）','历史 mIoU（%）','差值（百分点）'],session_rows),
           '<h3>南区验证</h3>',tables['validation'],'<h3>配对差值（百分点）</h3>',paired,
           '<figure><img src="三种子训练曲线.png"><figcaption>空心圆标出南区验证选中的轮次。损失和 mIoU 均来自每轮实际记录。</figcaption></figure>',
           '<h2>历史输入对同一模型预测的影响</h2><p>下表给出北区分组 mIoU（%）。前两种方法分别训练。后两列消融复用历史模型的同一份权重，只在评分时关闭第九通道，或重新放回被图像核验剔除的点。分组按输入数据预先确定，各组的类别分布不同。</p>',
           three(['评分范围','有效标注像素','单帧模型','历史模型','关闭历史','放回图像剔除点','历史－单帧（百分点）'],zones_rows),
           '<h2>北区分割对照</h2><p>种子 2411。视频包含两段录包中的全部 160 张标注图，按录包和采集时间排列，每秒播放 5 张。模型预测显示整幅画面，人工标注的暗色区域不参与评分。</p><video controls preload="metadata" poster="北区同帧分割.png" src="北区分割对照.mp4"></video>',
           '<p><a href="北区分割对照.mp4">测试视频</a>　<a href="六组逐轮曲线.csv">逐轮曲线数据</a>　<a href="南北区逐种子成绩.csv">逐种子和逐类成绩</a>　<a href="同种子配对变化百分点.csv">配对变化</a>　<a href="评测权重锁定.json">选模记录</a>　<a href="训练实况.html">逐批记录</a></p></main></html>']
    atomic_html(OUT/'历史深度分割报告.html',''.join(lines))
    files=['历史深度分割报告.html','北区分割对照.mp4','三种子训练曲线.png','北区同帧分割.png','三种深度来源.png','南北区逐种子成绩.csv','同种子配对变化百分点.csv','六组逐轮曲线.csv']
    save_json(OUT/'交付核验.json',dict(input_example=image_id,locked=digest(OUT/'评测权重锁定.json'),
              seeds=list(SEEDS),new_successful_updates=40080,files={n:digest(OUT/n) for n in files}))
    print('Delivered',len(files),'files',flush=True)

if __name__=='__main__':
    if '--live-curves' in sys.argv:
        live_curves()
    else:
        main()
