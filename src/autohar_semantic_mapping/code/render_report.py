"""Export measured map artifacts and a standalone interactive review report."""
from bindings import *
import datetime
import html
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import torch
from PIL import Image,ImageDraw

FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
plt.rcParams['font.family']=FontProperties(fname=FONT).get_name()
plt.rcParams['axes.unicode_minus']=False

def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def scatter(ax,a,kind,bounds):
    xy=a['xyzi'][:,:2];known=a['semantic']!=65535
    if kind=='rgb':colors=a['rgb']/255
    elif kind=='semantic':colors=np.asarray(COLORS)[np.where(known,a['semantic'],4)]/255
    else:colors=plt.cm.viridis(a['confidence']);colors[~known]=[.67,.70,.74,1.]
    order=np.argsort(known)
    ax.scatter(xy[order,0],xy[order,1],c=colors[order],s=1.5,linewidths=0,rasterized=True)
    ax.set_xlim(bounds[0],bounds[1]);ax.set_ylim(bounds[2],bounds[3]);ax.set_aspect('equal')
    ax.set_xlabel('东向 ENU / 米');ax.set_ylabel('北向 ENU / 米');ax.grid(alpha=.13)

def write_ply(path,a):
    dtype=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1'),
        ('semantic','<u2'),('confidence','<f4'),('observations','<u4'),('flags','<u2')])
    data=np.zeros(len(a['semantic']),dtype)
    for i,k in enumerate(['x','y','z']):data[k]=a['xyzi'][:,i]
    colors=np.asarray(COLORS,np.uint8)[np.where(a['semantic']==65535,4,a['semantic'])]
    for i,k in enumerate(['red','green','blue']):data[k]=colors[:,i]
    for k,source in [('semantic','semantic'),('confidence','confidence'),('observations','observation_count'),('flags','flags')]:data[k]=a[source]
    header='ply\nformat binary_little_endian 1.0\nelement vertex %d\n'%len(data)
    for typ,k in [('float','x'),('float','y'),('float','z'),('uchar','red'),('uchar','green'),('uchar','blue'),
        ('ushort','semantic'),('float','confidence'),('uint','observations'),('ushort','flags')]:header+=f'property {typ} {k}\n'
    with path.open('wb') as f:f.write((header+'end_header\n').encode());f.write(data.tobytes())

def view_data(a,ts,start):
    return dict(time_s=round((int(ts)-start)/1e9,3),xyz=np.round(a['xyzi'][:,:3],3).tolist(),
        semantic=a['semantic'].astype(int).tolist(),confidence=np.round(a['confidence'],3).tolist(),
        flags=a['flags'].astype(int).tolist(),rgb=a['rgb'].astype(int).tolist())

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=str(ROOT/'results/delivery'));args=parser.parse_args()
    torch.set_num_threads(1)
    cfg=read(ROOT/'config/run.json');metrics=read(ROOT/'results/measurements.json')
    primary=next(r for r in metrics['trials'] if r['mode']=='new_map')
    source=ROOT/'results'/primary['name'];out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    a=load(source/'semantic_map.npz');np.savez_compressed(out/'semantic_map.npz',**a)
    write_ply(out/'semantic_map.ply',a)
    bounds=[float(a['xyzi'][:,0].min()-2),float(a['xyzi'][:,0].max()+2),float(a['xyzi'][:,1].min()-2),float(a['xyzi'][:,1].max()+2)]
    palette=np.asarray(COLORS)/255
    handles=[Line2D([0],[0],marker='s',color='w',markerfacecolor=palette[i],markersize=9,label=f'{i if i<4 else 65535} {n}') for i,n in enumerate(NAMES)]
    fig,ax=plt.subplots(figsize=(12,10),dpi=200)
    scatter(ax,a,'semantic',bounds)
    trajectory=np.load(source/'camera_trajectory.npy')
    if len(trajectory):ax.plot(trajectory[:,1],trajectory[:,2],color='#141b2a',linewidth=1.,label='相机/车体运动轨迹')
    ax.set_title('新 SegFormer-B0 模型预测语义地图\nG03 验证区域 · 连续 60 秒 · IMU＋GNSS ESKF',fontsize=17,pad=16)
    ax.legend(handles=handles,loc='upper left',framealpha=.94)
    fig.text(.5,.025,'米制 ENU；0.25 m 体素。灰色为尚无有效语义证据的几何区域；本图不是 37 分钟全程图。',ha='center',fontsize=10)
    fig.subplots_adjust(bottom=.10,top=.90);fig.savefig(out/'semantic_map_full.png',facecolor='white');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(21,8),dpi=160)
    for ax,k,title in zip(axes,['rgb','semantic','confidence'],['真实 RGB 几何图','模型预测语义图','置信度；紫圈为冲突/待确认']):
        scatter(ax,a,k,bounds);ax.set_title(title,fontsize=15)
        if k=='confidence':
            conflict=(a['flags']&12)!=0
            ax.scatter(a['xyzi'][conflict,0],a['xyzi'][conflict,1],s=4,c='#ba1fd1',linewidths=0)
    fig.legend(handles=handles,loc='lower center',ncol=5)
    fig.suptitle('SegFormer-B0（新训练权重）｜同一 60 秒原速回放｜几何、语义、置信度分别保留',fontsize=18)
    fig.tight_layout(rect=(0,.07,1,.94));fig.savefig(out/'map_comparison.png',facecolor='white');plt.close(fig)
    example_files=[]
    for p in sorted(source.glob('projection_*.npz')):
        z=load(p);rgb=z['rgb'];b=torch.from_numpy(z['boxed_logits']).permute(2,0,1)[None]
        h,w=rgb.shape[:2];scale=min(512/h,512/w);rh=round(h*scale);rw=round(w*scale);top=(512-rh)//2;left=(512-rw)//2
        full=torch.nn.functional.interpolate(b[:,:,top:top+rh,left:left+rw],(h,w),mode='bilinear',align_corners=False)
        labels=full.argmax(1)[0].numpy();color=np.asarray(COLORS,np.uint8)[labels]
        overlay=np.rint(rgb*.5+color*.5).astype(np.uint8)
        projected=Image.fromarray(rgb.copy());draw=ImageDraw.Draw(projected)
        for (u,v),lab in zip(z['pixels'],z['labels']):draw.ellipse((int(u)-2,int(v)-2,int(u)+2,int(v)+2),fill=tuple(COLORS[int(lab)]))
        fig,axes=plt.subplots(1,3,figsize=(18,5.3),dpi=140)
        for ax,img,title in zip(axes,[rgb,overlay,projected],['原始相机图像','新 SegFormer 预测','通过可见性检查的点云语义投影']):ax.imshow(img);ax.set_title(title);ax.axis('off')
        sec=(int(z['stamp_ns'])-cfg['start_ns'])/1e9
        fig.suptitle(f'同一源帧｜G03 +{sec:.2f} s｜SegFormer-B0 · ROI 全幅 1624×1240',fontsize=15)
        fig.tight_layout();filename=p.stem+'_comparison.png';fig.savefig(out/filename,facecolor='white');plt.close(fig);example_files.append(filename)
    snapshots=[]
    for p in sorted(source.glob('snapshot_*.npz')):
        z=load(p);snapshots.append(view_data(z,z['stamp_ns'],cfg['start_ns']))
    snapshots.append(view_data(a,a['query_timestamp_ns'],cfg['start_ns']))
    provenance=dict(camera_stamp_ns=[str(int(x)) for x in a['stable_source_camera_stamp_ns']],
        lidar_stamp_ns=[str(int(x)) for x in a['stable_source_lidar_stamp_ns']],
        point_index=a['stable_source_point_index'].tolist(),u=a['stable_source_u'].tolist(),v=a['stable_source_v'].tolist(),
        observations=a['observation_count'].tolist())
    payload=dict(bounds=bounds,colors=COLORS,names=NAMES,snapshots=snapshots,provenance=provenance)
    (out/'viewer_data.js').write_text('window.MAP_DATA='+json.dumps(payload,separators=(',',':'),ensure_ascii=False)+';')
    table=''
    for r in metrics['trials']:
        name={'old':'旧默认 B0：仅分割','new_seg':'新 B0：仅分割','new_map':'新 B0：分割＋语义地图'}[r['mode']]
        fps=r['output_cadence_steady']['fps'];mapfps=r.get('map_update_cadence_steady',{}).get('fps')
        latency=r['image_publish_to_segmentation_ms']['p95']
        table+=f'<tr><td>{name}</td><td>{r["duration_s"]:.0f} 秒</td><td>{fps:.2f} 帧/秒</td><td>{mapfps:.2f} 次/秒</td><td>{latency:.0f} ms</td></tr>' if mapfps else f'<tr><td>{name}</td><td>{r["duration_s"]:.0f} 秒</td><td>{fps:.2f} 帧/秒</td><td>—</td><td>{latency:.0f} ms</td></tr>'
    counts=primary['mapping']['counts'];known=counts['voxels']-counts['unknown_voxels'];mapfps=primary['map_update_cadence_steady']['fps']
    readable=dict(total_voxels=counts['voxels'],known_voxels=known,unknown_voxels=counts['unknown_voxels'],
        unknown_outside_colored_geometry=int(((a['semantic']==65535)&~a['rgb_valid']).sum()),
        unknown_with_rgb=int(((a['semantic']==65535)&a['rgb_valid']).sum()),conflict=counts['conflict_voxels'])
    write(out/'map_counts.json',readable);write(out/'measurements.json',metrics)
    legend=''.join(f'<span><i style="background:rgb({",".join(map(str,c))})"></i>{n}</span>' for c,n in zip(COLORS,NAMES))
    examples=''.join(f'<img class="wide" src="{f}" alt="原图、模型预测和点云投影对照">' for f in example_files)
    text=(ROOT/'code/report_template.html').read_text()
    replacements={'{{TABLE}}':table,'{{LEGEND}}':legend,'{{EXAMPLES}}':examples,'{{MAP_FPS}}':f'{mapfps:.2f}',
        '{{SEG_FPS}}':f'{primary["output_cadence_steady"]["fps"]:.2f}',
        '{{COUNTS}}':html.escape(json.dumps(readable,ensure_ascii=False,indent=2)),
        '{{ACCEPTED}}':str(primary['mapping']['accepted']),'{{SEG_PROCESSED}}':str(primary['segmentation']['processed']),
        '{{MAP_P95}}':f'{primary["image_publish_to_map_ms"]["p95"]:.0f}',
        '{{MEMORY}}':f'{primary["max_sampled_process_rss_sum_mib"]/1024:.2f}',
        '{{HASH}}':cfg['model_id'].split(':')[-1],'{{SOURCE}}':cfg['session'],
        '{{START}}':datetime.datetime.fromtimestamp(cfg['start_ns']/1e9,datetime.timezone.utc).isoformat(),
        '{{END}}':datetime.datetime.fromtimestamp(cfg['end_ns']/1e9,datetime.timezone.utc).isoformat(),
        '{{FRAME}}':cfg['navigation']['frame_id'],'{{ORIGIN}}':str(cfg['navigation']['geodetic_origin'])}
    for k,v in replacements.items():text=text.replace(k,v)
    (out/'report.html').write_text(text)
    print(json.dumps(dict(output=str(out),map_counts=readable,map_fps=mapfps),ensure_ascii=False),flush=True)

if __name__=='__main__':main()
