"""Standalone PNG and HTML report from a completed original-data replay."""
from bindings import *
import argparse,html,shutil,sqlite3,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from measure_run import measure

def main(out):
    out=Path(out);metrics=measure(out);cfg=read(out/'replay_config.json');summary=read(out/'mapping_summary.json')
    dest=out/'report';dest.mkdir(exist_ok=True)
    a=dict(np.load(out/'semantic_map.npz'));xy=dict(np.load(out/'semantic_xy.npz'));traj=np.load(out/'camera_trajectory.npy')
    colors=np.asarray(COLORS)/255.;names=['Unharvested rice','Road','Harvested area','Non-traversable','Unknown']
    start=metrics['scope']['first_image_ns'];end=metrics['scope']['last_image_ns'];scope='FULL SESSION' if metrics['scope']['full_session'] else 'VALIDATION WINDOW — NOT THE FULL SESSION'
    duration=(end-start)/1e9;label=f'{scope}\nSegFormer B0 / TensorRT FP16 | {duration:.2f} s | images1 / full-frame ROI'
    def axes(ax,data,mode='semantic'):
        valid=data['active'];p=data['xyzi'][valid];lab=data['semantic'][valid];c=colors[np.where(lab==65535,4,lab)]
        if mode=='rgb':c=data['rgb'][valid]/255.
        elif mode=='confidence':c=plt.cm.viridis(data['confidence'][valid])
        elif mode=='status':
            f=data['flags'][valid];c=np.tile(colors[4],(len(p),1));c[(lab!=65535)]=[.25,.7,.6];c[(f&2)!=0]=[.9,.68,.18];c[(f&12)!=0]=[.7,.45,1]
        ax.scatter(p[:,0],p[:,1],c=c,s=3,marker='s',linewidths=0,rasterized=True)
        if len(traj):ax.plot(traj[:,1],traj[:,2],color='#202b38',linewidth=.8,label='IMU+GNSS trajectory')
        ax.set_aspect('equal');ax.set_xlabel('East (m)');ax.set_ylabel('North (m)');ax.grid(alpha=.15)
    fig,axs=plt.subplots(1,2,figsize=(15,10),layout='constrained');fig.suptitle(label,fontsize=14)
    axes(axs[0],a);axs[0].set_title('Current 3D voxel map / top view')
    axes(axs[1],xy);axs[1].set_title('Current XY semantic surface / latest height support')
    fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,names)],loc='lower center',ncol=5,bbox_to_anchor=(.5,-.025))
    fig.savefig(dest/'semantic_map.png',dpi=180,bbox_inches='tight');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(18,9),layout='constrained');fig.suptitle(label,fontsize=14)
    for ax,mode,title in zip(axs,['rgb','confidence','status'],['RGB geometry','Semantic confidence (0–1)','Conflict purple / uncertain gold / unknown gray']):axes(ax,a,mode);ax.set_title(title,fontsize=11)
    fig.savefig(dest/'quality.png',dpi=160,bbox_inches='tight');plt.close(fig)
    rows=[json.loads(l) for l in (out/'mapping.jsonl').read_text().splitlines() if json.loads(l)['accepted']]
    fig,axs=plt.subplots(2,1,figsize=(12,6),layout='constrained')
    if rows:
        t=np.array([r['source_stamp_ns'] for r in rows],np.int64);x=(t-t[0])/1e9
        axs[0].plot(x,[r['map_worker_ms'] for r in rows]);axs[0].axhline(200,color='orange',linestyle='--',label='5 Hz budget');axs[0].legend();axs[0].set_ylabel('Map compute (ms)')
        axs[1].plot(x,[r['probability_receive_to_map_ms'] for r in rows]);axs[1].set_ylabel('Prediction to map (ms)');axs[1].set_xlabel('Source seconds from first accepted frame')
    fig.savefig(dest/'timing.png',dpi=150);plt.close(fig)
    example_dirs=sorted((out/'examples').glob('*'));examples=[]
    for d in example_dirs:
        if not d.is_dir() or d.name.startswith('.'):continue
        target=dest/'examples'/d.name;target.mkdir(parents=True,exist_ok=True)
        for name in ['original.png','overlay.png']:shutil.copy2(d/name,target/name)
        examples.append(d.name)
    # Reproject only recorded source pixels from the final accepted frame.
    # These colors are fused voxel semantics, not independent 3D ground truth.
    from sensor_msgs.msg import Image
    from rclpy.serialization import deserialize_message
    from autohar_segformer.images import decode_rgb
    frames=[json.loads(l) for l in (out/'source_frames.jsonl').read_text().splitlines()]
    last_frame=frames[-1];src=last_frame['source']['image_source'];path=Path(cfg['bag'])/src['file']
    con=sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1',uri=True)
    raw=con.execute('SELECT data FROM messages WHERE id=?',(src['message_id'],)).fetchone()[0];con.close()
    with (out/'source_messages.csv').open() as f:
        expected=next(r for r in csv.DictReader(f) if r['kind']=='image' and int(r['stamp_ns'])==last_frame['camera_stamp_ns'])
    assert hashlib.sha256(raw).hexdigest()==expected['cdr_sha256']
    rgb=decode_rgb(deserialize_message(raw,Image));chosen=a['last_source_frame']==last_frame['frame_id']
    lab=a['semantic'][chosen];col=colors[np.where(lab==65535,4,lab)]
    fig,ax=plt.subplots(figsize=(13,10),layout='constrained');ax.imshow(rgb)
    ax.scatter(a['last_source_u'][chosen],a['last_source_v'][chosen],c=col,s=7,linewidths=.1,edgecolors='white')
    ax.set_title(f'Observed voxel sources / fused semantics\nsource image {last_frame["camera_stamp_ns"]} | SegFormer B0',fontsize=12);ax.axis('off')
    fig.savefig(dest/'projected_semantics.png',dpi=160);plt.close(fig)
    write(dest/'projection_source.json',dict(frame=last_frame,image_cdr_sha256=expected['cdr_sha256'],
        points=int(chosen.sum()),meaning='Latest contributing source pixels colored by fused map semantics; not raw image logits or ground truth'))
    # Self-contained playback data; no file:// fetch, server or internet needed.
    snapshots=read(out/'viewer_snapshots.json');final=read(out/'viewer_final.json')
    snapshots.append(dict(time_s=(end-cfg['start_ns'])/1e9,points=final['rows'],pose=final['pose']))
    seg=metrics['steady_segmentation']['hz'];maphz=metrics['steady_mapping']['hz'];nav=read(out/'navigation_summary.json')
    cards=f'<b>{seg:.2f} Hz</b> 分割输出　 <b>{maphz:.2f} Hz</b> 地图更新　 <b>{summary["accepted"]}</b> 有效更新　 <b>{summary["counts"]["active_voxels"]:,}</b> 当前三维体素'
    cards+=f'<p>图像发送→地图完成：中位 {metrics["image_publish_to_map_ms"]["p50"]:.0f} ms，95 分位 {metrics["image_publish_to_map_ms"]["p95"]:.0f} ms。位姿采样 {metrics["pose_sample_hz_source_time"]:.2f} Hz；GNSS/航向输入 5 Hz。</p>'
    example_html=''.join(f'<figure><figcaption>源图像时间戳 {name}</figcaption><div class="pair"><img src="examples/{name}/original.png"><img src="examples/{name}/overlay.png"></div></figure>' for name in examples)
    body='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>语义建图 V3 验证</title>
<style>body{margin:0;background:#101b27;color:#e4edf5;font:16px system-ui;line-height:1.65}main{max-width:1240px;margin:auto;padding:28px}h1{margin-bottom:8px}p{color:#c0d1df}.notice{background:#283849;border-left:4px solid #f2c04d;padding:16px}section,figure{margin:24px 0;padding:18px;background:#192938;border-radius:10px}img{max-width:100%}.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}canvas{width:100%;height:620px;background:#0c1520}button,select{padding:8px;background:#29465e;color:white;border:1px solid #698198;border-radius:6px}input{width:50%}a{color:#8dceff}pre{white-space:pre-wrap;word-break:break-word;font-size:12px}.legend{display:flex;flex-wrap:wrap;gap:18px}i{display:inline-block;width:12px;height:12px;margin-right:6px}</style><main>
<h1>语义建图 V3 · 实测与更新规则</h1><p>冻结 SegFormer B0 · TensorRT FP16 · IMU＋GNSS ESKF（持续航向）</p>
<div class="notice">SCOPE</div><section>CARDS<p>频率分母为图像持续发布窗口，去掉首尾各 2 秒；中间停顿计入统计。预读、模型初始化及结束排空单独记录，不能当作实时吞吐。</p></section>
<section><h2>累计过程与当前状态</h2><select id="mode"><option value="semantic">语义类别</option><option value="confidence">置信度</option><option value="status">冲突 / 未知</option><option value="history">含已清除的历史</option></select> <button id="play">播放累计</button> <input id="time" type="range" min="0" value="0"> <span id="stamp"></span><canvas id="map"></canvas><div class="legend" id="legend"></div><p>XY 视图中，同一地面位置的新有效观测可替换旧高度层语义；视野外保留最后观测。紫色表示冲突。射线清除只改变当前几何存在性，不代表收获完成。</p></section>
<section><h2>地图 PNG</h2><a href="semantic_map.png">打开原尺寸 PNG</a><img src="semantic_map.png"><img src="quality.png"></section>
<section><h2>原图与模型预测</h2>EXAMPLES<h3>有效观测点投影</h3><p>下面按保存的原始像素来源绘制融合后语义体素；不是独立三维真值，也不冒充整幅图像预测。</p><img src="projected_semantics.png"></section><section><h2>时延</h2><img src="timing.png"></section>
<section><h2>已实现的规则</h2><ul><li>每图每体素一次概率证据；历史权重上限 2，只有新有效观测到来时才按 1 秒半衰期折减旧证据；超过 5 秒重新观测、位姿链变化或几何清除后重新开始证据窗口。</li><li>弱预测不会清空新类别候选；冲突中概率与置信度继续更新。超过 0.75 秒仍不能确认则显示未知，保留历史稳定类别。</li><li>GNSS 固定解按实际报告精度和质量设置权重。本段位置标准差下限 3/3/6 cm；速度 5/5/7.5 cm/s；持续航向标准差配置 1°，保留异常观测门限。</li><li>点云逐点补偿一次、60 ms 配对门限、原车体过滤和遮挡投影规则；真实位姿缺口拒绝，禁止硬接。</li><li>当前几何增量、语义类别和真实收获完成状态分离；harvest_confirmed 始终为 false。</li></ul><p>这是技术验证，不是独立三维地图精度评价，也不是可直接驾驶的碰撞代价图。GNSS/航向创新量只能用于滤波诊断。</p></section>
<section><h2>统计与文件</h2><p><a href="../semantic_map.npz">三维语义地图</a> · <a href="../semantic_xy.npz">XY 语义图</a> · <a href="../map_evidence.npz">完整体素证据</a> · <a href="../source_frames.jsonl">图像/点云来源</a> · <a href="../replay_config.json">运行配置</a> · <a href="../metrics.json">指标 JSON</a></p><pre>METRICS</pre></section></main>
<script>const frames=FRAMES,palette=['#2ea043','#377eb8','#e6ae2d','#dc3c46','#737d8b'],names=['未收获水稻','道路','已收获区域','不可通行区域','未知'];const slider=document.getElementById('time'),mode=document.getElementById('mode'),canvas=document.getElementById('map'),ctx=canvas.getContext('2d');let timer=null;
document.getElementById('legend').innerHTML=names.map((n,i)=>`<span><i style="background:${palette[i]}"></i>${n}</span>`).join('')+'<span><i style="background:#b788ff"></i>冲突</span>';slider.max=frames.length-1;slider.value=frames.length-1;
let bounds=[Infinity,-Infinity,Infinity,-Infinity];for(const r of frames.at(-1).points){bounds[0]=Math.min(bounds[0],r[3]);bounds[1]=Math.max(bounds[1],r[3]);bounds[2]=Math.min(bounds[2],r[4]);bounds[3]=Math.max(bounds[3],r[4])}
function draw(){let f=frames[+slider.value];document.getElementById('stamp').textContent='原包 '+f.time_s.toFixed(2)+' 秒';canvas.width=canvas.clientWidth*devicePixelRatio;canvas.height=canvas.clientHeight*devicePixelRatio;const w=canvas.width,h=canvas.height,s=Math.min(w/(bounds[1]-bounds[0]+8),h/(bounds[3]-bounds[2]+8)),cx=(bounds[0]+bounds[1])/2,cy=(bounds[2]+bounds[3])/2;ctx.clearRect(0,0,w,h);for(const r of f.points){if(!r[9]&&mode.value!=='history')continue;let c=palette[r[6]===65535?4:r[6]];if(mode.value==='confidence')c=`hsl(${r[7]*120} 70% 45%)`;if(mode.value==='status')c=r[8]&12?'#b788ff':r[8]&2?'#e6ae2d':r[6]===65535?'#737d8b':'#46b998';if(mode.value==='semantic'&&(r[8]&12))c='#b788ff';ctx.fillStyle=c;ctx.globalAlpha=r[9]?1:.3;ctx.fillRect(w/2+(r[3]-cx)*s,h/2-(r[4]-cy)*s,s*.25+1,s*.25+1)}ctx.globalAlpha=1;ctx.fillStyle='white';ctx.font='22px system-ui';ctx.fillText('East → / North ↑ · ENU metres',20,30);}
slider.oninput=draw;mode.onchange=draw;window.onresize=draw;document.getElementById('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;return}slider.value=0;draw();timer=setInterval(()=>{if(+slider.value>=frames.length-1){clearInterval(timer);timer=null;return}slider.value=+slider.value+1;draw()},800)};draw();</script></html>'''
    scope_text=f'本页为 {duration:.2f} 秒原始数据验证片段，原包偏移 {cfg["source_start_offset_s"]:.3f} 秒。不是 37 分钟全程地图。' if not metrics['scope']['full_session'] else '本次完整播放了 2244.64 秒原始录包；缺口与未知区域仍按真实观测保留。'
    scope_text+=' 原始消息全部送达；地图选择最新可用预测，未将每张分割图像都计为地图更新。累计快照约每 60 秒保存一次，短段仅有少量真实快照。'
    body=body.replace('SCOPE',scope_text).replace('CARDS',cards).replace('EXAMPLES',example_html).replace('METRICS',html.escape(json.dumps(dict(metrics=metrics,mapping=summary,navigation=nav),ensure_ascii=False,indent=2))).replace('FRAMES',json.dumps(snapshots,separators=(',',':')))
    (dest/'report.html').write_text(body);write(dest/'artifact_manifest.json',{p.name:dict(sha256=sha(p),size=p.stat().st_size) for p in dest.glob('*') if p.is_file() and not p.name.startswith('.')})
    print(dest/'report.html')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output');a=p.parse_args();main(a.output)
