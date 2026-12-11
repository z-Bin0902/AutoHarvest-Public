"""Package measured results, comparative maps/videos, and explicit limitations."""
from bindings import *
import csv,html,shutil,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from scipy.spatial.transform import Rotation
from pkg_harvester_localization.harvest_map import mount_rotation

FONT=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'figure.dpi':150,'savefig.dpi':170,'font.size':10,'axes.grid':True,'grid.alpha':.2})

def label(ax,title,x='东 E / m',y='北 N / m'):
    ax.set_title(title,fontproperties=FONT,fontsize=12);ax.set_xlabel(x,fontproperties=FONT);ax.set_ylabel(y,fontproperties=FONT)

def trajectory(folder,cfg):
    data=list(csv.DictReader((folder/'trajectory.csv').open()))
    ts=np.array([int(r['stamp_ns']) for r in data],np.int64)
    chain=np.array([int(r['chain_id']) for r in data]);t=(ts-cfg['bag_start_ns'])*1e-9
    p=np.array([[float(r[k]) for k in ['imu_e_m','imu_n_m','imu_u_m']] for r in data])
    q=np.array([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in data])
    rot=Rotation.from_quat(q);front=rot.apply(mount_rotation(cfg['navigation']).T@np.array([1.,0.,0.]))
    yaw=np.degrees(np.unwrap(np.arctan2(front[:,1],front[:,0])))
    valid=(ts>=cfg['start_ns'])&(ts<=cfg['end_ns'])
    breaks=np.r_[False,np.diff(chain)!=0];plot_p=p.copy();plot_yaw=yaw.copy();plot_p[breaks]=np.nan;plot_yaw[breaks]=np.nan
    return dict(ts=ts,t=t,p=p,plot_p=plot_p,yaw=plot_yaw,valid=valid)

def rate(rows,key):
    values=[r[key] for r in rows]
    return (len(values)-1)*1e9/(values[-1]-values[0]) if len(values)>1 else 0.

def main():
    out=ROOT/'results/delivery';out.mkdir(parents=True,exist_ok=True)
    before=ROOT/'results/turn_before_verified';after=ROOT/'results/turn_after_verified'
    runs=sorted(p for p in (ROOT/'results').glob('bag_*') if (p/'replay_result.json').exists())
    ros=runs[-1];cfg=read(after/'run_config.json');nav=read(ROOT/'results/turn_1025_checked/comparison.json')
    short=read(ROOT/'results/oct13_short_gap/comparison.json')
    frames=[[json.loads(l) for l in (p/'frames.jsonl').read_text().splitlines()] for p in [before,after]]
    assert len(frames[0])==len(frames[1])==351
    assert all(a['source']==b['source'] and a['prediction_logits_sha256']==b['prediction_logits_sha256'] for a,b in zip(*frames))
    changed=[dict(source_s=(b['source_stamp_ns']-cfg['bag_start_ns'])*1e-9,reason=b['reason'])
             for a,b in zip(*frames) if a['mapped'] and not b['mapped']]
    source_frames=[json.loads(l) for l in (after/'source_frames.jsonl').read_text().splitlines()]
    assert len(source_frames)==164 and all(r['source']['pose_quality']['accepted'] for r in source_frames)
    # Recheck every admitted observation against saved immutable pose quality.
    from pose_quality import require_mapping_support
    raw=list(csv.DictReader((after/'navigation/trajectory.csv').open()))
    poses=[(int(r['stamp_ns']),int(r['chain_id']),np.zeros(3),np.array([0.,0.,0.,1.])) for r in raw]
    qualities={q['stamp_ns']:q for q in map(json.loads,(after/'navigation/pose_quality.jsonl').read_text().splitlines())}
    events=list(map(json.loads,(after/'navigation/navigation_events.jsonl').read_text().splitlines()))
    blocked=[dict(start_ns=r['start_ns'],end_ns=r['end_ns']) for r in events if r['event']=='imu_loss_interval']
    for r in source_frames:
        q=r['source']['pose_quality'];require_mapping_support(poses,qualities,blocked,q['support_start_ns'],q['support_end_ns'])
    summaries={label:read(p/'summary.json') for label,p in [('before',before),('after',after)]}
    segmentation=[json.loads(l) for l in (ros/'segmentation.jsonl').read_text().splitlines()]
    mapping=[json.loads(l) for l in (ros/'mapping.jsonl').read_text().splitlines()]
    accepted=[r for r in mapping if r['accepted']]
    rr=read(ros/'replay_result.json');assert rr['error'] is None and all(c['exit_code']==0 for c in rr['children'])
    stats=dict(offline=summaries,identical_predictions=351,quality_gate_extra_skips=changed,
        all_admitted_frames_rechecked=True,ros_output=str(ros),ros_completed=True,
        ros_segmentation=read(ros/'segmentation_summary.json'),ros_map=read(ros/'mapping_summary.json'),
        ros_segmentation_output_hz=rate(segmentation,'published_mono_ns'),
        ros_map_accepted_output_hz=rate(accepted,'complete_mono_ns'),
        ros_map_compute_ms_p50=float(np.median([r['map_worker_ms'] for r in accepted])),
        ros_map_compute_ms_p95=float(np.percentile([r['map_worker_ms'] for r in accepted],95)),
        ros_segmentation_latency_ms_p95=float(np.percentile([r['receive_to_publish_ms'] for r in segmentation],95)),
        localization_turn=nav,localization_short_loss=short,
        no_independent_pose_or_map_accuracy=True,full37min_not_rerun_this_revision=True)
    write(out/'verification.json',stats)
    colors=np.array(COLORS+[[183,136,255]])/255.
    arrays=[]
    for p in [before,after]:
        with np.load(p/'semantic_xy.npz',allow_pickle=False) as z:arrays.append({k:z[k] for k in ['xyzi','semantic','confidence','active','flags']})
    allpoints=np.concatenate([a['xyzi'][a['active'],:2] for a in arrays]);lo=allpoints.min(0)-2;hi=allpoints.max(0)+2
    fig,axs=plt.subplots(1,2,figsize=(13,6),constrained_layout=True)
    for ax,a,title in zip(axs,arrays,['修改前：恢复即继续入图','修改后：恢复检查＋定位质量门控']):
        good=a['active'];ids=np.where(a['semantic'][good]==65535,4,a['semantic'][good]).astype(int)
        ids=np.where((a['flags'][good]&12)!=0,5,ids)
        ax.scatter(a['xyzi'][good,0],a['xyzi'][good,1],s=3,c=colors[ids],marker='s',linewidths=0,rasterized=True)
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal');label(ax,title)
    from matplotlib.patches import Patch
    fig.legend([Patch(color=c) for c in colors],NAMES+['冲突 / 待确认'],prop=FONT,loc='lower center',ncol=6,bbox_to_anchor=(.5,-.10))
    fig.suptitle('同一原包 17:05—17:40 · 冻结 SegFormer-B0 · 相同 ENU 原点与输入',fontproperties=FONT)
    fig.savefig(out/'map_comparison.png',bbox_inches='tight');plt.close(fig)
    # The comparison deliberately includes the direct-GNSS baseline. It is a
    # sensor-derived reference and is not independent ground truth.
    turncfg=read(ROOT/'results/turn_1025_checked/config.json');turncfg.update(start_ns=nav['source_start_ns'],end_ns=nav['source_end_ns'])
    ta=trajectory(ROOT/'results/turn_1025_checked/v3',turncfg);tb=trajectory(ROOT/'results/turn_1025_checked/v4',turncfg)
    direct=read(ROOT/'results/turn_1025_checked/direct_gnss.json');dp=np.array([r['position'] for r in direct])
    fig,axs=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for a,name,c,style in [(ta,'v3','#4477bb','--'),(tb,'v4','#ee8844','-')]:
        m=a['valid'];axs[0,0].plot(a['plot_p'][m,0],a['plot_p'][m,1],style,label=name,color=c)
        axs[0,1].plot(a['t'][m],a['yaw'][m],style,label=name,color=c)
    axs[0,0].plot(dp[:,0],dp[:,1],':',label='direct GNSS + heading',color='#7755aa')
    axs[0,0].set_aspect('equal');label(axs[0,0],'转弯轨迹：长缺口仍断开');axs[0,0].legend()
    label(axs[0,1],'车头航向：保持原 GNSS 连续约束','原包秒数','ENU yaw / deg');axs[0,1].legend()
    qs=list(map(json.loads,(ROOT/'results/turn_1025_checked/v4/pose_quality.jsonl').read_text().splitlines()))
    tt=np.array([(q['stamp_ns']-turncfg['bag_start_ns'])*1e-9 for q in qs]);ok=np.array([q['map_eligible'] for q in qs])
    axs[1,0].step(tt,ok.astype(int),where='post',color='#288966');axs[1,0].set_xlim(1025,1060);axs[1,0].set_yticks([0,1],['hold','accept'])
    for e in blocked:axs[1,0].axvspan((e['start_ns']-turncfg['bag_start_ns'])*1e-9,(e['end_ns']-turncfg['bag_start_ns'])*1e-9,color='red',alpha=.2)
    label(axs[1,0],'地图准入状态：缺口及恢复期暂缓','原包秒数','入图状态')
    scfg=read(ROOT/'results/oct13_short_gap/config.json');scfg.update(start_ns=short['source_start_ns'],end_ns=short['source_end_ns'])
    sa=trajectory(ROOT/'results/oct13_short_gap/v3',scfg);sb=trajectory(ROOT/'results/oct13_short_gap/v4',scfg)
    for a,name,c,style in [(sa,'v3','#4477bb','--'),(sb,'v4','#ee8844','-')]:
        m=a['valid'];axs[1,1].plot(a['t'][m],a['plot_p'][m,0],style,color=c,label=name)
    axs[1,1].set_xlim(4370.5,4372.5);label(axs[1,1],'另一实录：6 ms 缺帧不再触发 0.555 s 定位空档','10月13日原包秒数','IMU E / m');axs[1,1].legend()
    fig.suptitle('定位连续性验证 · GNSS 对照不是独立真值',fontproperties=FONT)
    fig.savefig(out/'pose_diagnostics.png',bbox_inches='tight');plt.close(fig)
    for p,name in [(before/'semantic_mapping_full.mp4','before.mp4'),(after/'semantic_mapping_full.mp4','after.mp4'),
        (after/'semantic_map.npz','semantic_map.npz'),(after/'semantic_xy.npz','semantic_xy.npz'),
        (after/'source_frames.jsonl','source_frames.jsonl'),(after/'navigation/pose_quality.jsonl','pose_quality.jsonl'),
        (ROOT/'config/run.json','run_config.json'),(ROOT/'evidence/tests_final.log','tests.log')]:shutil.copyfile(p,out/name)
    command=f'bash {ROOT}/code/replay_bag.sh'
    commands=f'''在 Jetson 终端运行，默认重放原来的 37 分 24.64 秒全段：\n{command}\n\n先检查本次验证的转弯段（17:05—17:40）：\n{command} --start-offset 1025 --duration 35\n\n无桌面窗口：添加 --headless；默认回放域 109，网页端口 8809。\n网页：http://127.0.0.1:8809\n只读原始录包，不检查现场相机，不启动传感器或车辆控制。\n\n从 Mac 运行并查看：\nssh -L 8809:127.0.0.1:8809 autohar-jetson 'bash {ROOT}/code/replay_bag.sh --headless'\n然后在 Mac 浏览器打开 http://127.0.0.1:8809\n\n本次只完成短段回归验证，没有用新版重新生成 37 分钟全程地图。\n'''
    (out/'测试命令.txt').write_text(commands)
    ss=stats['ros_segmentation'];mm=stats['ros_map'];oldcount=summaries['before']['map_accepted'];newcount=summaries['after']['map_accepted']
    css='body{font:16px system-ui;background:#101a26;color:#dde8f2;max-width:1380px;margin:auto;padding:30px;line-height:1.75}h1{font-size:28px}h2{font-size:21px;margin-top:36px}a{color:#86c5ff}img{width:100%;background:white;border-radius:8px}video{width:100%;background:#000}table{border-collapse:collapse;width:100%}td,th{border:1px solid #405165;padding:10px;text-align:left}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}.card{background:#1b2a3b;padding:18px;border-radius:10px}.note{color:#edcd8f}pre{white-space:pre-wrap;background:#0b141f;padding:18px}button,select{padding:8px;background:#314154;color:white;border:0;border-radius:4px}@media(max-width:800px){.grid{grid-template-columns:1fr}}'
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>定位连续性修复与转弯验证</title><style>{css}</style>
<h1>定位连续性修复与转弯验证</h1><p>冻结 segformer_extended / SegFormer-B0，TensorRT FP16。沿用 IMU＋GNSS ESKF，保持连续航向约束和高质量 GNSS 优先；不包含 LiDAR 特征匹配。</p>
<p class="note">本次对照范围是 10 月 8 日原包的 17:05—17:40，共 35 秒；不是新生成的 37 分钟全程结果。另用 10 月 13 日 19 秒实录核查短缺帧。</p>
<div class="card"><b>修改内容</b><ul><li>3—20 ms 缺帧保留滤波状态，仅做有界预测并增加不确定度；整个缺失区间禁止入图。超过 20 ms 停止传播并重新初始化。</li><li>长缺口恢复后，检查同一 ENU 原点下的 GNSS 运动连续性和姿态，再等待连续有效更新；异常恢复或较大单次修正会阻止接回旧图。</li><li>每次点云入图检查相机时刻、逐点时间及插值两端的定位质量。拒绝时不修改地图；已有视野外观测继续保留。</li><li>显示尺度固定，白箭头表示当前定位，金圈表示最后入图位置。输入停流或定位中断有明确状态。</li></ul></div>
<h2>同一输入，修改前后</h2><p>351 张原图和 351 份网络输出逐帧哈希一致。两次各尝试 175 次建图，接受 {oldcount} → {newcount} 次；新增暂缓的 5 次来自恢复等待和被拒绝的 GNSS 更新。入图减少不等于地图更不准确，也不能把它单独当作精度改善。</p>
<p><button id="play">同时播放 / 暂停</button> <label>播放速度 <select id="speed"><option>0.5</option><option selected>1</option><option>2</option><option>4</option></select> 倍</label></p>
<div class="grid"><div><b>修改前</b><video id="before" controls preload="metadata" src="before.mp4"></video><a download href="before.mp4">下载修改前视频</a></div><div><b>修改后</b><video id="after" controls preload="metadata" src="after.mp4"></video><a download href="after.mp4">下载修改后视频</a></div></div>
<p>视频按原始时间 10 fps 编码，时长均 35 秒；离线处理速度不是现场实时吞吐。</p>
<img src="map_comparison.png" alt="同范围语义地图对照"><p><a download href="map_comparison.png">下载地图对照 PNG</a> · <a download href="semantic_map.npz">三维语义地图 NPZ</a> · <a download href="semantic_xy.npz">地表语义概览 NPZ</a></p>
<h2>定位和地图准入证据</h2><img src="pose_diagnostics.png" alt="定位连续性和入图状态"><p><a download href="pose_diagnostics.png">下载定位诊断 PNG</a></p>
<p>真实 6.004 ms 缺帧：旧版产生 0.555 秒无定位输出，新版保留原滤波链，缺失区间仍禁止入图。转弯段的长缺口仍有 0.733 秒无定位输出；新版没有填造中间位姿。恢复时的运动一致性残差为 2.72 cm，通过的是配置中的连续性门控，不是独立定位精度。</p>
<h2>实际 ROS 原速回放</h2><table><tr><th>项目</th><th>实测结果</th></tr>
<tr><td>冻结模型</td><td>SegFormer-B0 / {cfg['model_id']}</td></tr>
<tr><td>相机发布 / 分割接收 / 分割输出</td><td>351 / {ss['received']} / {ss['processed']} 帧；采用保留最新帧调度</td></tr>
<tr><td>分割输出频率</td><td>{stats['ros_segmentation_output_hz']:.2f} Hz（短段墙钟输出频率，非仅模型前向）</td></tr>
<tr><td>地图实际接受频率</td><td>{stats['ros_map_accepted_output_hz']:.2f} Hz；上限 5 Hz，质量不合格帧跳过</td></tr>
<tr><td>地图单次计算</td><td>中位 {stats['ros_map_compute_ms_p50']:.1f} ms / P95 {stats['ros_map_compute_ms_p95']:.1f} ms</td></tr>
<tr><td>导航输入</td><td>19,401 条 IMU + 195 条 GNSS 完整接收并处理；无迟到丢弃</td></tr>
<tr><td>ROS 当前图</td><td>{mm['counts']['active_voxels']:,} 活跃体素；{mm['counts']['active_unknown_voxels']:,} 未知；{mm['counts']['active_conflicts']} 冲突</td></tr></table>
<p>编码：0 未收获水稻；1 道路；2 已收获区域预测；3 不可通行区域；65535 未知。坐标为米制 ENU，原点 {cfg['navigation']['geodetic_origin']}。置信度、概率、观测次数、时间与来源保存在 NPZ 和来源清单中。收获完成字段仍未由预测自动确认。</p>
<h2>测试命令与下载</h2><p>在 Jetson 终端运行以下命令，默认重放原来的完整 37 分钟数据，无须连接现场相机：</p><pre>{html.escape(command)}</pre>
<p>短段测试追加 <code>--start-offset 1025 --duration 35</code>。页面为 <code>http://127.0.0.1:8809</code>；新流程使用独立域 109。命令会创建新的结果目录，不覆盖原包、默认模型或旧地图。</p>
<p><a download href="测试命令.txt">下载完整命令</a> · <a download href="verification.json">验证清单</a> · <a download href="run_config.json">完整配置</a> · <a download href="tests.log">测试记录</a> · <a download href="pose_quality.jsonl">定位质量记录</a> · <a download href="source_frames.jsonl">入图来源记录</a> · <a download href="code_config.zip">代码与配置</a> · <a download href="preservation.json">原件与进程核对</a> · <a download href="交付文件.zip">全部交付文件</a></p>
<h2>仍需解决</h2><p>本次修复的是短缺帧重置、恢复准入和显示尺度问题，没有增加 LiDAR 匹配、历史地图重优化或回环。连续状态下的 ESKF 估计没有为画面效果而平滑或平移；长中断仍会暂缓建图。门控阈值是可复现的工程初值，还没有独立地图真值和现场闭环验收。未重新运行新版 37 分钟全程，也未启动实车采集或控制。</p>
<script>const vs=[document.getElementById('before'),document.getElementById('after')];document.getElementById('speed').onchange=e=>vs.forEach(v=>v.playbackRate=+e.target.value);document.getElementById('play').onclick=()=>{{const paused=vs[1].paused;vs[0].currentTime=vs[1].currentTime;vs.forEach(v=>paused?v.play():v.pause())}};</script></html>'''
    (out/'index.html').write_text(page)
    with zipfile.ZipFile(out/'code_config.zip','w',zipfile.ZIP_DEFLATED) as z:
        for folder in ['code','config']:
            for p in (ROOT/folder).rglob('*'):
                if p.is_file() and not p.name.startswith('.') and '__pycache__' not in p.parts:z.write(p,str(p.relative_to(ROOT)))
        for name in ['engine_manifest.json','engine_validation.json']:z.write(ROOT/'evidence'/name,'evidence/'+name)
    print(json.dumps(dict(delivery=str(out),identical_predictions=351,segmentation_hz=stats['ros_segmentation_output_hz'],map_hz=stats['ros_map_accepted_output_hz'])),flush=True)

if __name__=='__main__':main()
