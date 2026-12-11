"""Portable local player, eight GIF downloads, originals and a complete ZIP."""
from bindings import *
import shutil,html,zipfile,datetime


def clock(s):return f'{int(s)//60:02d}:{s%60:04.1f}'


def main():
    fullroot=Path('/home/router/Data/semantic_mapping_video_20261027T124205Z')
    full=fullroot/'results/full_37min';verified=read(full/'verification.json');assert verified['passed'] and verified['full_bag']
    highlights=read(ROOT/'results/highlights_summary.json');assert highlights['completed'] and highlights['count']==8
    assert read(ROOT/'results/gallery_verification.json')['passed']
    plans={p['id']:p for p in read(ROOT/'config/highlights.json')['scenes']}
    dates=[p['acquisition_date'] for p in plans.values()]
    assert len(set(dates))==8 and len({p['session'] for p in plans.values()})==8
    date_labels=[f'{d[:4]}-{d[4:6]}-{d[6:]}' for d in dates]
    batch_rows=''.join(f'<tr><td>{p["id"]}</td><td>{d}</td><td>{html.escape(p["session"])}</td></tr>' for p,d in zip(plans.values(),date_labels))
    out=ROOT/'results/downloads';out.mkdir(exist_ok=False);(out/'video').mkdir();(out/'scenes').mkdir()
    full_names=['semantic_mapping_full.mp4','final_frame.png','final_semantic_raster.png','summary.json','verification.json']
    for name in full_names:shutil.copy2(full/name,out/'video'/name)
    shutil.copy2(fullroot/'evidence/data_inventory.json',out/'data_inventory.json')
    shutil.copy2(ROOT/'results/gallery_verification.json',out/'gallery_verification.json')
    shutil.copy2(fullroot/'code/video_player.js',out/'player.js')
    cards=[];scope=[]
    media=['original.png','segmentation.png','segmentation_overlay.png','current_map.png','representative.png',
           'representative_source.json','prediction_labels.npz','gif_verification.json']
    for result in highlights['scenes']:
        key=result['id'];plan=plans[key];dest=out/'scenes'/key;dest.mkdir()
        for name in media+[f'scene_{key}.gif',f'scene_{key}.mp4']:shutil.copy2(ROOT/'results'/key/name,dest/name)
        for name in ['summary.json','verification.json','run_config.json']:shutil.copy2(ROOT/'results'/key/name,dest/name)
        prefix=f'scenes/{key}/';source_range='—'.join(clock(t) for t in result['source_range_s'])
        split_label={'val':'原冻结验证范围','train':'原训练会话回放','unlabelled_raw_demonstration':'未标注原始会话，仅作展示'}[plan['split']]
        details=f"{plan['session']} · 原包 {source_range} · {split_label} · 预测范围 y &lt; {plan['roi_bottom']}"
        links=' '.join(f'<a download href="{prefix}{name}">{label}</a>' for name,label in
            [(f'scene_{key}.gif','下载 GIF'),(f'scene_{key}.mp4','下载 MP4'),('original.png','原图 PNG'),
             ('segmentation.png','分割 PNG'),('segmentation_overlay.png','叠加 PNG'),('current_map.png','当前地图 PNG'),('representative.png','三联图 PNG')])
        cards.append(f'''<section class="scene"><h2>{key} · {html.escape(plan['title'])}</h2><p class="muted">{details}</p>
<details class="animation"><summary>播放 5 秒 GIF（循环）</summary><img data-src="{prefix}scene_{key}.gif" alt="{html.escape(plan['title'])}：原图、模型分割、累计地图"></details>
<img class="preview" loading="lazy" src="{prefix}representative.png" alt="场景三联静态图">
<div class="downloads">{links}</div><p class="small muted">地图从原包 {plan['source_scope_label']} 范围内的真实观测累计；这里展示其中 5 秒。静态图取自动图中段的真实相机帧。</p></section>''')
        scope.append(dict(id=key,title=plan['title'],session=plan['session'],acquisition_date=plan['acquisition_date'],gif_range_s=result['source_range_s'],
            map_accumulation_source_scope=plan['source_scope_label'],duration_ms=result['gif_duration_ms'],
            split=plan['split'],roi_bottom=plan['roi_bottom'],roi_policy=plan['roi_policy'],source=result['representative']))
    write(out/'scenes.json',scope)
    css='''*{box-sizing:border-box}body{margin:0;background:#101a26;color:#e4edf5;font:16px system-ui;line-height:1.7}main{max-width:1500px;margin:auto;padding:26px}h1{font-size:30px;margin-bottom:6px}h2{font-size:23px;margin:0 0 6px}p{margin:7px 0 16px}.muted{color:#adbed0}.small{font-size:14px}section{padding:20px;margin:22px 0;background:#192938;border:1px solid #344c60;border-radius:12px}img,video{width:100%;display:block;border-radius:8px}video{max-height:80vh;background:#07121d}.controls,.downloads{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:14px 0}a{color:#92ddff}.downloads a,.button,button,select{background:#29465a;border:1px solid #54788e;border-radius:6px;padding:8px 12px;text-decoration:none;color:#e4f5ff;font:inherit;cursor:pointer}input[type=range]{flex:1;min-width:200px}summary{cursor:pointer;padding:10px;background:#2a4355;border-radius:6px;margin-bottom:12px}.animation[open]+.preview{display:none}.error{color:#ffd075}pre{white-space:pre-wrap;overflow-wrap:anywhere}footer{color:#a6b8ca;padding:20px 0}@media(max-width:800px){main{padding:10px}section{padding:10px}h1{font-size:25px}}'''
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>完整语义建图视频与 8 个场景动图</title><style>{css}</style><main>
<h1>8 个不同采集日期的语义建图动图</h1><p class="muted">冻结 SegFormer-B0 · 原始记录回放 · IMU＋GNSS ESKF · 每个 5 秒 · 附原 37 分钟完整视频</p>
<p><a class="button" download href="../semantic_mapping_media.zip">下载全部媒体 ZIP</a>　<a href="README.txt">查看说明</a>　<a href="manifest.json">文件校验清单</a></p>
<section><h2>37 分 24.7 秒完整视频</h2><p class="muted">20261008T051116Z · 全部 {verified['all_camera_frames_inferred']:,} 张原始相机图像已分割 · 原始时间范围完整保留</p>
<video id="movie" controls playsinline preload="metadata" poster="video/final_frame.png" src="video/semantic_mapping_full.mp4"></video>
<div class="controls"><button id="play">播放</button><button id="back">退 10 秒</button><button id="forward">进 10 秒</button><label>速度 <select id="speed">{''.join(f'<option value="{v}"'+(' selected' if v==1 else '')+f'>{v}×</option>' for v in [.25,.5,.75,1,1.5,2,4,8])}</select></label><button id="fullscreen">全屏</button><span id="playMetrics">视频编码 10 fps · 1×</span></div>
<div class="controls"><span id="time">00:00 / 37:25</span><input id="seek" type="range" aria-label="视频进度" min="0" max="2244.7" step="0.1" value="0"></div><p id="mediaError" class="error" hidden></p>
<div class="downloads"><a download href="video/semantic_mapping_full.mp4">下载完整 MP4</a><a download href="video/final_frame.png">下载最终状态 PNG</a></div>
<p class="small muted">原始录包开头约 27 秒没有相机图像，视频保留了这段等待画面。帧率已显示；播放器倍速只改变观看速度，离线处理帧率包含读盘、定位、建图和制片。有效观测不足时明确跳过，并保留已有地图。</p></section>
<section><h2>8 个日期、8 段不同录包，每个动图 5 秒</h2><p>本次更正了先前重复选用同一采集日期的问题。点击“播放 5 秒 GIF”观看。每段包含原图、模型分割和对应时刻的片段累计地图；下方可分别下载原图、分割图和地图。GIF 为 1280×720，另附 1600×900 MP4。</p><div style="overflow:auto"><table style="width:100%;text-align:left"><thead><tr><th>序号</th><th>采集日期</th><th>原始录包</th></tr></thead><tbody>{batch_rows}</tbody></table></div><p class="muted">没有用人工标注生成地图。10 月 4 日采用原验证范围及 y &lt; 868 ROI，范围外为未知；其他日期按会话元数据处理。新增未标注会话只做原始数据预测展示，不并入冻结划分、不计算精度。每个片段均使用真实 GNSS/IMU 位姿支撑，缺口拒绝。</p></section>
{''.join(cards)}
<footer>当前盘点：42 段带元数据录包，25 段含相机、LiDAR、IMU、GNSS 四路话题。<a href="data_inventory.json">下载录包清单</a>。话题齐全不代表定位全程有效。<br>ZIP 解压后打开 index.html；每个媒体文件都可独立保存。原始录包、默认权重和现有程序未替换。</footer></main>
<script src="player.js"></script><script>document.querySelectorAll('details.animation').forEach(d=>d.addEventListener('toggle',()=>{{const i=d.querySelector('img');if(d.open)i.src=i.dataset.src;else i.removeAttribute('src')}}));</script></html>'''
    (out/'index.html').write_text(page)
    (out/'README.txt').write_text('八个不同采集日期的五秒场景动图，附已完成的完整视频\n\n采集日期：'+', '.join(date_labels)+'\n每个动图使用不同原始录包，日期及录包唯一性已核查。\n解压后打开 index.html。完整视频可调 0.25—8 倍速，每个 GIF 为 5 秒循环。\n'+
        '八个动图分别提供原图、分割图、叠加图、当前地图和三联图 PNG；prediction_labels.npz 保留 0/1/2/3/65535 类别编码。\n'+
        '0 未收获水稻，1 道路，2 已收获区域，3 不可通行区域，65535 未知。紫色表示冲突或待确认。\n'+
        '场景地图只累计各自标明片段内的真实观测，不表示这些其他录包都已全程建图。没有用人工标注生成预测。\n'+
        '新增未标注会话仅作原始数据预测展示，不并入冻结划分，不作精度评价；预测全画幅不代表全画幅具备人工监督。\n'+
        '完整录包为 2026-10-08 的 2244.641 秒，视频恒定 10 fps，末帧补齐到 2244.7 秒。所有原始相机帧都推理，显示按时间重采样。\n'+
        '源时间与相机/点云来源见 scenes.json；整段视频核查见 video/verification.json。所有媒体 SHA256 见 manifest.json。\n')
    files={str(p.relative_to(out)):dict(size=p.stat().st_size,sha256=sha(p)) for p in sorted(out.rglob('*')) if p.is_file()}
    write(out/'manifest.json',dict(files=files,scene_count=8,gif_duration_ms=5000,model_id=verified['model_id'],
        distinct_acquisition_dates=dates,distinct_recordings=8,
        complete_video_duration_s=verified['video_duration_s'],created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    archive=ROOT/'results/semantic_mapping_media.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():z.write(p,p.relative_to(out))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    write(ROOT/'results/package_verification.json',dict(passed=True,archive=str(archive),sha256=sha(archive),
        size_bytes=archive.stat().st_size,scene_count=8,each_gif_ms=5000,files=len(files)+1,
        all_media_are_local=True,archive_crc_verified=True))
    print(json.dumps(dict(player=str(out/'index.html'),archive=str(archive),bytes=archive.stat().st_size)))


if __name__=='__main__':main()
