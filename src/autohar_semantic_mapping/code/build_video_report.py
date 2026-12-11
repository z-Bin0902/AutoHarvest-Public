"""Local video player with actual playback-rate control and source inventory."""
from bindings import *
import argparse,html,os
from collections import Counter
import numpy as np

def duration(s):
    s=round(s);return f'{s//3600:02d}:{s//60%60:02d}:{s%60:02d}'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--qa',action='store_true');a=ap.parse_args();source=Path(a.input);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    summary=read(source/'summary.json');video=read(source/'video_summary.json');cfg=read(source/'run_config.json')
    assert summary['completed'] and (a.qa or summary['full_bag_reached_end'])
    verified=read(source/'verification.json')
    assert verified['passed'] and (a.qa or verified['full_bag'])
    assert not video['evaluation_metrics_displayed']
    inventory=read(ROOT/'evidence/data_inventory.json');sessions=inventory['recordings']
    prefix=os.path.relpath(source,out);four=sum(s['has_four_sensor_topics'] for s in sessions)
    record_rows=''.join('<tr'+(' class="selected"' if s['session']==cfg['session'] else '')+'>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in
        [s['session'],duration(s['duration_s']),'四路均有' if s['has_four_sensor_topics'] else '缺少定位或其他话题',s['storage']])+'</tr>'
        for s in sorted(sessions,key=lambda s:s['session'],reverse=True))
    skipped='、'.join(f'{html.escape(str(k))}：{v}' for k,v in summary['map_skipped'].items()) or '无'
    labels=['未收获水稻','道路','已收获区域','不可通行区域','未知'];counts=[]
    with np.load(source/'semantic_map.npz',allow_pickle=False) as m:
        for c in [0,1,2,3,65535]:counts.append(int(((m['semantic']==c)&m['active']).sum()))
        conflict=int((((m['flags']&12)!=0)&m['active']).sum())
    title='流程验证视频（8 秒）' if a.qa else '37 分钟整段 · 语义建图视频'
    css='''*{box-sizing:border-box}body{margin:0;background:#101923;color:#e2ecf5;font:16px system-ui;line-height:1.65}main{max-width:1500px;margin:auto;padding:28px}h1{font-size:28px;margin:0 0 8px}h2{font-size:21px;margin:0 0 14px}p{margin:6px 0 16px}.muted,small{color:#a8bccf}section{background:#192837;border:1px solid #30475a;border-radius:12px;padding:20px;margin:18px 0}video{display:block;width:100%;background:#071018;border-radius:8px;max-height:78vh}.controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:14px 0}button,select{background:#263f53;color:#fff;border:1px solid #52738e;padding:8px 14px;border-radius:6px;font:inherit;cursor:pointer}button:hover{background:#365775}input[type=range]{flex:1;min-width:180px;accent-color:#65c1e7}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.card{background:#23384a;border-radius:8px;padding:14px}.card strong{display:block;font-size:24px;color:#85d7f6}.small{font-size:14px}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:14px}th,td{padding:9px;border-bottom:1px solid #344b5e;text-align:left}td:first-child{white-space:nowrap}.selected{background:#254839}a{color:#87d8fa}code{overflow-wrap:anywhere}pre{background:#0e1b28;padding:14px;white-space:pre-wrap;overflow-wrap:anywhere}details>summary{cursor:pointer;color:#a9def4}img{max-width:100%;border-radius:8px}.legend{display:flex;flex-wrap:wrap;gap:18px}.swatch{display:inline-block;width:12px;height:12px;margin-right:6px}.error{color:#ffd177}#playMetrics{min-width:240px}@media(max-width:900px){main{padding:12px}.cards{grid-template-columns:1fr 1fr}}'''
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}</style><main>
<h1>{title}</h1><p class="muted">{html.escape(cfg['session'])} · 冻结 SegFormer-B0 · TensorRT FP16 · 原始数据只读</p>
<section><video id="movie" controls playsinline preload="metadata" poster="{prefix}/final_frame.png" src="{prefix}/semantic_mapping_full.mp4"></video>
<div class="controls"><button id="play">播放</button><button id="back">退 10 秒</button><button id="forward">进 10 秒</button><label>速度 <select id="speed"><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="0.75">0.75×</option><option value="1" selected>1×</option><option value="1.5">1.5×</option><option value="2">2×</option><option value="4">4×</option><option value="8">8×</option></select></label><button id="fullscreen">全屏</button><span id="playMetrics" class="muted">视频编码 10 fps · 1×</span></div>
<div class="controls"><span id="time">00:00 / {duration(video['duration_s'])}</span><input id="seek" aria-label="视频进度" type="range" min="0" max="{video['duration_s']}" value="0" step="0.1"></div>
<p class="small muted">画面：原图、模型分割和累计语义地图。视频保留完整原始时间线；开头无相机、定位缺口和跳过原因均保留。地图默认随已观测范围自动适应全图。可按空格播放/暂停、左右方向键前后移动。</p>
<p><a href="{prefix}/semantic_mapping_full.mp4" download>下载完整 MP4</a>　<a href="{prefix}/final_frame.png">查看最终状态 PNG</a>　<a href="{prefix}/semantic_map.npz">语义地图 NPZ</a></p>
<p id="mediaError" class="error" hidden></p></section>
<section><div class="cards"><div class="card">原始记录范围<strong>{duration(summary['source_duration_s'])}</strong></div><div class="card">逐帧分割<strong>{summary['images_inferred']:,} 帧</strong></div><div class="card">接受建图观测<strong>{summary['map_accepted']:,} 次</strong></div><div class="card">本次离线平均吞吐<strong>{summary['average_offline_throughput_fps']:.2f} 帧/s</strong></div></div>
<p class="small muted">原始相机约 10 Hz；建图按源时间 5 Hz 选帧。画面中的处理帧率按本次墙钟计时，包含读盘和视频制作；播放倍速、视频 10 fps 与在线处理能力分别记录。制片用时 {duration(summary['wall_s'])}，峰值进程内存 {summary['peak_rss_mib']:.0f} MiB。</p>
<p>处理全部 {summary['processed']['image']:,} 条图像、{summary['processed']['cloud']:,} 条点云、{summary['processed']['imu']:,} 条 IMU、{summary['processed']['gnss']:,} 条 GNSS 消息。建图尝试 {summary['map_attempted']:,} 次，拒绝 {summary['map_attempted']-summary['map_accepted']:,} 次。</p>
<details><summary>跳过原因与地图状态</summary><p>{skipped}</p><p>有效三维体素：{html.escape('；'.join(f'{n} {v:,}' for n,v in zip(labels,counts)))}。冲突或待确认体素 {conflict:,}。</p><p>世界坐标为米制 ENU，原点 {cfg['navigation']['geodetic_origin']}。视野外保留最后更新；没有有效位姿、投影或可见性支撑的观测不强制赋类。收获完成状态没有从语义类别自动推断。</p></details></section>
<section><h2>目前的数据：{len(sessions)} 段带元数据录包，{four} 段含四路话题</h2><p class="muted">已检查工程约定的四个存储位置并按元数据文件身份去重。四路话题齐全不等于全段都有连续有效定位。这里展示清单，本次视频只使用高亮的 37 分钟记录。</p><details><summary>展开全部录包清单</summary><div class="scroll"><table><thead><tr><th>会话</th><th>时长</th><th>传感器话题</th><th>存储位置</th></tr></thead><tbody>{record_rows}</tbody></table></div></details></section>
<section><h2>复现与追溯</h2><p>运行在 Jetson，复用已冻结的新 SegFormer 和已有加速环境；不启动现场传感器、ROS 发布者或车辆控制。</p><pre>bash {ROOT}/code/reproduce_video.sh</pre><p class="small">模型：<code>{cfg['model_id']}</code></p><p><a href="{prefix}/verification.json">完整性及视频全解码检查</a> · <a href="{prefix}/summary.json">完整运行统计</a> · <a href="{prefix}/runtime_manifest.json">源代码及输入索引哈希</a> · <a href="{prefix}/video_frames.jsonl">视频帧与源图像对应</a> · <a href="{prefix}/source_frames.jsonl">建图观测来源</a></p></section></main>
<script src="player.js"></script></html>'''
    (out/'report.html').write_text(page)
    (out/'player.js').write_text((ROOT/'code/video_player.js').read_text())
    print(out/'report.html')

if __name__=='__main__':main()
