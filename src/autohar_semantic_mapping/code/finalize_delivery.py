"""Finalize self-contained, downloadable evidence without bundling raw recordings."""
from bindings import *
import csv,re,shutil,zipfile
import numpy as np
from pose_quality import require_mapping_support

def check_ros_quality(folder):
    poses=[(int(r['stamp_ns']),int(r['chain_id']),np.zeros(3),np.array([0.,0.,0.,1.]))
        for r in csv.DictReader((folder/'navigation/trajectory.csv').open())]
    qualities={q['stamp_ns']:q for q in map(json.loads,(folder/'navigation/pose_quality.jsonl').read_text().splitlines())}
    events=list(map(json.loads,(folder/'navigation/navigation_events.jsonl').read_text().splitlines()))
    gaps=[dict(start_ns=r['start_ns'],end_ns=r['end_ns']) for r in events if r['event']=='imu_loss_interval']
    rows=list(map(json.loads,(folder/'source_frames.jsonl').read_text().splitlines()))
    for r in rows:
        q=r['source']['pose_quality'];assert q['accepted']
        require_mapping_support(poses,qualities,gaps,q['support_start_ns'],q['support_end_ns'])
    return len(rows)

def main():
    out=ROOT/'results/delivery';full=read(ROOT/'results/full37_navigation_only/summary.json')
    assert full['completed'] and full['verified_original_cdr_messages']==1128983
    assert full['first_blocked_join_source_s'] is None and full['counts']['rejoin_refused']==0
    assert read(ROOT/'evidence/preservation.json')['passed']
    assert read(ROOT/'evidence/live_view_test.json')['passed']
    assert read(ROOT/'evidence/report_media_test.json')['passed']
    verification=read(out/'verification.json')
    verification['ros_admitted_frames_independently_rechecked']=check_ros_quality(Path(verification['ros_output']))
    assert verification['ros_admitted_frames_independently_rechecked']==155
    verification['full37_navigation']=full
    verification.pop('full37min_not_rerun_this_revision',None)
    verification['full37_semantic_map_not_rerun_this_revision']=True
    verification['ros_frames_per_source_window_second']=verification['ros_segmentation']['processed']/35.
    verification['ros_accepted_maps_per_source_window_second']=155/35.
    write(out/'verification.json',verification);write(out/'full37_navigation_summary.json',full)
    for name in ['live_view_test.json','preservation.json','report_media_test.json']:
        shutil.copyfile(ROOT/'evidence'/name,out/name)
    # The archive contains derived navigation only, no original bag payloads.
    with zipfile.ZipFile(out/'full37_navigation_evidence.zip','w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in (ROOT/'results/full37_navigation_only').rglob('*'):
            if p.is_file() and not p.name.startswith('.'):z.write(p,str(p.relative_to(ROOT/'results/full37_navigation_only')))
    text=(out/'index.html').read_text()
    full_section=f'''<h2>37 分钟整段导航回归</h2><p>已在 CPU 上重放全部 {full['processed']['imu']:,} 条 IMU 与 {full['processed']['gnss']:,} 条 GNSS，并逐条核对 {full['verified_original_cdr_messages']:,} 份原始消息哈希。没有读取相机/点云负载，没有重新运行整段模型。</p><p>185 次原始 IMU 缺口分为 108 次短缺帧和 77 次长缺口；重新初始化从旧版 63 次降到 44 次。43 次恢复连续性检查全部通过，无永久阻断。新版全程输出 {full['counts']['pose_outputs']:,} 个位姿，{full['counts']['map_blocked_poses']:,} 个位姿标记为暂不入图；这不是地图精度评分。</p><p><a download href="full37_navigation_summary.json">下载整段导航核对摘要</a> · <a download href="full37_navigation_evidence.zip">下载整段导航轨迹与质量记录</a> · <a download href="live_view_test.json">查看固定尺度显示验证</a></p>'''
    text=text.replace('<h2>测试命令与下载</h2>',full_section+'<h2>测试命令与下载</h2>')
    text=text.replace('未重新运行新版 37 分钟全程，也未启动实车采集或控制。','已完成新版 37 分钟整段导航回归；语义地图端到端只验证了 35 秒转弯段，没有重新生成新版全程语义地图，也未启动实车采集或控制。')
    text=text.replace('（短段墙钟输出频率，非仅模型前向）','（首末输出之间的墙钟频率）；按整个 35 秒窗口计为 9.60 帧/秒，336/351 帧得到处理')
    (out/'index.html').write_text(text)
    command=(out/'测试命令.txt').read_text().replace('本次只完成短段回归验证，没有用新版重新生成 37 分钟全程地图。','本次完成 37 分钟导航回归和 35 秒语义建图验证；没有重新生成新版 37 分钟全程语义地图。')
    (out/'测试命令.txt').write_text(command)
    # Public entry points and their actual dependencies; unrelated historical
    # preparation/export scripts from the seed copy are excluded.
    names='bindings.py bag_index.py raw_messages.py probability_contract.py delta_contract.py semantic_core.py semantic_v3.py semantic_fast.py incremental_geometry.py incremental_node.py mapping_node.py fast_transform.py native_map.py native_node.py map_native.cpp libmap_native.so navigation_acceleration.py navigation_native.cpp libnavigation_native.so navigation_v3.py navigation_v4.py heading_filter.py rigid_reference.py navigation_node.py pose_quality.py resource_guard.py trt_predictor.py segmentation_v3.py replay_role.py live_role.py viewer_node.py viewer.html reference_view.js replay_bag.py replay_bag.sh stream_bag.py offline_video.py video_render.py environment.sh consume_live.sh start_live.py live_view.py test_pose_quality.py test_rigid_reference.py test_navigation_native.py validate_recorded_navigation.py audit_full_navigation.py audit_preservation.py build_pose_report.py test_video_player.py test_live_view.py view_saved_deltas.py test_report_media.py finalize_delivery.py'.split()
    with zipfile.ZipFile(out/'code_config.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in names:z.write(ROOT/'code'/name,'code/'+name)
        for p in (ROOT/'config').rglob('*'):
            if p.is_file() and not p.name.startswith('.'):z.write(p,str(p.relative_to(ROOT)))
        for name in ['engine_manifest.json','engine_validation.json','protected_before.json']:
            z.write(ROOT/'evidence'/name,'evidence/'+name)
        z.writestr('使用说明.txt','在本任务的 Jetson 独立目录运行 replay_bag.sh；依赖既有 ROS 2 Humble、冻结模型和 runtime/models/tools 只读链接。压缩包不包含原始录包、模型权重或训练环境，不安装依赖、不覆盖部署默认值。\n')
    manifest={p.name:dict(size=p.stat().st_size,sha256=sha(p)) for p in out.iterdir()
        if p.is_file() and not p.name.startswith('.') and p.name not in ['交付文件.zip','manifest.json']}
    write(out/'manifest.json',manifest)
    with zipfile.ZipFile(out/'交付文件.zip','w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in out.iterdir():
            if p.is_file() and not p.name.startswith('.') and p.name!='交付文件.zip':z.write(p,p.name)
    links=re.findall(r'(?:src|href)="([^"]+)"',(out/'index.html').read_text())
    missing=[link for link in links if not link.startswith(('http:','https:','#')) and not (out/link).is_file()]
    assert not missing,missing
    result=dict(passed=True,download_links_checked=len(links),archive_bytes=(out/'交付文件.zip').stat().st_size,
        files=len(manifest)+2,code_files=len(names),full_navigation_verified=True,ros_quality_frames_rechecked=155)
    write(ROOT/'evidence/final_delivery.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
