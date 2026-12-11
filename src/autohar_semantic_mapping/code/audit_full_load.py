"""Audit a completed full software replay; running nodes alone never constitute a pass."""
import argparse,json,collections,re
from pathlib import Path
import numpy as np

def read(path):return json.loads(Path(path).read_text())
def rows(path):return [json.loads(line) for line in Path(path).read_text().splitlines() if line]
def stats(values):
    a=np.asarray(values,dtype=float)
    if not len(a):return dict(count=0)
    return dict(count=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(np.max(a)))

def audit(out, expectation='full'):
    out=Path(out);origin=read(out/'player_wall_origin.json');selection=read(out.parent/'source_selection.json')
    playback=read(out/'playback_summary.json');metrics=read(out/'metrics.json')
    run=read(out/'full_run_result.json');dashboard=read(out/'dashboard_summary.json')
    expected_panels=read(out/'dashboard_ready.json').get('panel_keys',['camera','image','cloud','semantic','plan','harvest'])
    recording=read(out/'runtime_recording/recording.json') if (out/'runtime_recording/recording.json').exists() else None
    states=rows(out/'walk_states.jsonl');ages=rows(out/'data_ages.jsonl')
    plans=rows(out/'planning_timing.jsonl');controls=rows(out/'control_timing.jsonl')
    resources=rows(out/'resources.jsonl');renders=rows(out/'dashboard_timing.jsonl')
    def elapsed(ns):return (ns-origin['mono_ns'])/1e9
    # Exclude only initial five camera seconds and final one second, never bad-quality intervals.
    begin=(selection['start_recorder_ns']-origin['record_ns'])/1e9+5
    end=(selection['end_recorder_ns']-origin['record_ns'])/1e9-1
    active=lambda r:begin<=elapsed(r.get('mono_ns',r.get('observed_mono_ns',0)))<=end
    grid=np.arange(begin,end,.1);age_report={}
    for kind in ['pose','map']:
        all_rows=[r for r in ages if r['kind']==kind]
        data=[r for r in all_rows if active(r)]
        ts=np.array([elapsed(r['mono_ns']) for r in all_rows])
        indices=np.searchsorted(ts,grid,side='right')-1
        usable=indices>=0;times=grid[usable];indices=indices[usable]
        # Latest held sample ages catch gaps with no new publication.
        held=np.array([all_rows[i]['age_ms']+(t-ts[i])*1000 for t,i in zip(times,indices)])
        first=held[times<begin+20];last=held[times>end-20]
        age_report[kind]=dict(on_new_message_ms=stats([r['age_ms'] for r in data]),
            latest_held_sample_ms=stats(held),first_20s_median_ms=float(np.median(first)),
            last_20s_median_ms=float(np.median(last)),median_growth_ms=float(np.median(last)-np.median(first)),
            valid_fraction=float(np.mean([r.get('valid',True) for r in data])))
    role_cpu=collections.defaultdict(list);role_rss=collections.defaultdict(list)
    for row in resources:
        if not active(row):continue
        cpu=collections.Counter();rss=collections.Counter()
        for item in row['processes']:
            cpu[item['role']]+=item['cpu_percent'];rss[item['role']]+=item['rss_mib']
        for role,value in cpu.items():role_cpu[role].append(value);role_rss[role].append(rss[role])
    gpu=[]
    p=out/'resources.log'
    if p.exists():
        gpu=[int(x) for x in re.findall(r'GR3D_FREQ\s+(\d+)%',p.read_text())]
    resource_scope='all_thread_children' if all(r.get('process_tree_scope')=='all_thread_children' for r in resources) else 'legacy main-thread children only; C8/worker totals may be incomplete; system CPU includes all processes'
    nav=read(out/'navigation_timing.json')
    delays=[(r['received_mono_ns']-origin['mono_ns']-(r['record_ns']-origin['record_ns']))/1e6 for r in nav
            if begin<=elapsed(r['received_mono_ns'])<=end]
    csv=np.genfromtxt(out/'navigation/trajectory.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    mask=(csv['stamp_ns']>=selection['start_recorder_ns'])&(csv['stamp_ns']<=selection['end_recorder_ns'])
    xy=np.column_stack([csv['imu_e_m'][mask],csv['imu_n_m'][mask]])
    speed=np.hypot(csv['ve_mps'][mask],csv['vn_mps'][mask])
    mapping=rows(out/'mapping.jsonl')
    map_rows=[r for r in ages if r['kind']=='map']
    gaps=[]
    for a,b in sorted(zip(map_rows,map_rows[1:]),key=lambda pair:pair[1]['mono_ns']-pair[0]['mono_ns'],reverse=True)[:3]:
        reasons=collections.Counter(r.get('reason') for r in mapping if a['source_stamp_ns']<r['source_stamp_ns']<b['source_stamp_ns'])
        gaps.append(dict(begin_s=elapsed(a['mono_ns']),end_s=elapsed(b['mono_ns']),
            gap_s=(b['mono_ns']-a['mono_ns'])/1e9,rejected_decisions=dict(reasons)))
    faults=[r for r in states if r.get('gate')=='FAULT']
    nonzero_controls=sum(abs(r.get('left',0))+abs(r.get('right',0))>1e-8 for r in controls)
    nonempty_plans=sum(r['points']>=2 for r in plans)
    active_states=[r for r in states if active(r)]
    valid_nav=sum(r.get('navigation',{}).get('valid',False) for r in active_states)
    ready=read(out/'walk_ready.json')
    if 'source_map_timeout_s' in ready:
        pose_limit=ready['source_pose_timeout_s'];map_limit=ready['source_map_timeout_s']
        threshold_source='recorded WalkingRuntime ready file'
    else:
        from pkg_harvester_walk_runtime.core import assets
        pose_limit=1.;map_limit=assets()[0]['timing']['map_stale_s']
        threshold_source='unchanged project WalkingRuntime configuration at audit'
    checks=dict(navigation_age_within_live_timeout=age_report['pose']['latest_held_sample_ms']['maximum']<=pose_limit*1000,
        map_age_within_live_timeout=age_report['map']['latest_held_sample_ms']['maximum']<=map_limit*1000,
        source_at_1x=playback['achieved_playback_rate']>=.99 and playback['maximum_publish_lag_ms']<=100,
        all_original_messages_sent=playback['all_selected_published'],
        all_navigation_callbacks_completed=playback['navigation_callbacks_complete'],
        source_flow_control_disabled=not playback['source_flow_control'],
        models_at_configured_rates=metrics['fast_hz']>=4.9 and metrics['refinement_hz']>=.95,
        actual_desktop_rendering=set(dashboard['updated_panels'])==set(expected_panels) and not dashboard['errors'],
        executable_paths_generated=nonempty_plans>0,nonzero_tracking_exercised=nonzero_controls>0,
        nonzero_c8_preview_exercised=run['counts'].get('can_motion_frames',0)>0,
        gate_remained_without_fault=not faults)
    if recording is not None:
        checks['passive_recording_complete']=recording['status']=='complete'
        checks['all_source_messages_recorded']=all(recording['topic_counts'].get(topic,0)==playback['counts'][kind]
            for kind,topic in [('image','/camera/image_raw'),('cloud','/iv_points'),('imu','/imu/data'),('gnss','/gnss/nav')])
    result=dict(recording=recording,display_panels=expected_panels,checks=checks,all_workflow_active_pass=all(checks.values()),
        scope='Recorded sensor outputs, independent wall-paced ROS clock, original full software stack and real Qt rendering; virtual C8 feedback',
        excluded=['physical camera acquisition and SDK','raw LiDAR UDP receive/decoding','raw IMU serial receive/parsing',
                  'GNSS serial parsing','physical CAN and C8 response','command-responsive vehicle dynamics',
                  'full-field completion and sustained nonzero tracking when gate/plan blocked'],
        input_age_limits=dict(pose_s=pose_limit,map_s=map_limit,source=threshold_source),
        steady_window=dict(begin_s=begin,end_s=end,rule='exclude first 5 image seconds and last 1 second; retain quality failures'),
        playback=playback,models_and_map=metrics,longest_map_publication_gaps=gaps,data_age=age_report,gnss_record_schedule_to_callback_ms=stats(delays),
        resources=dict(cpu_one_full_core_percent=100,process_tree_scope=resource_scope,process_groups_cpu_percent={k:stats(v) for k,v in role_cpu.items()},
            process_groups_rss_mib_peak={k:max(v) for k,v in role_rss.items()},
            system_cpu_percent=stats([r['system_cpu_percent'] for r in resources if active(r)]),
            gpu_utilization_percent=stats(gpu),gpu_scope='all tegrastats samples including startup and drain'),
        work=dict(planning_checks=len(plans),nonempty_plans=nonempty_plans,planning_ms=stats([r['plan_ms'] for r in plans]),
            planning_reasons=dict(collections.Counter(r['reason'] for r in plans)),
            controller_calls=len(controls),nonzero_controller_calls=nonzero_controls,controller_ms=stats([r['ms'] for r in controls]),
            track_command_publications=run['counts'].get('track_commands',0),
            nonzero_c8_motion_frames=run['counts'].get('can_motion_frames',0),
            first_fault_after_source_start_s=elapsed(faults[0]['observed_mono_ns']) if faults else None,
            first_fault=faults[0] if faults else None,
            navigation_valid_state_fraction=valid_nav/len(active_states) if active_states else None,
            ui_updates=dashboard['render_updates'],ui_refresh_ms=stats([r['refresh_ms'] for r in renders if active(r)]),
            ui_errors=dashboard['errors']),
        recorded_motion=dict(estimated_fused_trajectory_length_m=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()),
            east_north_extent_m=np.ptp(xy,axis=0).tolist(),median_speed_mps=float(np.median(speed)),
            moving_pose_fraction=float(np.mean(speed>.2)),not_a_harvested_area_measurement=True))
    from replay_acceptance import check_commands, classify
    proof = out/'permitted_commands.jsonl'
    endpoints = out/'endpoint_readiness.json'
    result['scenario'] = classify(expectation, checks, check_commands(rows(proof) if proof.exists() else []),
        plans, states, run['counts'].get('can_motion_frames', 0),
        endpoints.exists() and read(endpoints).get('ready') is True)
    result['all_workflow_active_pass'] = result['scenario']['uninterrupted_full_workflow']
    (out/'acceptance.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args()
    result=audit(a.run);print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
