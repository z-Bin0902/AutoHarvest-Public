"""Measured stream cadence and source-to-output latency; no playback FPS substitution."""
from bindings import *
import numpy as np

def lines(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]

def distribution(values):
    a=np.asarray(values,float)
    return dict(n=len(a),p50=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(np.max(a))) if len(a) else None

def cadence(rows,key):
    if len(rows)<2:return None
    t=np.asarray([r[key] for r in rows],np.int64)
    return dict(frames=len(rows),elapsed_s=float((t[-1]-t[0])/1e9),fps=float((len(t)-1)*1e9/(t[-1]-t[0])),
                interval_ms=distribution(np.diff(t)/1e6))

def main():
    cfg=read(ROOT/'config/run.json');which=read(ROOT/'results/latest_trials.json')
    summaries=[]
    for name in which['trials']:
        out=ROOT/'results'/name;trial=read(out/'trial.json');assert trial['completed']
        source=lines(out/'playback.jsonl');send={r['stamp_ns']:r['send_mono_ns'] for r in source if r['kind']=='image'}
        a=lines(out/'segmentation.jsonl');duration=trial['duration_s']
        def stable(r):return cfg['start_ns']+5e9<=r['source_stamp_ns']<=cfg['start_ns']+(duration-1)*1e9
        steady=[r for r in a if stable(r)]
        row=dict(name=name,mode=trial['mode'],duration_s=duration,
            segmentation=read(out/'segmentation_summary.json'),source=read(out/'playback_summary.json'),
            output_cadence_all=cadence(a,'published_mono_ns'),output_cadence_steady=cadence(steady,'published_mono_ns'),
            inference_and_restore_ms=distribution([r['inference_ms'] for r in steady]),
            image_publish_to_segmentation_ms=distribution([(r['published_mono_ns']-send[r['source_stamp_ns']])/1e6 for r in steady]),
            source_schedule_lateness_ms=distribution([(r['send_mono_ns']-r['target_mono_ns'])/1e6 for r in source]),
            steady_window='source +5 seconds through end -1 second; startup/load excluded')
        resources=read(out/'resource_samples.json')
        row['max_sampled_process_rss_sum_mib']=max(sum(p['rss_kib'] for p in r['processes']) for r in resources)/1024
        if trial['mode']=='new_map':
            m=lines(out/'mapping.jsonl');accepted=[r for r in m if r['accepted']];st=[r for r in accepted if stable(r)]
            row.update(mapping=read(out/'mapping_summary.json'),navigation=read(out/'navigation_summary.json'),
                map_update_cadence_all=cadence(accepted,'complete_mono_ns'),map_update_cadence_steady=cadence(st,'complete_mono_ns'),
                image_publish_to_map_ms=distribution([(r['complete_mono_ns']-send[r['source_stamp_ns']])/1e6 for r in st]),
                map_stages={k:distribution([r[k] for r in st]) for k in ['geometry_and_pose_ms','semantic_fusion_ms','geometry_insert_publish_ms','map_worker_ms']})
        summaries.append(row)
    result=dict(trials=summaries,model=cfg['model_id'],source_session=cfg['session'],component='G03',
        start_ns=str(cfg['start_ns']),end_ns=str(cfg['end_ns']),roi_bottom=1240,default_unchanged=True,
        measurement='Jetson native ROS raw recorded-data replay at 1x; CUDA FP32; no sensor drivers or vehicle actions',
        independent_map_accuracy_measured=False,live_sensor_collection_tested=False,
        map_snapshot_publish_period_s=2.,predictor_contract=read(ROOT/'evidence/predictor_contract.json'))
    write(ROOT/'results/measurements.json',result)
    for r in summaries:print(r['mode'],r['output_cadence_steady'],r.get('map_update_cadence_steady'))

if __name__=='__main__':main()
