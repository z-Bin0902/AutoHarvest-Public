"""Measure output cadence separately from source coverage, startup and drain."""
from bindings import *
import argparse,csv
import numpy as np

def percentile(values):
    a=np.asarray(values,float)
    return dict(p50=float(np.percentile(a,50)),p95=float(np.percentile(a,95)),maximum=float(a.max())) if len(a) else None
def cadence(rows,key):
    t=np.array([r[key] for r in rows],np.int64)
    return dict(count=len(t),wall_span_s=float((t[-1]-t[0])/1e9),hz=float((len(t)-1)*1e9/(t[-1]-t[0])),
        interval_ms=percentile(np.diff(t)/1e6)) if len(t)>1 else dict(count=len(t))
def measure(out):
    out=Path(out);cfg=read(out/'replay_config.json')
    seg=[json.loads(l) for l in (out/'segmentation.jsonl').read_text().splitlines()]
    maps=[json.loads(l) for l in (out/'mapping.jsonl').read_text().splitlines()];accepted=[r for r in maps if r['accepted']]
    with (out/'source_messages.csv').open() as f:src=list(csv.DictReader(f))
    source={(r['kind'],int(r['stamp_ns'])):r for r in src}
    wall0=min(int(r['send_mono_ns']) for r in src);record0=min(int(r['record_ns']) for r in src)
    image=[r for r in src if r['kind']=='image'];first=min(int(r['send_mono_ns']) for r in image);last=max(int(r['send_mono_ns']) for r in image)
    def live(rows,key):return [r for r in rows if first+2e9<=r[key]<=last-2e9]
    events=[json.loads(l) for l in (out/'navigation/navigation_events.jsonl').read_text().splitlines()]
    gnss=[r for r in events if r['event']=='gnss_position_velocity'];heading=[r for r in events if r['event']=='gnss_heading']
    navtiming=read(out/'navigation_timing.json') if (out/'navigation_timing.json').exists() else []
    metrics=dict(output=str(out),scope=dict(full_session=read(out/'replay_result.json')['full_bag_reached_end'],
        requested_duration_s=cfg['source_duration_limit_s'],requested_offset_s=cfg['source_start_offset_s'],
        first_image_ns=min(int(r['stamp_ns']) for r in image),last_image_ns=max(int(r['stamp_ns']) for r in image)),
        segmentation=cadence(seg,'published_mono_ns'),mapping=cadence(accepted,'complete_mono_ns'),
        steady_segmentation=cadence(live(seg,'published_mono_ns'),'published_mono_ns'),
        steady_mapping=cadence(live(accepted,'complete_mono_ns'),'complete_mono_ns'),
        steady_definition='Output wall times inside source image publication window, excluding first/last 2 seconds; startup and drain excluded',
        segmentation_stage_ms={k:percentile([r[k] for r in seg]) for k in ['decode_ms','preprocess_ms','engine_and_transfer_ms','predictor_ms','worker_ms','receive_to_publish_ms']},
        mapping_stage_ms={k:percentile([r[k] for r in accepted]) for k in ['geometry_and_pose_ms','semantic_geometry_fusion_ms','delta_publish_ms','map_worker_ms','probability_receive_to_map_ms']},
        image_publish_to_map_ms=percentile([(r['complete_mono_ns']-int(source[('image',r['source_stamp_ns'])]['send_mono_ns']))/1e6 for r in accepted]),
        image_publish_to_seg_ms=percentile([(r['published_mono_ns']-int(source[('image',r['source_stamp_ns'])]['send_mono_ns']))/1e6 for r in seg]),
        navigation_receive_delay_ms=percentile([(r['received_mono_ns']-int(source[('gnss',r['stamp_ns'])]['send_mono_ns']))/1e6 for r in navtiming]),
        navigation_internal_delay_ms=percentile([(r['processed_mono_ns']-r['received_mono_ns'])/1e6 for r in navtiming]),
        gnss_std_median=np.median([r['quality']['std'] for r in gnss],axis=0).tolist(),
        heading_innovation_abs_deg=percentile([abs(r['residual_deg']) for r in heading]),
        position_innovation_norm_m=percentile([np.linalg.norm(np.array(r['measurement'][:3])-r['predicted'][:3]) for r in gnss]),
        no_independent_3d_accuracy_claim=True)
    window_s=(last-first)/1e9-4
    for name,rows,key in [('steady_segmentation',seg,'published_mono_ns'),('steady_mapping',accepted,'complete_mono_ns')]:
        metrics[name]['observation_window_s']=window_s
        metrics[name]['hz']=len(live(rows,key))/window_s
        metrics[name]['hz_denominator']='full fixed observation window, including stalls'
    metrics['source_topics']={}
    for kind in ['image','cloud','imu','gnss']:
        r=[v for v in src if v['kind']==kind]
        for v in r:
            for key in ['stamp_ns','record_ns','send_mono_ns']:v[key]=int(v[key])
        metrics['source_topics'][kind]=dict(count=len(r),header_intervals_ms=percentile(np.diff([v['stamp_ns'] for v in r])/1e6),
            record_intervals_ms=percentile(np.diff([v['record_ns'] for v in r])/1e6),
            publication_intervals_ms=percentile(np.diff([v['send_mono_ns'] for v in r])/1e6),
            recorder_header_delay_ms=percentile([(v['record_ns']-v['stamp_ns'])/1e6 for v in r]))
    with (out/'navigation/trajectory.csv').open() as f:trajectory=list(csv.DictReader(f))
    t=np.array([int(r['stamp_ns']) for r in trajectory],np.int64)
    t=t[(t>=metrics['scope']['first_image_ns'])&(t<=metrics['scope']['last_image_ns'])]
    metrics['pose_sample_hz_source_time']=(len(t)-1)*1e9/(int(t[-1])-int(t[0])) if len(t)>1 else None
    write(out/'metrics.json',metrics);return metrics
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output');a=p.parse_args();print(json.dumps(measure(a.output),indent=2))
