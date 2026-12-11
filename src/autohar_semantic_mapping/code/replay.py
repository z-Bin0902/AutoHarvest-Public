"""Replay frozen validation observations through the same incremental map core."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
import numpy as np
from semantic_core import PersistentSemanticMap, FusionConfig, UNKNOWN, CONFLICT, SCHEMA
from cache_adapter import *

ROOT = Path(__file__).resolve().parents[1]


def load_npz(path):
    with np.load(path, allow_pickle=False) as z: return {k:z[k] for k in z.files}


def verify_inputs(cfg):
    for path, value in cfg['inputs'].items():
        if sha256(path) != value['sha256']: raise ValueError('Input changed: '+path)


def export_ply(path, a):
    # Portable label/probability output; no collision-cost or work-completion inference.
    colors=np.array([[46,160,67],[55,126,184],[230,174,45],[220,60,70],[115,125,139]],np.uint8)
    fields=[('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1'),
            ('semantic','<u2'),('confidence','<f4'),('flags','<u2'),('observation_count','<u4'),
            ('first_observed_s','<f8'),('last_observed_s','<f8')]+[(f'p{i}','<f4') for i in range(4)]
    data=np.zeros(len(a['semantic']),dtype=fields)
    for i,name in enumerate(['x','y','z']):data[name]=a['xyzi'][:,i]
    c=colors[np.where(a['semantic']==UNKNOWN,4,a['semantic'])]
    for i,name in enumerate(['red','green','blue']):data[name]=c[:,i]
    for name in ['semantic','confidence','flags','observation_count','first_observed_s','last_observed_s']:data[name]=a[name]
    for i in range(4):data['p'+str(i)]=a['probability'][:,i]
    types={'f4':'float','f8':'double','u1':'uchar','u2':'ushort','u4':'uint'}
    header='ply\nformat binary_little_endian 1.0\ncomment '+SCHEMA+'; semantic=last valid class; flags required\n'
    header+=f'element vertex {len(data)}\n'
    for name,dtype in fields:
        d=np.dtype(dtype);header+=f'property {types[d.kind+str(d.itemsize)]} {name}\n'
    with path.open('wb') as f:f.write((header+'end_header\n').encode());f.write(data.tobytes())


def legacy_events(path):
    result={}
    with Path(path).open() as f:
        for line in f:
            e=json.loads(line)
            result.setdefault(e['frame_key'],{})[tuple(e['voxel_key'])]=e['probability']
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='replay_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    parser.add_argument('--no-resume-probe',action='store_true',help='Continuous replay for checkpoint equivalence verification')
    args=parser.parse_args()
    if Path(args.output).name != args.output:raise ValueError('Output must be a new results directory name')
    if not sys.dont_write_bytecode or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('Run with -B, PYTHONDONTWRITEBYTECODE=1 and CUDA_VISIBLE_DEVICES empty')
    cfg=read_json(ROOT/'config/run.json')
    verify_inputs(cfg)
    out=ROOT/'results'/args.output;out.mkdir(exist_ok=False)
    started=time.perf_counter()
    report=dict(schema=SCHEMA, status='RUNNING', segments=[], source_scope=cfg['input_scope'],
                frozen_config_sha256=sha256(ROOT/'config/run.json'), model_bindings=cfg['models'],
                inference_run=False, GPU_used=False, original_bags_opened=0, test_samples_opened=0,
                annotation_payloads_opened=0, geometry_recomputed=False, runtime='Jetson Linux ARM CPU',
                timing_scope='Cached observation decoding, validation, semantic fusion and exports; excludes network and pose estimation',
                online_throughput_measured=False, independent_3d_accuracy_measured=False)
    report['runtime_code_sha256']={p.name:sha256(p) for p in sorted((ROOT/'code').glob('*.py'))}
    report['arguments']=vars(args)
    for seg in cfg['segments']:
        sdir=out/seg['name'];sdir.mkdir()
        summaries={}
        for model,binding in cfg['models'].items():
            mdir=sdir/model; (mdir/'snapshots').mkdir(parents=True)
            core=PersistentSemanticMap(FusionConfig(**cfg['fusion']), model_id=binding['model_id'],
                                       frame_id=seg['frame_id'],origin=seg['origin'],
                                       session=seg['frames'][0]['association']['source_session'])
            old_events=legacy_events(seg['legacy'][model]['events'])
            timeline=[]; update_times=[]; geometry_checks=[]; all_changes=[]; max_probability_difference=0.
            eventlog=(mdir/'events.jsonl').open('w')
            resumed_at=None
            for i,frame in enumerate(seg['frames']):
                load_start=time.perf_counter();a=load_npz(frame['cache'])
                with np.load(frame['predictions'][model],allow_pickle=False) as p:
                    shape=tuple(map(int,p['original_shape']));roi=int(p['roi_bottom'])
                    labels=p['semantic']
                    if roi!=frame['roi_bottom'] or labels.shape!=shape:raise ValueError('Output restoration/ROI mismatch')
                    if roi<shape[0] and not np.all(labels[roi:]==UNKNOWN):raise ValueError('ROI exterior is not unknown')
                    ids=a['map_ids'];uv=a['pixel'][ids]
                    if not np.array_equal(labels[uv[:,1],uv[:,0]],a[model+'_semantic'][ids]):
                        raise ValueError('Cached point labels differ from restored image prediction')
                obs=cached_observation(frame,seg,model,binding['model_id'],frame['cache'],a,image_shape=shape)
                load_s=time.perf_counter()-load_start
                t0=time.perf_counter();result=core.observe(obs);update_s=time.perf_counter()-t0
                update_times.append(update_s)
                if not result['accepted']:raise RuntimeError('Validation frame unexpectedly rejected: '+str(result))
                expected=old_events[obs.packet_id]
                if len(expected)!=len(result['updates']):raise ValueError('Aggregation changed voxel coverage')
                for update in result['updates']:
                    diff=float(np.max(np.abs(np.asarray(update['probability'])-expected[tuple(update['voxel_key'])])))
                    max_probability_difference=max(max_probability_difference,diff)
                    if diff>1e-7:raise ValueError('Per-frame aggregation changed')
                    eventlog.write(json.dumps(dict(timestamp_ns=obs.timestamp_ns,**update),separators=(',',':'))+'\n')
                all_changes.extend(result['changes'])
                template=load_npz(seg['legacy'][model]['snapshots'][i])
                core.note_geometry_clear(template['voxel_key'][(template['flags']&8)!=0])
                arrays=export_arrays(core,template,obs.timestamp_ns,seg['start_ns'])
                if not set(core.records).issubset(set(map(tuple,template['voxel_key']))):
                    raise ValueError('Semantic support escaped original geometry')
                np.savez_compressed(mdir/'snapshots'/f'{i:03d}.npz',**arrays)
                geometry_checks.append(dict(sample_id=frame['sample_id'],
                    identical_geometry=bool(np.array_equal(arrays['xyzi'],template['xyzi'])),
                    world_coordinates_reused_without_transform=True,output_restore_and_roi_verified=True,
                    selected_points=len(obs.xyz), source_points=len(a['world_xyzi']),
                    selected_outside_valid_roi=0, pair_delta_ms=abs(obs.timestamp_ns-obs.source['lidar_stamp_ns'])/1e6))
                timeline.append(dict(index=i,sample_id=frame['sample_id'],timestamp_ns=obs.timestamp_ns,
                                     source_offset_s=(obs.timestamp_ns-seg['start_ns'])/1e9,
                                     decode_and_contract_check_s=load_s,semantic_update_s=update_s,
                                     voxel_events=len(result['updates']),class_switches=len(result['changes']),**counts(arrays)))
                if i==len(seg['frames'])//2 and not args.no_resume_probe:
                    # Exercise actual disk resume within each real-data replay.
                    core.save(mdir/'checkpoint.json')
                    core=PersistentSemanticMap.load(mdir/'checkpoint.json',config=core.config,binding=core.binding)
                    resumed_at=i
            eventlog.close()
            now=seg['frames'][-1]['association']['camera_stamp_ns']
            final_template=load_npz(seg['legacy'][model]['history'])
            final=export_arrays(core,final_template,now,seg['start_ns'])
            paused=export_arrays(core,final_template,now+31*10**9,seg['start_ns'])
            for k in ['semantic','probability','confidence','observation_count','last_valid_ns']:
                if not np.array_equal(final[k],paused[k]):raise AssertionError('No-observation probe changed stable state')
            np.savez_compressed(mdir/'map.npz',**final)
            np.savez_compressed(mdir/'no_observation_plus31s.npz',**paused)
            export_ply(mdir/'map.ply',final)
            core.save(mdir/'checkpoint.json')
            write_json(mdir/'class_changes.json',all_changes)
            write_json(mdir/'geometry_checks.json',geometry_checks)
            write_json(mdir/'timeline.json',timeline)
            legacy=load_npz(seg['legacy'][model]['history'])
            aged_old=load_npz(seg['legacy'][model]['expired_plus31s'])
            stable_keys=['semantic','probability','confidence','observation_count','last_valid_ns']
            summary=dict(model=model,model_id=binding['model_id'],input_frames=len(seg['frames']),
                         stats=core.stats,reasons=core.reasons, final=counts(final), no_observation_plus31s=counts(paused),
                         old_known_at_end=int((legacy['semantic']!=UNKNOWN).sum()),
                         old_known_after_no_observation31s=int((aged_old['semantic']!=UNKNOWN).sum()),
                         changed_stored_classes_vs_old=int((final['semantic']!=legacy['semantic']).sum()),
                         identical_geometry=True, per_frame_aggregation_max_abs_difference=max_probability_difference,
                         checkpoint_resume_exercised_after_frame=resumed_at, normalized_array_sha256=array_digest(final),
                         no_observation_state_sha256=array_digest(paused,stable_keys),
                         end_stable_state_sha256=array_digest(final,stable_keys),
                         semantic_update_p50_ms=float(np.percentile(update_times,50)*1000),
                         semantic_update_p95_ms=float(np.percentile(update_times,95)*1000),
                         semantic_update_total_s=float(sum(update_times)),
                         raw_input_points=sum(g['source_points'] for g in geometry_checks),
                         selected_semantic_points=sum(g['selected_points'] for g in geometry_checks),
                         switch_count=len(all_changes),
                         switches_are_prediction_changes_not_confirmed_harvest=True)
            write_json(mdir/'summary.json',summary);summaries[model]=summary
            print(json.dumps(dict(segment=seg['name'],model=model,known=sum(summary['final']['stored_class_voxels']),
                                  switches=len(all_changes),p95_ms=summary['semantic_update_p95_ms'])),flush=True)
        aa=[load_npz(sdir/model/'map.npz') for model in cfg['models']]
        assert np.array_equal(aa[0]['xyzi'],aa[1]['xyzi'])
        both=aa[0]['semantic_usable']&aa[1]['semantic_usable']
        report['segments'].append(dict(name=seg['name'],origin=seg['origin'],frame_id=seg['frame_id'],
             source_session=seg['frames'][0]['association']['source_session'],roi_bottom=seg['frames'][0]['roi_bottom'],
             duration_s=(seg['end_ns']-seg['start_ns'])/1e9,input_frames=len(seg['frames']),
             models=summaries,both_usable_voxels=int(both.sum()),
             model_disagreements_on_both_usable=int((aa[0]['semantic'][both]!=aa[1]['semantic'][both]).sum()),
             model_disagreement_is_not_accuracy=True))
    verify_inputs(cfg)
    if any(sha256(ROOT/'code'/name)!=digest for name,digest in report['runtime_code_sha256'].items()):
        raise RuntimeError('Code changed while replay was running')
    report.update(status='COMPLETE',input_hashes_unchanged=True,wall_s=time.perf_counter()-started,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  physical_frames=sum(len(s['frames']) for s in cfg['segments']),
                  model_frame_evaluations=sum(len(s['frames']) for s in cfg['segments'])*len(cfg['models']))
    write_json(out/'run_manifest.json',report)
    write_json(out/'config_snapshot.json',cfg)
    print(json.dumps(dict(output=str(out),wall_s=report['wall_s'],peak_rss_mib=report['peak_rss_mib'])))


if __name__=='__main__':main()
