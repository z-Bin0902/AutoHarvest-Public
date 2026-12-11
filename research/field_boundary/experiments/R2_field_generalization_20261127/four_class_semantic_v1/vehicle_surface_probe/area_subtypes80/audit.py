"""Independent checks of frozen source identity, held-out geometry, masks and paired schedules."""
import csv
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
P=D.parents[1]
def rd(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def pos(lat,lon):
    a,b=np.radians([lat,lon]);return 6371008.8*np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])
def main():
    lock=rd(P/'split_lock.json');new=rd(D/'new_sensor_manifest.json');labels=rd(D/'label_manifest.json')
    areas={r['session']:r['area'] for r in csv.DictReader((P.parent/'split/work_area_split.csv').open(encoding='utf-8-sig'))}
    loc=[r for r in csv.DictReader((P.parent/'split/frame_locations.csv').open()) if r['latitude_deg']]
    old={};cams=set();clouds=set();all_rgb=set();old_sessions=set();norms=rd(D.parent/'training_normalization.json')
    for role in ('train','validation','test'):
        f=P/(role+'.jsonl');assert sha(f)==lock['manifest_sha256'][f.name]
        rows=[json.loads(l) for l in f.read_text().splitlines()]
        cc=P/'camera_history_current_lidar80/camera'/(role+'.jsonl');ref=[json.loads(l) for l in cc.read_text().splitlines()]
        caudit=rd(P/'camera_history_current_lidar80/camera_audit.json');assert sha(cc)==caudit['splits'][role]['files'][cc.name]
        assert len(rows)==len(ref)
        for r,c in zip(rows,ref):
            assert r['sample_id']==c['sample_id'];old[r['sample_id']]=role;old_sessions.add(r['session'])
            cams.add(c['current']['stamp_ns']);all_rgb.add(c['current']['rgb_sha256']);clouds.add(r['lidar_stamp_ns'])
            if r['previous_camera_stamp_ns'] is not None:cams.add(r['previous_camera_stamp_ns'])
            pv=c.get('previous')
            if isinstance(pv,dict) and pv.get('stamp_ns'):cams.add(pv['stamp_ns'])
    groups={g:[r for r in new if r['role']==g] for g in ('train_add','field_test')}
    for key in ('camera','lidar'):
        assert len({r[key]['stamp_ns'] for r in new})==len(new)
    assert not (cams & {r['camera']['stamp_ns'] for r in new}) and not (clouds & {r['lidar']['stamp_ns'] for r in new})
    assert not (all_rgb & {r['rgb_sha256'] for r in new}) and len({r['rgb_sha256'] for r in new})==len(new)
    assert {r['session'] for r in new}.isdisjoint(old_sessions)
    roles=[{r['session'] for r in rows} for rows in groups.values()];assert roles[0].isdisjoint(roles[1])
    frozen={a:np.stack([pos(float(r['latitude_deg']),float(r['longitude_deg'])) for r in loc if areas[r['session']]==a]) for a in set(areas.values())}
    gpos={g:np.stack([pos(r['lat'],r['lon']) for r in rows]) for g,rows in groups.items()}
    distances={a:float(min(np.linalg.norm(orig-v,axis=1).min() for v in gpos['field_test'])) for a,orig in frozen.items()}
    distances['supplement_train']=float(min(np.linalg.norm(gpos['train_add']-v,axis=1).min() for v in gpos['field_test']))
    new_by_session={}
    for ses in sorted({r['session'] for r in new}):
        rec=[r for r in new if r['session']==ses]; coords=np.stack([pos(r['lat'],r['lon']) for r in rec])
        t=[r['camera']['stamp_ns'] for r in rec];groups_in=set(r['role'] for r in rec); assert len(groups_in)==1
        new_by_session[ses]=dict(role=groups_in.pop(),frames=len(rec),span_s=(max(t)-min(t))/1e9,
          max_selected_location_separation_m=float(max(np.linalg.norm(coords-v,axis=1).max() for v in coords)),
          nearest_frozen_m=[min(r['distance_m'] for r in rec),max(r['distance_m'] for r in rec)],
          lidar_minus_camera_ms=[min(r['delta_ms'] for r in rec),max(r['delta_ms'] for r in rec)],
          max_abs_gnss_delta_ms=max(abs(r['gnss']['stamp_ns']-r['camera']['stamp_ns'])/1e6 for r in rec),
          motion={k:sum(r['actual_motion']==k for r in rec) for k in set(r['actual_motion'] for r in rec)})
    audit_masks={}
    for group in ('old','new','field'):
        assets=[r for r in labels['assets'] if r['group']==group]; dims=len(assets)
        for a in assets:
            p=D/'labels'/(a['id']+'.npz');assert sha(p)==a['mask_sha256']
            with np.load(p) as z:
                assert z['parent'].shape==z['subtype'].shape==(320,416)
                assert np.all(z['parent'][z['subtype']<3]==3)
        counts=np.array([r['support_by_subtype'] for r in assets]); audit_masks[group]=dict(frames=dims,
             with_measured_fine_labels=int((counts.sum(1)>0).sum()), independent_annotations='pending human review',
             support_by_subtype=counts.sum(0).tolist(),with_subtype=(counts>0).sum(0).tolist())
    survey=rd(D/'survey.json')
    summary=dict(directories_examined=len(survey),with_bag_shards=sum(r['shards']>0 for r in survey),
            candidate_sessions_with_sampled_pairs=sum(bool(r['samples']) for r in survey),
            candidate_sessions_with_fixed_sample=sum(any(x.get('qualified') for x in r['samples']) for r in survey),
            scope='5 temporal probes/session where possible; Nov18 supplemented by 4 probes per shard. Accessible mounted project and acquisition roots.',
            disposition={'released_sources':'1863 eligible frozen camera families. 215 image-only examples lack paired lidar. VOC, ToDesk and exported label revisions are covered by the R2 release census.',
             'August':'Aug29 inspected paired frame shows an indoor equipment test.',
             'October12':'prior candidate set contains repeated stationary view of cut stubble.',
             'November10_to_17':'several differently named recordings have synchronized fixes very close to the historical Nov split; no train addition.',
             'November18':'06:04 session sample within 45 m of a frozen position. Nov18 07:58 first shards include fixed GNSS; later candidate frames without a simultaneous fix not used.'})
    solar=dict(source_survey=summary,sessions=new_by_session,field_minimum_distance_m=distances,
               old_current_or_previous_new_current_timestamp_overlap=0,old_new_lidar_timestamp_overlap=0,old_current_new_rgb_hash_overlap=0,
               duplicate_new_rgb=0,session_overlap_across_roles=0,original_train_counts=norms['class_counts'],masks=audit_masks,
               old_assisted_frames_with_no_subtype_returns=[r['review_id'] for r in labels['assets'] if r['group']=='old' and not sum(r['support_by_subtype'])],
               class_totals=labels['summary'],plan_sha256=sha(D/'split_plan.json'))
    (D/'area_audit.json').write_text(json.dumps(solar,ensure_ascii=False,indent=2))
    print(distances,audit_masks,flush=True)
if __name__=='__main__':main()
