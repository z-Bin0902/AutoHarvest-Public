"""Freeze independent work areas and nested training subsets before model fitting."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,hashlib,json,math
import numpy as np
from geo_inventory import OUT,RELEASE,source_rows

SPLIT=OUT/'split'
ROLES={'sep_area':'train','oct_west':'train','oct_east':'train','nov_south':'validation','nov_north':'heldout'}
def area(s):
    if s.startswith('202609'):return 'sep_area'
    if s.startswith('20261004'):return 'oct_west'
    if s.startswith(('20261007','20261008')):return 'oct_east'
    if s.startswith(('20261117','20261111T022050Z')):return 'nov_north'
    if s.startswith(('20261111','20261112')):return 'nov_south'
    raise ValueError(s)
def write(path,value):
    tmp=path.with_suffix('.working')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def spaced(rows,k):
    rows=sorted(rows,key=lambda r:(r['session'],r['camera_stamp_ns'],r['sample_id']))
    return [rows[i] for i in np.linspace(0,len(rows)-1,k).round().astype(int)]
def stats(rows):
    return dict(frames=len(rows),semantic_usable=sum(r['labeled_pixels']>0 for r in rows),
                history_verified=sum(r['reliable_tracks']>0 for r in rows),
                positive_any=sum(any(r['boundary_positive_pixels']) for r in rows),
                positive_by_type=[sum(r['boundary_positive_pixels'][i]>0 for r in rows) for i in range(3)],
                pixels_by_type=[sum(r['boundary_positive_pixels'][i] for r in rows) for i in range(3)])
def main():
    rows=source_rows()
    loc={i['sample_id']:i for i in csv.DictReader((SPLIT/'frame_locations.csv').open())}
    sets=defaultdict(list);prior={};decisions=[]
    for r in rows:
        sid=r['sample_id']; a=area(r['session']);sets[a].append(r)
        d=loc[sid];role=ROLES[a]
        assert prior.setdefault(r['family'],role)==role
        decisions.append(dict(sample_id=sid,session=r['session'],time_ns=r['camera_stamp_ns'],family=r['family'],area=a,role=role,
                              original_split=r['partition'],verified_gnss=bool(d['latitude_deg']),semantic_usable=r['labeled_pixels']>0,
                              positive_cut=r['boundary_positive_pixels'][0]>0,positive_road=r['boundary_positive_pixels'][1]>0,
                              positive_blocked=r['boundary_positive_pixels'][2]>0,history_verified=r['reliable_tracks']>0))
    assert len(rows)==len(loc)==len({r['sample_id'] for r in rows})
    assert len({(r['session'],r['camera_stamp_ns']) for r in rows})==len(rows)
    assert sum(not i['verified_gnss'] for i in decisions)==1
    pts={}
    for a,rr in sets.items():
        coord=np.deg2rad([[float(loc[r['sample_id']]['latitude_deg']),float(loc[r['sample_id']]['longitude_deg'])] for r in rr if loc[r['sample_id']]['latitude_deg']])
        lat,lon=coord.T
        pts[a]=6371008.8*np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))
    nearest={}
    for i,a in enumerate(ROLES):
        for b in list(ROLES)[i+1:]:
            chord=float(np.linalg.norm(pts[a][:,None,:]-pts[b][None,:,:],axis=2).min())
            metres=2*6371008.8*math.asin(chord/(2*6371008.8))
            nearest[a+' / '+b]=round(metres,1)
            if ROLES[a]!=ROLES[b]:assert metres>120
    train={a:[r for r in rs if r['labeled_pixels']>0] for a,rs in sets.items() if ROLES[a]=='train'}
    east,west,sept=train['oct_east'],train['oct_west'],train['sep_area']
    base=spaced(east,400); ids={r['sample_id'] for r in base}
    more=spaced([r for r in east if r['sample_id'] not in ids],len(west))
    levels={'east_400':base,'east_more_same':base+more,'east_plus_west':base+west,'all_october':east+west,'all_train':east+west+sept}
    assert len(levels['east_more_same'])==len(levels['east_plus_west'])
    splitpath=SPLIT/'work_area_split.csv'
    with splitpath.open('w',encoding='utf-8-sig',newline='') as out:
        cw=csv.DictWriter(out,fieldnames=list(decisions[0]));cw.writeheader();cw.writerows(decisions)
    meta=dict(grouping='Whole recording sessions linked by overlapping or nearby recorded GNSS tracks. Work areas, not surveyed parcels.',
              location_source='Nearest fixed GNSS with fixed heading within 100 ms of camera timestamp. One missing fix inherits its entire reserved session.',
              boundary_order=['cut','road','blocked'],previous_exposure='November south includes the historical 80-image training collection. Each new experiment initializes only from the public ADE20K checkpoint. November north is excluded from fitting and selection.',
              survey='One CGCS2000 ring from bianjie.dat; projection confirmed, vehicle-to-survey alignment unconfirmed. No labelled antenna fix was inside the supplied ring. Parcel IDs unavailable.',
              original_release_index_sha256=hashlib.sha256((RELEASE/'samples.jsonl').read_bytes()).hexdigest(),
              split_csv_sha256=hashlib.sha256(splitpath.read_bytes()).hexdigest(),
              area_stats={a:{'role':ROLES[a],**stats(rs),'sessions':sorted({r['session'] for r in rs})} for a,rs in sets.items()},
              pairwise_min_gnss_distance_m=nearest,
              levels={k:stats(v) for k,v in levels.items()})
    write(SPLIT/'split_audit.json',meta)
    write(SPLIT/'cohorts.json',{'train_levels':{k:[r['sample_id'] for r in v] for k,v in levels.items()},
                                  'validation':[r['sample_id'] for r in sets['nov_south']],
                                  'heldout':[r['sample_id'] for r in sets['nov_north']]})
    print({a:(ROLES[a],stats(rs)) for a,rs in sets.items()},flush=True)
if __name__=='__main__':main()
