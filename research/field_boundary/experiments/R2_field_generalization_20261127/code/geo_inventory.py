"""Locate labelled camera observations from recorded antenna fixes, retaining raw session identity."""
import csv
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

OUT = Path(__file__).resolve().parents[1]
DATA = OUT.parents[3]
RELEASE = DATA/'field_boundary_fusion_R2_20261127'

def source_rows():
    return [json.loads(line) for line in (RELEASE/'samples.jsonl').open()]

def fix(rec):
    with np.load(RELEASE/rec['path']/'navigation.npz') as nav:
        fields=nav['gnss_fields'].tolist()
        data=nav['gnss_values']
        stamps=nav['gnss_stamp_ns']
        ix={k:fields.index(k) for k in ('source_time_valid','position_type','heading_flag_raw','satellites_used','latitude_deg','longitude_deg','heading_deg')}
        good=(data[:,ix['source_time_valid']]>0)&(data[:,ix['position_type']]==4)&(data[:,ix['heading_flag_raw']]==4)&(data[:,ix['satellites_used']]>0)
        ids=np.flatnonzero(good & (abs(stamps-rec['camera_stamp_ns'])<=100_000_000))
        if len(ids):
            j=ids[np.argmin(abs(stamps[ids]-rec['camera_stamp_ns']))]
            return {k:float(data[j,ix[k]]) for k in ('latitude_deg','longitude_deg','heading_deg')} | {'gnss_delta_ms':int(stamps[j]-rec['camera_stamp_ns'])/1e6}
    return {}

def main():
    records=source_rows()
    with ThreadPoolExecutor(max_workers=6) as ex:
        fixes=list(ex.map(fix,records))
    folder=OUT/'split';folder.mkdir(exist_ok=True)
    rows=[]
    for r,g in zip(records,fixes):
        rows.append(dict(sample_id=r['sample_id'],session=r['session'],stamp_ns=r['camera_stamp_ns'],legacy_partition=r['partition'],
                         family=r['family'],batch=r['batch'],semantic_pixels=r['labeled_pixels'],
                         cut_pixels=r['boundary_positive_pixels'][0],road_pixels=r['boundary_positive_pixels'][1],blocked_pixels=r['boundary_positive_pixels'][2],**g))
    path=folder/'frame_locations.csv';tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(next(row for row in rows if 'latitude_deg' in row)));writer.writeheader();writer.writerows(rows)
    tmp.replace(path)
if __name__=='__main__':main()
