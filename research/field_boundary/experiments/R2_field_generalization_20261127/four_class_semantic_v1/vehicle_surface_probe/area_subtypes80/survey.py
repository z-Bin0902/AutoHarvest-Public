"""Sample synchronized original sensor messages and GNSS throughout native recording roots."""
import csv
import json
import sqlite3
import struct
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
DATA = next(p for p in HERE.parents if (p/'field_boundary_fusion_R2_20261127').is_dir())
RELEASE = DATA/'field_boundary_fusion_R2_20261127'
sys.path.insert(0,str(RELEASE/'tools'))
import recordings as rec

ROOTS = [Path('/data/Lidar_Camera_Data'), Path('/media/router/Store/Lidar_Camera_Data'),
         Path('/media/router/recording2/Lidar_Camera_Data'), DATA/'ws_AutoHar_v2.0/data_o/sync_capture',
         DATA/'field_record_1110_1235']
def xyz(lat,lon):
    a,b = np.deg2rad([lat,lon])
    return 6371008.8*np.array([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)])
def good(m):
    return m.source_time_valid and m.position_type==4 and m.heading_flag_raw==4 and m.satellites_used>0
def refs(db, path, topic, center, radius):
    sql='select id,timestamp,substr(data,1,12) from messages where timestamp between ? and ? and topic_id=?'
    return [dict(db=str(path),id=i,receipt_ns=r,stamp_ns=a*10**9+b)
            for i,r,blob in db.execute(sql,(center-radius,center+radius,topic))
            for a,b in [struct.unpack_from('<iI',blob,4)]]
def observe(path, fraction):
    with rec.readonly(path) as db:
        topics={n:i for i,n in db.execute('select id,name from topics')}
        if not all(k in topics for k in (rec.CAM,rec.LID,rec.GNSS)): return None
        lo=db.execute('select timestamp from messages order by id limit 1').fetchone()
        hi=db.execute('select timestamp from messages order by id desc limit 1').fetchone()
        if not lo or not hi: return None
        t=int(lo[0]+(hi[0]-lo[0])*fraction)
        cams=refs(db,path,topics[rec.CAM],t,800_000_000)
        if not cams: return None
        cam=min(cams,key=lambda r:abs(r['receipt_ns']-t))
        clouds=refs(db,path,topics[rec.LID],cam['receipt_ns'],1_000_000_000)
        if not clouds: return None
        lid=min(clouds,key=lambda r:abs(r['stamp_ns']-cam['stamp_ns']))
        dt=(lid['stamp_ns']-cam['stamp_ns'])/1e6
        row=dict(camera=cam,lidar=lid,delta_ms=dt)
        fixes=refs(db,path,topics[rec.GNSS],cam['receipt_ns'],2_000_000_000)
        if not fixes: return row
        near=min(fixes,key=lambda r:abs(r['stamp_ns']-cam['stamp_ns']))
        m,_=rec.fetch(near,rec.GnssNav,rec.GNSS)
        row.update(latitude=float(m.latitude_deg),longitude=float(m.longitude_deg),
                   fix_type=int(m.position_type),heading_status=int(m.heading_flag_raw),
                   gnss_delta_ms=(near['stamp_ns']-cam['stamp_ns'])/1e6,gnss=near)
        row['qualified']=bool(good(m) and abs(row['gnss_delta_ms'])<=100 and abs(dt)<=60)
        return row
def sessions():
    for root in ROOTS:
        bags = [root] if root.name=='field_record_1110_1235' else sorted(root.glob('20*'))
        for session in bags:
            if not session.is_dir(): continue
            bag=session/'rosbag2' if (session/'rosbag2').is_dir() else session
            files=sorted(bag.glob('*.db3'),key=lambda f:int(f.stem.rsplit('_',1)[-1]))
            yield session,files
def sample_job(item):
    session,files=item
    if not files: return dict(session=session.name,root=str(session.parent),shards=0,samples=[])
    samples=[];errors=[]
    for frac in [.08,.32,.55,.78,.94]:
        pos=frac*len(files); j=min(int(pos),len(files)-1)
        try:
            result=observe(files[j],min(.95,max(.05,pos-j)))
        except (sqlite3.Error,ValueError,RuntimeError,struct.error) as exc:
            errors.append(str(exc));continue
        if result: samples.append(result)
    return dict(session=session.name,root=str(session.parent),shards=len(files),samples=samples,errors=errors)
def main():
    loc=list(csv.DictReader((PAPER.parent/'split/frame_locations.csv').open()))
    areas={r['session']:r['area'] for r in csv.DictReader((PAPER.parent/'split/work_area_split.csv').open(encoding='utf-8-sig'))}
    known=[(xyz(float(r['latitude_deg']),float(r['longitude_deg'])),areas[r['session']]) for r in loc if r['latitude_deg']]
    origin=np.stack([k for k,a in known]); areas_known=np.array([a for k,a in known])
    records=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r in pool.map(sample_job,sessions()):
            for s in r['samples']:
                if s.get('qualified'):
                    dist=np.linalg.norm(origin-xyz(s['latitude'],s['longitude']),axis=1)
                    j=int(dist.argmin());s.update(nearest=str(areas_known[j]),nearest_m=round(float(dist[j]),1))
            records.append(r)
            if len(records)%12==0: print('sessions',len(records),flush=True)
    (HERE/'survey.json').write_text(json.dumps(records,ensure_ascii=False,indent=1))
    for r in records:
        a=[x for x in r['samples'] if x.get('qualified')]
        if a: print(r['session'],len(a),[(x['nearest'],x['nearest_m']) for x in a],flush=True)
if __name__=='__main__': main()
