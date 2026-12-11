"""Examine the start and end of every Nov 18 shard for actual simultaneous fixes."""
from raw_candidates import *
import raw_candidates as raw
from concurrent.futures import as_completed
def anchors(job):
    session,files,j=job
    f=files[j];ans=[]
    try:
        with rec.readonly(f) as db:
            names={n:i for i,n in db.execute('select id,name from topics')}
            if not all(t in names for t in (rec.CAM,rec.LID,rec.GNSS)):return []
            hi=db.execute('select max(id) from messages').fetchone()[0]
            if not hi:return []
            for frac in [.12,.40,.65,.89]:
                mid=int(hi*frac)
                hit=db.execute('select data from messages where id between ? and ? and topic_id=? limit 1',(max(1,mid-240),mid+240,names[rec.GNSS])).fetchone()
                if hit and good(rec.deserialize_message(hit[0],rec.GnssNav)):
                    ans.append((session,f,j,frac))
    except sqlite3.DatabaseError:pass
    return ans
def main():
    areas={r['session']:r['area'] for r in csv.DictReader((PAPER.parent/'split/work_area_split.csv').open(encoding='utf-8-sig'))}
    loc=[r for r in csv.DictReader((PAPER.parent/'split/frame_locations.csv').open()) if r['latitude_deg']]
    raw.ORIGINS=np.stack([xyz(float(r['latitude_deg']),float(r['longitude_deg'])) for r in loc]);raw.AREAS=[areas[r['session']] for r in loc]
    items=[(s.name,fs,j) for s,fs in sessions() if s.name.startswith('20261118') for j in range(len(fs))]
    with ThreadPoolExecutor(max_workers=5) as pool:
        hits=[x for group in pool.map(anchors,items) for x in group]
        print('fixed shard probes',len(hits),[(s,j,f) for s,_,j,f in hits[:30]],flush=True)
        jobs=[('H%02d'%i,s,p,frac) for i,(s,p,j,frac) in enumerate(hits,1)]
        rows=[r for r in pool.map(raw.build,jobs) if r]
    (HERE/'catalog_H.json').write_text(json.dumps(rows,indent=1))
    sheet([(r['id'],np.array(Image.open(HERE/'candidates'/(r['id']+'.jpg'))),str(r['distance_m'])+' m') for r in rows],'raw_H')
    print('eligible',len(rows),flush=True)
if __name__=='__main__':main()
