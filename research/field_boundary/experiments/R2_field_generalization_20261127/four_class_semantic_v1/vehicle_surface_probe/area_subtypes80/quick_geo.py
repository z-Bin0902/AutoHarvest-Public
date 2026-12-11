"""Screen recording geography from small reads in original bag shards."""
from survey import *
from concurrent.futures import as_completed

def quick(session,files):
    out=[]
    for frac in (.1,.5,.9):
        j=min(int(frac*len(files)),len(files)-1)
        try:
            with rec.readonly(files[j]) as db:
                topics=dict((n,i) for i,n in db.execute('select id,name from topics'))
                if not all(k in topics for k in (rec.CAM,rec.LID,rec.GNSS)):continue
                hi=db.execute('select max(id) from messages').fetchone()[0]
                if not hi:continue
                center=int(hi*.5)
                found=db.execute('select id,timestamp,data from messages where id between ? and ? and topic_id=? limit 1',(max(1,center-300),center+300,topics[rec.GNSS])).fetchone()
                if not found:continue
                i,t,blob=found;m=rec.deserialize_message(blob,rec.GnssNav)
                if not good(m):continue
                out.append(dict(db=str(files[j]),id=i,receipt_ns=t,lat=float(m.latitude_deg),lon=float(m.longitude_deg),stamp_ns=rec.stamp(m)))
        except (sqlite3.DatabaseError,ValueError,RuntimeError):continue
    return session.name,out
def main():
    areas={r['session']:r['area'] for r in csv.DictReader((PAPER.parent/'split/work_area_split.csv').open(encoding='utf-8-sig'))}
    loc=[r for r in csv.DictReader((PAPER.parent/'split/frame_locations.csv').open()) if r['latitude_deg']]
    origins=np.stack([xyz(float(r['latitude_deg']),float(r['longitude_deg'])) for r in loc])
    with ThreadPoolExecutor(max_workers=4) as pool, (HERE/'geo_screen.jsonl').open('w',buffering=1) as f:
        jobs=[pool.submit(quick,s,files) for s,files in sessions() if files and s.name not in areas]
        for fut in as_completed(jobs):
            s,fixes=fut.result()
            for v in fixes:
                dist=np.linalg.norm(origins-xyz(v['lat'],v['lon']),axis=1);i=dist.argmin()
                v.update(nearest=areas[loc[i]['session']],distance_m=round(float(dist[i]),1))
            f.write(json.dumps(dict(session=s,fixes=fixes))+'\n')
            if fixes: print(s,[(r['nearest'],r['distance_m']) for r in fixes],flush=True)
if __name__=='__main__':main()
