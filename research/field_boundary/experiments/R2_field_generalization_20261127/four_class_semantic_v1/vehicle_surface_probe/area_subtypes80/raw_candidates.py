"""Export temporally spaced, range-checked original camera frames, before reading any prediction."""
from survey import *
from old_sheets import sheet
from PIL import Image
import cv2

CHOICES={
 '20260902T075156Z_field_all_unlimited':('S',32),
 '20261011T011019Z_field_all_unlimited':('M',32),
 '20261011T050744Z_field_all_unlimited':('N',18),
 '20261013T010131Z_field_all_unlimited':('T',18),
 '20261012T061949Z_field_all_unlimited':('F',3),
 '20260829T082504Z_field_all_unlimited':('U',3),
}
def build(job):
    sid,session,path,offset=job
    with rec.readonly(path) as db:
        topics={n:i for i,n in db.execute('select id,name from topics')}
        hi=db.execute('select max(id) from messages').fetchone()[0]
        center=max(2,round(hi*offset))
        rows=db.execute('select id,timestamp from messages where id between ? and ? and topic_id=?',(max(1,center-110),center+110,topics[rec.CAM])).fetchall()
        if not rows:return None
        i,t=min(rows,key=lambda it:abs(it[0]-center))
        raw=db.execute('select data from messages where id=?',(i,)).fetchone()[0]
        msg=rec.deserialize_message(raw,rec.RosImage);cam=dict(db=str(path),id=i,receipt_ns=t,stamp_ns=rec.stamp(msg),cdr_sha256=rec.sha(raw))
        rgb=rec.decode_rgb(msg)
        if rgb.shape!=(1240,1624,3):return None
        ls=refs(db,path,topics[rec.LID],t,750_000_000)
        if not ls:return None
        lidar=min(ls,key=lambda x:abs(x['stamp_ns']-cam['stamp_ns'])); dt=(lidar['stamp_ns']-cam['stamp_ns'])/1e6
        if abs(dt)>60:return None
        fs=refs(db,path,topics[rec.GNSS],t,1200_000_000)
        if not fs:return None
        fix=min(fs,key=lambda x:abs(x['stamp_ns']-cam['stamp_ns']))
        gn,_=rec.fetch(fix,rec.GnssNav,rec.GNSS)
        if not good(gn) or abs(fix['stamp_ns']-cam['stamp_ns'])>100_000_000:return None
        lat,lon=float(gn.latitude_deg),float(gn.longitude_deg)
        dist=np.linalg.norm(ORIGINS-xyz(lat,lon),axis=1);ix=dist.argmin()
        r=dict(id=sid,session=session,camera=cam,lidar=lidar,gnss=fix,delta_ms=dt,
               lat=lat,lon=lon,nearest=AREAS[ix],distance_m=round(float(dist[ix]),1),
               rgb_sha256=rec.sha(np.ascontiguousarray(rgb)))
        out=HERE/'candidates';out.mkdir(exist_ok=True)
        dst=out/(sid+'.jpg')
        Image.fromarray(rgb).resize((812,620),Image.Resampling.LANCZOS).save(dst,quality=94)
        return r
def main():
    global ORIGINS,AREAS
    areas={r['session']:r['area'] for r in csv.DictReader((PAPER.parent/'split/work_area_split.csv').open(encoding='utf-8-sig'))}
    loc=[r for r in csv.DictReader((PAPER.parent/'split/frame_locations.csv').open()) if r['latitude_deg']]
    ORIGINS=np.stack([xyz(float(r['latitude_deg']),float(r['longitude_deg'])) for r in loc]);AREAS=[areas[r['session']] for r in loc]
    sets={s.name:f for s,f in sessions() if s.name in CHOICES}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for s,(prefix,n) in CHOICES.items():
            files=sets[s];jobs=[]
            for k,f in enumerate(np.linspace(.02,.98,n),1):
                pos=f*len(files);j=int(pos)
                jobs.append((prefix+'%02d'%k,s,files[j],max(.05,min(.95,pos-j))))
            rows=[x for x in pool.map(build,jobs) if x]
            out=HERE/('catalog_'+prefix+'.json');out.write_text(json.dumps(rows,indent=1))
            sheet([(r['id'],np.array(Image.open(HERE/'candidates'/(r['id']+'.jpg'))),str(r['distance_m'])+' m') for r in rows],'raw_'+prefix)
            print(s,len(rows),flush=True)
if __name__=='__main__':main()
