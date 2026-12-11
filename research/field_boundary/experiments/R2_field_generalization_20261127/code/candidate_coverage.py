"""Sample additional route sessions in acquisition time and match actual sensor header times."""
import json
import struct
import cv2
import numpy as np
from PIL import Image,ImageDraw
from annotation_candidates import STAGE,rec,labels,provenance,jwrite,source_rows

SESSIONS={'20261012T061949Z_field_all_unlimited':18,'20261013T010131Z_field_all_unlimited':18,
          '20261110T023604Z_field_all_unlimited':12,'20261110T060335Z_harvest_10606':5,
          '20261110T061750Z_harvest_65592':5,'20261110T063725Z_harvest_143751':5,
          '20261110T065204Z_harvest_9464':8,'20261110T072357Z_harvest_153177':8,
          '20261111T021838Z_harvest_10828':5,'20261111T022050Z_harvest_19285':6,
          '20261118T060457Z_harvest_7523':18}
def window(shard,topic,receipt,radius):
    _,_,path,topics=shard
    if topic not in topics:return []
    with rec.readonly(path) as db:
        rows=db.execute('select id,timestamp,substr(data,1,12) from messages where timestamp between ? and ? and topic_id=? order by timestamp',
                        (receipt-radius,receipt+radius,topics[topic])).fetchall()
    refs=[]
    for mid,recv,data in rows:
        sec,ns=struct.unpack_from('<iI',data,4)
        refs.append(dict(db=str(path),id=mid,receipt_ns=recv,stamp_ns=sec*10**9+ns))
    return refs
def main():
    known={(r['session'],r['camera_stamp_ns']) for r in source_rows()}
    catalog=json.loads((STAGE/'catalog.json').read_text())
    known.update((r['session'],r['camera']['stamp_ns']) for r in catalog)
    positions,areas=labels();out=[]
    for session,number in SESSIONS.items():
        try:
            shards=rec.session_index(session)
        except StopIteration:
            print(session,'no native rosbag2 directory',flush=True)
            continue
        pairs=0
        if not shards:continue
        targets=np.linspace(shards[0][0]+300_000_000,shards[-1][1]-300_000_000,number+2)[1:-1]
        for t in targets:
            sh=min(shards,key=lambda s:max(s[0]-t,t-s[1],0))
            cams=window(sh,rec.CAM,int(t),1_000_000_000)
            if not cams:continue
            c=min(cams,key=lambda a:abs(a['receipt_ns']-t))
            clouds=window(sh,rec.LID,c['receipt_ns'],900_000_000)
            if not clouds:continue
            lid=min(clouds,key=lambda a:abs(a['stamp_ns']-c['stamp_ns']))
            key=(session,c['stamp_ns'])
            if abs(c['stamp_ns']-lid['stamp_ns'])>60_000_000 or key in known:continue
            raw,cs=rec.fetch(c,rec.RosImage,rec.CAM)
            rgb=rec.decode_rgb(raw)
            if rgb.shape!=(1240,1624,3):continue
            known.add(key);pairs+=1
            name='X%03d'%(len(out)+1)
            e=dict(candidate=name,session=session,camera=c,lidar=lid,export_image=None,camera_cdr_sha256=cs)
            e.update(provenance(session,c,lid,positions,areas));out.append(e)
            Image.fromarray(cv2.resize(rgb,(245,187),interpolation=cv2.INTER_AREA)).save(STAGE/(name+'.jpg'),quality=89)
        print(session,pairs,flush=True)
    for offset in range(0,len(out),16):
        sheet=Image.new('RGB',(980,840),'white');draw=ImageDraw.Draw(sheet)
        for k,e in enumerate(out[offset:offset+16]):
            x=k%4*245;y=k//4*210
            sheet.paste(Image.open(STAGE/(e['candidate']+'.jpg')),(x,y))
            draw.text((x+3,y+188),f"{e['candidate']}  {e['session'][:8]}  {e.get('nearest_existing_area','no fix')} {e.get('nearest_existing_label_m','?')} m",fill='black')
        sheet.save(STAGE/('extra_%02d.jpg'%(offset//16+1)),quality=90)
    jwrite(STAGE/'catalog_extra.json',out)
    print('Additional unique observations:',len(out),flush=True)
if __name__=='__main__':main()
