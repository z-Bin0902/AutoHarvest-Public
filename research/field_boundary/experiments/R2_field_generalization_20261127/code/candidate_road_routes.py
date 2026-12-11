"""Find unlabelled original frames near routes with existing road interfaces, retaining their group."""
import json
import cv2
import numpy as np
from PIL import Image,ImageDraw
from area_split import area
from annotation_candidates import STAGE,rec,source_rows,labels,provenance,jwrite
def main():
    source=source_rows();known={(r['session'],r['camera_stamp_ns']) for r in source}
    for path in ('catalog.json','catalog_extra.json'):
        known.update((r['session'],r['camera']['stamp_ns']) for r in json.loads((STAGE/path).read_text()))
    pos,areas=labels();out=[]
    for group,limit in (('nov_north',1),('nov_south',8),('oct_east',10)):
        rows=sorted([r for r in source if area(r['session'])==group and r['boundary_positive_pixels'][1]>0],
                    key=lambda r:(r['session'],r['camera_stamp_ns']))
        visit=[];cover=set()
        for i in np.linspace(0,len(rows)-1,min(limit,len(rows))).round().astype(int):
            r=rows[i];s=r['session'];t=r['camera_stamp_ns']
            if any(session==s and abs(t-other)<8*10**9 for session,other in cover):continue
            visit.append(r);cover.add((s,t))
        for r in visit:
            s=r['session'];t=r['camera_stamp_ns']
            for offset in (-10.,5.5,13.) if group=='nov_north' else (-5.5,6.5):
                near=rec.near(s,rec.CAM,int(t+offset*1e9),450_000_000)
                if not near:continue
                c=min(near,key=lambda v:abs(v['stamp_ns']-t-offset*1e9));key=(s,c['stamp_ns'])
                if key in known:continue
                clouds=rec.near(s,rec.LID,c['stamp_ns'],60_000_000)
                if not clouds:continue
                lid=min(clouds,key=lambda v:abs(v['stamp_ns']-c['stamp_ns']))
                msg,cs=rec.fetch(c,rec.RosImage,rec.CAM);rgb=rec.decode_rgb(msg)
                if rgb.shape!=(1240,1624,3):continue
                known.add(key);name='Y%03d'%(len(out)+1)
                e=dict(candidate=name,session=s,camera=c,lidar=lid,export_image=None,camera_cdr_sha256=cs,
                       same_route_road_reference=r['sample_id'],reference_offset_s=(c['stamp_ns']-t)/1e9)
                e.update(provenance(s,c,lid,pos,areas));out.append(e)
                Image.fromarray(cv2.resize(rgb,(245,187),interpolation=cv2.INTER_AREA)).save(STAGE/(name+'.jpg'),quality=89)
    for off in range(0,len(out),16):
        img=Image.new('RGB',(980,840),'white');draw=ImageDraw.Draw(img)
        for i,e in enumerate(out[off:off+16]):
            x=i%4*245;y=i//4*210;img.paste(Image.open(STAGE/(e['candidate']+'.jpg')),(x,y))
            draw.text((x+3,y+188),e['candidate']+'   '+area(e['session'])+'   '+e['session'][:8],fill='black')
        img.save(STAGE/('road_%02d.jpg'%(off//16+1)),quality=90)
    jwrite(STAGE/'catalog_roads.json',out);print('Further road-route candidates',len(out),flush=True)
if __name__=='__main__':main()
