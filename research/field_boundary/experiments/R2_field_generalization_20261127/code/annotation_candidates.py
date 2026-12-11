"""Select new, raw-linked field photographs for independent human polygon annotation."""
import argparse,csv,json,hashlib,shutil,struct,sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from geo_inventory import OUT,RELEASE,source_rows
sys.path.insert(0,str(RELEASE/'tools'))
import recordings as rec

FOLDER=OUT/'annotation_candidates'
STAGE=FOLDER/'.review'
BASE=Path('/media/router/recording2/Lidar_Camera_Data')
EXPORT=BASE/'AutoHarvest/annotation_exports/annotation_150_20261117_first40min'
def ref(data):
    return dict(db=data['source_db'],id=int(data['message_id']),receipt_ns=int(data['bag_timestamp_ns']),stamp_ns=int(data['header_timestamp_ns']))
def jwrite(p,value):
    t=p.with_suffix('.partial');t.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False));t.replace(p)
def ecef(lat,lon):
    a,b=np.deg2rad([lat,lon]);return 6371008.8*np.stack([np.cos(a)*np.cos(b),np.cos(a)*np.sin(b),np.sin(a)],axis=-1)
def workarea(session):
    from area_split import area
    return area(session)
def labels():
    loc=[r for r in csv.DictReader((OUT/'split/frame_locations.csv').open()) if r['latitude_deg']]
    return np.stack([ecef(float(r['latitude_deg']),float(r['longitude_deg'])) for r in loc]),np.array([workarea(r['session']) for r in loc])
def provenance(session,cam,cloud,points,areas):
    t=cam['stamp_ns']
    rows=rec.near(session,rec.GNSS,t,200_000_000,True)
    good=[x for x in rows if x['msg'].source_time_valid and x['msg'].position_type==4 and x['msg'].heading_flag_raw==4 and x['msg'].satellites_used>0]
    if not good:return {}
    gps=min(good,key=lambda x:abs(x['stamp_ns']-t));g=gps['msg'];xyz=ecef(g.latitude_deg,g.longitude_deg)
    dist=np.linalg.norm(points-xyz,axis=1);i=int(dist.argmin())
    return dict(latitude_deg=float(g.latitude_deg),longitude_deg=float(g.longitude_deg),heading_deg=float(g.heading_deg),
                gnss_fix_delta_ms=(gps['stamp_ns']-t)/1e6,nearest_existing_area=str(areas[i]),
                nearest_existing_label_m=round(float(dist[i]),1),lidar_delta_ms=(cloud['stamp_ns']-t)/1e6)
def new_raw(session,n,after=0.):
    shards=rec.session_index(session)
    if not shards:return
    lo,hi=shards[0][0]+400_000_000,shards[-1][1]-400_000_000
    lo+=int(after*1e9)
    if hi<=lo:return
    for t in np.linspace(lo,hi,n+2)[1:-1].astype(np.int64):
        cand=rec.near(session,rec.CAM,int(t),1_500_000_000)
        if not cand:continue
        cam=min(cand,key=lambda x:abs(x['stamp_ns']-t))
        lidar=rec.near(session,rec.LID,cam['stamp_ns'],130_000_000)
        if not lidar:continue
        cloud=min(lidar,key=lambda x:abs(x['stamp_ns']-cam['stamp_ns']))
        if abs(cloud['stamp_ns']-cam['stamp_ns'])>60_000_000:continue
        yield dict(session=session,camera=cam,lidar=cloud,export_image=None)
def inspect():
    FOLDER.mkdir(exist_ok=True);STAGE.mkdir(exist_ok=True)
    known={(r['session'],r['camera_stamp_ns']) for r in source_rows()}
    points,areas=labels();out=[];used=set()
    for p in sorted((EXPORT/'metadata/frames').glob('*.json')):
        e=json.loads(p.read_text());cam=ref(e['camera']);lid=ref(e['lidar']['nearest'])
        key=e['session'],cam['stamp_ns']
        if key in known or key in used:continue
        img=EXPORT/e['image'];assert hashlib.sha256(img.read_bytes()).hexdigest()==e['png_sha256']
        used.add(key);out.append(dict(session=e['session'],camera=cam,lidar=lid,export_image=str(img),export_sha256=e['png_sha256']))
    for session,n,after in [('20261116T065354Z_harvest_12638',3,0),('20261116T073928Z_harvest_9655',8,0),
                         ('20261116T083525Z_harvest_236001',8,0),('20261117T014215Z_harvest_12323',8,0),
                         ('20261117T062716Z_harvest_8803',16,40*60),('20261118T060457Z_harvest_7523',22,0),
                         ('20261118T075828Z_harvest_19668',26,0)]:
        for data in new_raw(session,n,after):
            key=session,data['camera']['stamp_ns']
            if key in known or key in used:continue
            used.add(key);out.append(data)
    out.sort(key=lambda d:(d['session'],d['camera']['stamp_ns']))
    thumbs=[]
    for i,entry in enumerate(out):
        num=i+1;entry['candidate']=f'C{num:03d}';s=entry['session'];c=entry['camera'];lid=entry['lidar']
        entry.update(provenance(s,c,lid,points,areas))
        if entry.get('export_image'):
            bgr=cv2.imread(entry['export_image'])
        else:
            msg,cs=rec.fetch(c,rec.RosImage,rec.CAM)
            entry['camera_cdr_sha256']=cs;bgr=np.ascontiguousarray(rec.decode_rgb(msg)[:,:,::-1])
        assert bgr.shape==(1240,1624,3)
        thumb=cv2.resize(bgr,(260,198),interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(STAGE/(entry['candidate']+'.jpg')),thumb,[cv2.IMWRITE_JPEG_QUALITY,90])
        thumbs.append(thumb)
    for offset in range(0,len(out),16):
        sheet=Image.new('RGB',(4*260,4*223),'white');draw=ImageDraw.Draw(sheet)
        for i,(entry,thumb) in enumerate(zip(out[offset:offset+16],thumbs[offset:offset+16])):
            x,y=(i%4)*260,(i//4)*223;sheet.paste(Image.fromarray(cv2.cvtColor(thumb,cv2.COLOR_BGR2RGB)),(x,y))
            label=f"{entry['candidate']}  {entry['session'][:8]}  {entry.get('nearest_existing_area','no fix')} {entry.get('nearest_existing_label_m','?')} m"
            draw.text((x+3,y+199),label,fill=(15,25,40))
        sheet.save(STAGE/('contact_%02d.jpg'%(1+offset//16)),quality=91)
    jwrite(STAGE/'catalog.json',out)
    print('sampled',len(out),'unlabelled unique camera observations',flush=True)

def publish(selection):
    catalog={d['candidate']:d for d in json.loads((STAGE/'catalog.json').read_text())}
    for extra in (STAGE/'catalog_extra.json',STAGE/'catalog_roads.json'):
        if extra.is_file():
            catalog.update({d['candidate']:d for d in json.loads(extra.read_text())})
    choices=list(csv.DictReader(Path(selection).open(encoding='utf-8-sig')))
    assert len({v['candidate'] for v in choices})==len(choices)
    target=FOLDER/'images';target.mkdir(exist_ok=True)
    source=source_rows();known={(r['session'],r['camera_stamp_ns']) for r in source};delivery=[]
    existing_sessions={r['session']:workarea(r['session']) for r in source}
    for d in choices:
        e=dict(catalog[d['candidate']]);s=e['session'];c=e['camera'];t=c['stamp_ns'];lid=e['lidar']
        assert (s,t) not in known and abs(t-lid['stamp_ns'])<=60_000_000
        msg,signature=rec.fetch(c,rec.RosImage,rec.CAM);_,lsig=rec.fetch(lid,rec.PointCloud2,rec.LID)
        raw=np.ascontiguousarray(rec.decode_rgb(msg)[:,:,::-1])
        if e.get('camera_cdr_sha256'):assert signature==e['camera_cdr_sha256']
        photo=f"{e['candidate']}_{s.split('_')[0]}_{t}.png"
        dest=target/photo
        if e['export_image']:
            assert np.array_equal(raw,cv2.imread(e['export_image']))
            shutil.copyfile(e['export_image'],dest)
        else:assert cv2.imwrite(str(dest),raw,[cv2.IMWRITE_PNG_COMPRESSION,2])
        assert np.array_equal(cv2.imread(str(dest)),raw)
        area=existing_sessions.get(s)
        if area is None and e.get('nearest_existing_label_m',1e20)<120:
            area=e['nearest_existing_area']
        use={'nov_north':'北区补充留出集','nov_south':'南区补充验证集',
             'oct_east':'随十月东区训练组','oct_west':'随十月西区训练组',
             'sep_area':'随九月训练组'}.get(area,'独立复核地点后分组')
        if s=='20261013T010131Z_field_all_unlimited':
            use='十月十三日路线整组复核，与既有十月训练区邻近'
        e.update(camera_cdr_sha256=signature,lidar_cdr_sha256=lsig,image_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                 image='images/'+photo,visual_target=d['target'],review_note=d['note'],label_status='待人工标注',
                 lidar_delta_ms=(lid['stamp_ns']-t)/1e6,suggested_use=use)
        delivery.append(e)
    jwrite(FOLDER/'source_manifest.json',delivery)
    with (FOLDER/'候选清单.csv').open('w',encoding='utf-8-sig',newline='') as f:
        cw=csv.writer(f);cw.writerow(['编号','建议标注对象','目视备注','作业建议','距最近已标注位置m','相机与雷达时差ms','原始会话','相机时间ns','图片','状态'])
        for e in delivery:cw.writerow([e['candidate'],e['visual_target'],e['review_note'],e['suggested_use'],e.get('nearest_existing_label_m'),e.get('lidar_delta_ms'),e['session'],e['camera']['stamp_ns'],e['image'],e['label_status']])
    print('Delivered',len(delivery),'original images',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--selection');a=ap.parse_args()
    if a.selection:publish(a.selection)
    else:inspect()
