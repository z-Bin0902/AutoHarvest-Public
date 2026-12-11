"""Lock a geographically and temporally dispersed southern panel before independent viewing."""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from common import BASE, OUT, RELEASE, load, read, write, digest

folder = OUT/'south_review'


def select():
    index = {r['sample_id']: r for r in csv.DictReader((BASE/'split/frame_locations.csv').open())}
    cohorts = load(BASE/'split/cohorts.json')
    val = set(cohorts['validation'])
    known = set(load(BASE/'diagnostics/validation_diagnostic.json')['selected_visual_examples'])
    per = defaultdict(list)
    for sid in sorted(val-known):
        per[index[sid]['session']].append(index[sid])
    quotas = {'044103':4, '053321':3, '055541':12, '054957':1, '060106':1,
              '060603':6, '061953':3, '063250':6}
    pattern = ['road','cut','empty','blocked','road','cut','blocked','empty','road','cut','blocked','empty']
    chosen = []
    for session,group in sorted(per.items()):
        selected=[]
        for k in range(quotas[session[9:15]]):
            kind=pattern[k]; avail=[r for r in group if r not in selected]
            def positive(r):
                if kind=='empty':return not any(int(r[n+'_pixels']) for n in ('cut','road','blocked'))
                return int(r[kind+'_pixels'])>0
            def ranking(r):
                stamp=int(r['stamp_ns'])/1e9
                if selected:
                    spacing=min(abs(stamp-int(s['stamp_ns'])/1e9) for s in selected)
                    distances=[math.hypot((float(r['latitude_deg'])-float(s['latitude_deg']))*111000,
                             (float(r['longitude_deg'])-float(s['longitude_deg']))*95000) for s in selected]
                    spread=min(distances)+min(spacing,180)/6
                else: spacing=math.inf;spread=0
                key=hashlib.sha256(('south-raw-v1 '+r['sample_id']).encode()).hexdigest()
                return (spacing>=8,positive(r),spread,key)
            selected.append(max(avail,key=ranking))
        chosen.extend(selected)
    ids=sorted([r['sample_id'] for r in chosen],key=lambda s:hashlib.sha256(('blinded-RGB '+s).encode()).hexdigest())
    assert len(ids)==len(set(ids))==36 and set(ids)<=val and not set(ids)&set(cohorts['heldout'])
    return [{'review_id':f'S{i+1:02d}','sample_id':sid,'session':index[sid]['session'],
             'camera_stamp_ns':int(index[sid]['stamp_ns']),'rgb_sha256':digest(RELEASE/'samples'/sid/'image.png')} for i,sid in enumerate(ids)]


def font(size):
    for f in ('/System/Library/Fonts/Supplemental/Arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        if Path(f).is_file():return ImageFont.truetype(f,size)
    return ImageFont.load_default()


def main():
    folder.mkdir(exist_ok=True);path=folder/'panel.json'
    if path.exists():rows=load(path)['frames']
    else:
        rows=select()
        write(path,{'frames':rows,'selection':'Stratified by old frame-level class presence, including apparent negatives. Fixed session quotas, deterministic geographic/time dispersion, excluded the three previously illustrated frames. No label geometry or model output used for review.',
                    'working_canvas':[416,320],'native_size':[1624,1240],'content_y':[1,318],
                    'approval':'Blank RGB-only visual review; keep identity, old labels and model outputs hidden from the reviewer.'})
    blind=folder/'blind';blind.mkdir(exist_ok=True); sheets=Path(sys.argv[1]);sheets.mkdir(exist_ok=True,parents=True)
    for i,row in enumerate(rows):
        if i%4==0: sheet=Image.new('RGB',(2*530,2*419),'white')
        p=RELEASE/'samples'/row['sample_id']/'image.png';src=Image.open(p).convert('RGB')
        src.resize((832,636),Image.Resampling.LANCZOS).save(blind/(row['review_id']+'.jpg'),quality=96,subsampling=0)
        view=Image.new('RGB',(416,320),'black');view.paste(src.resize((416,318),Image.Resampling.LANCZOS),(0,1))
        view=view.resize((499,384),Image.Resampling.LANCZOS);pic=Image.new('RGB',(530,419),'white');pic.paste(view,(25,25))
        draw=ImageDraw.Draw(pic,'RGBA');draw.text((5,2),row['review_id'],font=font(16),fill=(0,0,0))
        for axis in range(0,415,25):
            x=25+round(axis*1.2)
            draw.line((x,25,x,408),fill=(220,245,255,65),width=1)
            if axis%50==0 and axis:draw.text((x-9,5),str(axis),font=font(12),fill=(0,0,0))
        for axis in range(25,318,25):
            y=25+round(axis*1.2);draw.line((25,y,523,y),fill=(220,245,255,65),width=1)
            if axis%50==0:draw.text((0,y-6),str(axis),font=font(12),fill=(0,0,0))
        sheet.paste(pic,((i%2)*530,((i%4)//2)*419))
        if i%4==3:sheet.save(sheets/(f'panel_{1+i//4:02d}.jpg'),quality=94)
    print('Locked',len(rows),'southern frames from',len(set(r['session'] for r in rows)),'sessions.')

if __name__=='__main__':main()
