"""Select training-side obstacle exemplars, with contours from the existing parent mask."""
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image,ImageDraw

D=Path(__file__).resolve().parent
P=D.parents[1]
DATA=next(x for x in D.parents if (x/'field_boundary_fusion_R2_20261127').is_dir())
rows=[json.loads(x) for x in (P/'train.jsonl').read_text().splitlines()]
targets=np.load(P/'camera_history_current_lidar80/targets/train.npy',mmap_mode='r')
def sheet(items,name,cols=4):
    for page in range(0,len(items),16):
        block=items[page:page+16]; canvas=Image.new('RGB',(cols*320,((len(block)+cols-1)//cols)*262),'white')
        draw=ImageDraw.Draw(canvas)
        for j,(sid,img,extra) in enumerate(block):
            pos=((j%cols)*320,(j//cols)*262)
            canvas.paste(Image.fromarray(img).resize((320,244)),pos)
            draw.text((pos[0]+2,pos[1]+245),sid+' '+extra,fill='black')
        canvas.save(D/(name+'_%02d.jpg'%(1+page//16)),quality=92)
if __name__=='__main__':
    items=[];picked=[]
    for session in sorted({r['session'] for r in rows}):
        candidates=[]
        for i,r in enumerate(rows):
            if r['session']!=session:continue
            t=targets[i]; mask=(t==3).astype('uint8')
            if mask.sum()<1200:continue
            candidates.append((r['camera_stamp_ns'],i))
        candidates.sort()
        for k in np.unique(np.round(np.linspace(0,len(candidates)-1,min(20,len(candidates)))).astype(int)):
            _,i=candidates[k];r=rows[i];sid='O%04d'%i
            photo=DATA/'field_boundary_fusion_R2_20261127'/r['frame_dir']/'image.png'
            a=cv2.resize(cv2.imread(str(photo)),(416,318),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
            outlines=cv2.findContours((targets[i,1:319]==3).astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
            cv2.drawContours(a,outlines,-1,(255,30,210),1)
            items.append((sid,a,session[:8]))
            picked.append(dict(id=sid,index=i,sample_id=r['sample_id'],session=session))
    sheet(items,'old_review')
    (D/'old_candidates.json').write_text(json.dumps(picked,indent=1))
