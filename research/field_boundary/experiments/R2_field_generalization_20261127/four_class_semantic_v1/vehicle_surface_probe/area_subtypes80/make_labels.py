"""Rasterize reviewed interiors, retaining 255 for ambiguity and the original human parent masks."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

D=Path(__file__).resolve().parent
P=D.parents[1]
DATA=next(x for x in D.parents if (x/'field_boundary_fusion_R2_20261127').is_dir())
NAMES={'c':0,'r':1,'h':2,'b':3,'p':3,'v':3,'d':3}
SUB={'p':0,'v':1,'d':2}
CLASSES=['未收割作物','道路','已收区','不可通行区']
SUBNAMES=['人员','外部车辆或农机','沟渠或陡坎']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_regions(file):
    out={}
    for line in file.read_text().splitlines():
        if not line or line.startswith('#'):continue
        sid,tag,*coords=line.split()
        points=[list(map(int,w.split(','))) for w in coords]
        assert tag in NAMES and len(points)>=3
        out.setdefault(sid,[]).append(dict(tag=tag,points=points))
    return out
def masks(polys,wh):
    # OpenCV INTER_NEAREST_EXACT is the transform used for frozen parent labels.
    full=[]; tags=[]
    for shape in polys:
        pts=np.round((np.asarray(shape['points'])+.5)*[1624/wh[0],1240/wh[1]]-.5).astype('int32')
        assert (pts>=0).all() and (pts[:,0]<1624).all() and (pts[:,1]<1240).all()
        m=np.zeros((1240,1624),'uint8');cv2.fillPoly(m,[pts],1)
        canvas=np.zeros((320,416),'uint8')
        canvas[1:-1]=cv2.resize(m,(416,318),interpolation=cv2.INTER_NEAREST_EXACT)
        full.append(canvas.astype(bool));tags.append(shape['tag'])
    result=[]
    for codes,n in [(NAMES,4),(SUB,3)]:
        stack=np.zeros((n,320,416),bool)
        for m,t in zip(full,tags):
            if t in codes: stack[codes[t]] |= m
        count=stack.sum(0)
        result.append(np.where(count==1,stack.argmax(0),255).astype('uint8'))
    result[1][result[0]!=3]=255
    return result
def main():
    from old_sheets import sheet
    plan=json.loads((D/'split_plan.json').read_text())
    old={r['id']:r for r in json.loads((D/'old_candidates.json').read_text())}
    old_rows=[json.loads(l) for l in (P/'train.jsonl').read_text().splitlines()]
    targets=np.load(P/'camera_history_current_lidar80/targets/train.npy',mmap_mode='r')
    headers={'old_subtypes':(320,244),'new_train_regions':(320,244),'field_regions':(812,620)}
    palette=np.array([[240,182,34],[70,164,239],[110,201,84],[184,89,214]],dtype='uint8')
    finepal=np.array([[251,92,90],[63,207,217],[246,143,49]],dtype='uint8')
    assets=[];summ={}
    labels=D/'labels';labels.mkdir(exist_ok=True)
    new_sources={r['id']:r for r in json.loads((D/'new_sensor_manifest.json').read_text())}
    for name,wh in headers.items():
        rows=read_regions(D/(name+'.txt')); group=name.split('_')[0]
        if group=='new':assert set(rows)==set(plan['train_add'])
        if group=='field':assert set(rows)==set(plan['field_test'])
        items=[];counts=np.zeros(3,'int64');parent_count=np.zeros(4,'int64')
        for code,polys in rows.items():
            parent,sub=masks(polys,wh)
            if group=='old':
                src=old[code];sid=src['sample_id'];idx=src['index'];r=old_rows[idx]
                assert r['sample_id']==sid
                parent=np.array(targets[idx]);sub[parent!=3]=255
                base=DATA/'field_boundary_fusion_R2_20261127'/r['frame_dir']
                point_file=D.parent/'terrain_cache'/(sid+'.npz')
            else:
                sid=code;base=D/'sensor_cache/samples'/sid;point_file=base/'terrain.npz'
                assert new_sources[sid]['role']==('train_add' if group=='new' else 'field_test')
            store=labels/(sid+'.npz');np.savez_compressed(store,parent=parent,subtype=sub)
            assert np.all(parent[sub<3]==3)
            with np.load(point_file) as inp: flat=inp['flat']
            count=np.bincount(sub.ravel()[flat],minlength=256)[:3]
            pc=np.bincount(parent.ravel()[flat],minlength=256)[:4]
            counts+=count;parent_count+=pc
            assets.append(dict(id=sid,review_id=code,group=group,source_size=list(wh),polygons=polys,
                 support_by_parent=pc.tolist(),support_by_subtype=count.tolist(),mask_sha256=digest(store)))
            im=cv2.cvtColor(cv2.resize(cv2.imread(str(base/'image.png')),(416,318),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            canvas=np.pad(im,((1,1),(0,0),(0,0)),constant_values=0)
            tag=parent<4 if group!='old' else np.zeros_like(parent,dtype=bool)
            canvas[tag]=(.55*canvas[tag]+.45*palette[parent[tag]]).astype('uint8')
            for k,color in enumerate(finepal):
                tag=sub==k
                canvas[tag]=(.3*canvas[tag]+.7*color).astype('uint8')
            items.append((code,canvas[1:-1],'/'.join(map(str,count.tolist()))))
        sheet(items,'labels_'+group)
        summ[group]=dict(frames=len(rows),parent_positions=parent_count.tolist(),subtype_positions=counts.tolist(),
            subtype_frames=[sum(a['support_by_subtype'][i]>0 for a in assets if a['group']==group) for i in range(3)])
    metadata=dict(annotator='Codex visual pilot, photograph-based region selection, no prediction consulted; independent human review pending',
        parent_classes=CLASSES,subtypes=SUBNAMES,old_parent='canonical human masks unchanged; intersect old subtype polygons with parent 3',
        new_parent='partial visual interiors only, unmarked or conflicting parent labels=255',
        files={s:digest(D/(s+'.txt')) for s in headers},summary=summ,assets=assets)
    (D/'label_manifest.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=1))
    print(json.dumps(summ,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
