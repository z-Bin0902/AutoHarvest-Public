"""Recover only source-supported interfaces in the fixed 1,333-frame training fold."""
import argparse
import csv
import ctypes
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from common import BASE, OUT, RELEASE, NAMES, digest, load, read, write

LABELS = {'weishouge':0,'daolu':1,'yishouge':2,'wufatongguoquyu':3}
DEST = OUT/'train_labels'
SIZE = (1240,1624)
TOL = .05
BITS = (1,2,4)
library = None
cv2.setNumThreads(1)


def init(path):
    global library
    library = ctypes.CDLL(str(path))
    u8 = np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
    pts = np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    ints = np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    library.proper_crossings.argtypes=[pts,ctypes.c_int];library.proper_crossings.restype=ctypes.c_int
    library.recover_interfaces.argtypes=[u8,u8,u8,ctypes.c_int,ctypes.c_int,ctypes.c_int,pts,ints,ints,ctypes.c_int,ctypes.c_double,u8]
    library.recover_interfaces.restype=None


def native_layer(semantic,source,bottom,shapes):
    blocked=Image.new('L',(semantic.shape[1],semantic.shape[0]),0)
    invalid=[];polys=[];labels=[]
    for j,s in enumerate(shapes):
        lab=s['label'];lab=LABELS.get(lab,lab if lab in (0,1,2,3) else 255)
        points=np.ascontiguousarray(s['points'],np.float64)
        if points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all() or len(points)<3:
            invalid.append(j);continue
        area=abs(np.dot(points[:,0],np.roll(points[:,1],1))-np.dot(points[:,1],np.roll(points[:,0],1)))/2
        if lab==255 or (s.get('shape_type') or 'polygon')!='polygon' or area<1 or library.proper_crossings(points,len(points)):
            ImageDraw.Draw(blocked).polygon([tuple(v) for v in points],fill=1);invalid.append(j);continue
        polys.append(points);labels.append(int(lab))
    layer=np.zeros_like(semantic)
    if polys:
        exclude=cv2.dilate(np.asarray(blocked,np.uint8),np.ones((3,3),np.uint8))
        xy=np.ascontiguousarray(np.vstack(polys),np.float64);ends=np.cumsum([len(p) for p in polys],dtype=np.int32)
        library.recover_interfaces(semantic,source,exclude,semantic.shape[1],semantic.shape[0],bottom,
            xy,ends,np.array(labels,np.int32),len(polys),TOL,layer)
    return layer,invalid


def verify_kernel():
    rect=lambda x0,x1,lab:{'label':lab,'points':[(x0,0),(x1,0),(x1,23),(x0,23)]}
    semantic=np.full((24,32),2,np.uint8);semantic[:,:15]=0;semantic[:,15]=255
    shapes=[rect(0,15,'weishouge'),rect(15,31,'yishouge')]
    layer,_=native_layer(semantic,semantic,18,shapes)
    assert np.all(layer[1:17,15]==1) and not layer[18:].any()
    for other in ([rect(0,14.6,'weishouge'),rect(15.4,31,'yishouge')],
                  [*shapes,rect(14,16,'daolu')],[*shapes,rect(14,16,'unknown')]):
        v,_=native_layer(semantic,semantic,18,other);assert not v.any()
    third=semantic.copy();third[:,15]=1
    v,_=native_layer(semantic,third,18,shapes);assert not v.any()
    wide=semantic.copy();wide[:,16]=255
    assert not native_layer(wide,wide,24,shapes)[0].any()


def gray(p):
    im=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
    if im is None or im.shape!=SIZE:raise ValueError(str(p))
    return im


def save_gray(p,im):
    temp=p.with_name('.'+p.stem+'.part.png')
    assert cv2.imwrite(str(temp),im,[cv2.IMWRITE_PNG_COMPRESSION,4])
    os.replace(temp,p)


def counts(v):
    return [int(np.count_nonzero((v!=255)&((v&b)!=0))) for b in BITS]


def at_working(layer,old):
    yy,xx=np.nonzero(layer);work=np.zeros((320,416),np.uint8)
    gx=np.floor((xx+.5)*(416/1624)).astype(int);gy=1+np.floor((yy+.5)*(318/1240)).astype(int)
    np.bitwise_or.at(work,(gy,gx),layer[yy,xx])
    out=old.copy();use=work!=0
    out[use]=np.where(old[use]==255,0,old[use])|work[use]
    return out


def recover(args):
    rec,variants=args;sid=rec['sample_id'];d=RELEASE/rec['path'];raw=load(d/'record.json')
    native=d/'semantic.png';original=d/'boundary.png';sem=gray(native);old=gray(original)
    bottom=int(raw.get('label_roi_bottom',SIZE[0]));assert 0<bottom<=SIZE[0]
    canonical={x['id'] for x in raw.get('annotations',[]) if not x.get('superseded')}
    selected=[x for x in variants if (not canonical or x['id'] in canonical) and not x.get('superseded')]
    assert selected and (not canonical or canonical=={x['id'] for x in selected})
    layers=None;info=[];dedup={}
    for item in selected:
        path=RELEASE/item['path'];f=path/'annotation.json';stated=item['sha256'];actual=digest(f)
        if actual!=stated and 'registry copy' not in str(item.get('source_format','')):
            raise ValueError((sid,item['id'],'annotation hash mismatch'))
        obj=load(f);shapes=obj.get('shapes',obj.get('polygons'))
        assert shapes is not None
        source_file=path/'source_mask.png'
        key=(actual,digest(source_file) if source_file.exists() else None)
        if key not in dedup:
            source=gray(source_file) if source_file.exists() else sem
            layer,skipped=native_layer(sem,source,bottom,shapes)
            dedup[key]=(layer,skipped)
        layer,skipped=dedup[key]
        layers=layer.copy() if layers is None else layers & layer
        info.append({'id':item['id'],'annotation_sha256':actual,'registered_sha256':stated,'region_mask_sha256':key[1],
                     'excluded_shape_indices':skipped,'source_format':item.get('source_format','archived primary')})
    select=layers!=0
    assert np.all(sem[select]==255) and np.all(old[select]==255) and not layers[bottom:].any()
    result=old.copy();result[select]=layers[select]
    assert np.array_equal(result[~select],old[~select])
    with np.load(BASE/'cache_416x320'/(sid+'.npz')) as f:work=at_working(layers,f['edge'])
    p=DEST/'native'/(sid+'.png');wp=DEST/'working'/(sid+'.png');save_gray(p,result);save_gray(wp,work)
    assert counts(old)==rec['boundary_positive_pixels']
    return {'sample_id':sid,'batch':rec['batch'],'roi_bottom':bottom,'sources':info,'before':counts(old),'after':counts(result),
            'added':counts(layers),'old_native_sha256':digest(original),'semantic_sha256':digest(native),
            'native_sha256':digest(p),'working_sha256':digest(wp)}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('library');ap.add_argument('--workers',type=int,default=5);args=ap.parse_args()
    init(args.library);verify_kernel()
    (DEST/'native').mkdir(parents=True,exist_ok=True);(DEST/'working').mkdir(exist_ok=True)
    cohorts=load(BASE/'split/cohorts.json');ids=cohorts['train_levels']['all_train']
    assert len(ids)==1333 and set(ids).isdisjoint(set(cohorts['validation'])|set(cohorts['heldout']))
    rows={v['sample_id']:v for v in map(json.loads,read(RELEASE/'samples.jsonl').splitlines())}
    items=defaultdict(list)
    for e in map(json.loads,read(RELEASE/'annotations.jsonl').splitlines()):items[e['sample_id']].append(e)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=(args.library,)) as pool:
        out=[]
        for k,rec in enumerate(pool.map(recover,[(rows[s],items[s]) for s in ids],chunksize=5),1):
            out.append(rec)
            if k%150==0:print(k,'/',len(ids),flush=True)
    assert [r['sample_id'] for r in out]==ids
    f=DEST/'manifest.jsonl';temp=f.with_suffix('.part');temp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in out));temp.replace(f)
    bef=np.array([r['before'] for r in out]);aft=np.array([r['after'] for r in out]);add=np.array([r['added'] for r in out])
    assert np.array_equal(bef+add,aft)
    result={'training_frames':len(out),'changed_frames':int((add.sum(1)>0).sum()),'types':NAMES,'native_tolerance_px':TOL,
            'before_positive_frames':(bef>0).sum(0).tolist(),'after_positive_frames':(aft>0).sum(0).tolist(),
            'before_pixels':bef.sum(0).tolist(),'added_pixels':add.sum(0).tolist(),'after_pixels':aft.sum(0).tolist(),
            'manifest_sha256':digest(f),'cohort_sha256':digest(BASE/'split/cohorts.json'),
            'kernel_sha256':digest(Path(__file__).with_name('vector_recovery.cpp')),'recipe_sha256':digest(Path(__file__)),
            'batches':{b:len([r for r in out if r['batch']==b]) for b in sorted({r['batch'] for r in out})},
            'versions':'Intersect originally accepted source versions when several support the frozen target. Use registered nonsuperseded history for early frames with no main entry. Explicit unknown, invalid polygon regions and third-class geometry excluded.'}
    write(DEST/'summary.json',result);print(result,flush=True)

if __name__=='__main__':main()
