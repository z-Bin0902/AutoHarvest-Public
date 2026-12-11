"""Compare camera veto decisions with hidden current LiDAR measurements on the fixed South pilot."""
from collections import defaultdict
import sys
import numpy as np
from history_inputs import (DS,OUT,W,H,PastMotion,fusion,navigation,rec,sources,collect,agreed,image_check)
from history_spec import prior,read,save_json
sys.path.insert(0,str(DS/'depth_motion_check'))
from measure import sampled_rows
from depth_layers import local_depth


def stats(parts):
    e=np.concatenate(parts) if parts else np.array([])
    return dict(n=len(e),mae_m=float(e.mean()) if len(e) else None,
                median_m=float(np.median(e)) if len(e) else None,
                over_1m=int(np.sum(e>1)),over_1m_ratio=float(np.mean(e>1)) if len(e) else None)


def main():
    groups=defaultdict(list)
    denom=0
    counts=[]
    y,x=np.indices((H,W))
    rules=read(prior.SPEC)
    for i,row in enumerate(sampled_rows()):
        sid=row['sample_id']; root=fusion.OUT/row['frame_dir']
        record=read(root/'record.json')
        camera,current,previous=sources(record)
        tc,rc=camera['stamp_ns'],camera['receipt_ns']
        raster=np.load(prior.raster_path(row))
        truth=raster[:,:,0].astype(np.float32)*50
        hidden=(((x//4)+2*((y-1)//4)+i)%4)==0
        target=hidden & (truth>0) & (truth<49.9)
        denom+=int(target.sum())
        visible=raster.copy();visible[hidden]=0
        local=local_depth(visible,rules).astype(np.float32)*50
        covered=(local>0)&target
        local_err=np.abs(local[covered]-truth[covered])
        groups['local_only'].append(local_err)
        holes=((local==0)&target).ravel()
        try:
            nav,_=navigation(root/'navigation.npz',tc,rc)
            motion=PastMotion(nav,tc)
            used,depth,firing,_=collect(record,camera,current,motion)
            cells,values,_,_,_=agreed(depth,firing,holes,tc)
            flags,_=image_check(cells,values,camera,previous,motion)
        except rec.PoseSupportError:
            cells=np.array([],np.int32);flags=np.array([],np.uint8);values=np.array([])
        e=np.abs(values-truth.ravel()[cells])
        for tag,take in [('geometry_extra',np.ones(len(e),bool)),('after_camera_extra',flags!=2),
                         ('camera_consistent',flags==1),('camera_abstained',flags==0),('camera_vetoed',flags==2)]:
            groups[tag].append(e[take])
        groups['local_plus_checked'].append(np.r_[local_err,e[flags!=2]])
        counts.append(dict(id=sid,hidden=int(target.sum()),extra=len(e),kept=int(np.sum(flags!=2))))
    out={tag:stats(vals) for tag,vals in groups.items()}
    old=read(DS/'depth_motion_check/南区深度核验.json')
    assert denom==old['hidden_total'] and out['local_only']['n']==old['errors']['local']['count']
    assert abs(out['local_only']['mae_m']-old['errors']['local']['mae_m'])<1e-6
    save_json(OUT/'南区遮点深度对照.json',dict(hidden=denom,frames=counts,scores=out))
    print('Reference pixels',denom,out,flush=True)

if __name__=='__main__':
    main()
