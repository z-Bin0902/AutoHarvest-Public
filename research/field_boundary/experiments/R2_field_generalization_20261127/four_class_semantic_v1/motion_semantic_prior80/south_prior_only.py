"""Score only the previous-image forecast, without observing the current image. South only."""
import collections
import csv
import statistics

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from experiment import HERE,ROOT,SEEDS,contract,digest,manifest,read,save_json,teacher_file,utc
from evaluate_selected import edge_band,group_matrix
from files import write_csv


@torch.inference_mode()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    protocol,lock=contract()
    rows=manifest('validation',protocol,lock)
    cache=(ROOT/protocol['data']['working_cache_root']).resolve()
    seeds={}
    for seed in SEEDS:
        path=teacher_file(seed,'validation')
        info=read(path.with_suffix('.json'))
        assert digest(path)==info['sha256'] and info['predictor_code']==digest(HERE/'previous_semantics.py')
        seeds[seed]=np.load(path,mmap_mode='r')
    mats=collections.defaultdict(lambda:np.zeros((4,4),np.int64))
    changed=collections.Counter()
    counts=collections.Counter()
    ages=[]
    magnitudes=[]
    regions=[('common','common_labeled'),('boundary5','common_band5'),
             ('motion_lt_1px','labeled_lt_1px'),('motion_1_to_3px','labeled_1_to_3px'),
             ('motion_ge_3px','labeled_ge_3px')]
    for i,row in enumerate(rows):
        with np.load(cache/row['cache_file'],allow_pickle=False) as packed:
            y=packed['sem']
        band=edge_band(y)
        counts['all_labeled']+=int((y<4).sum())
        counts['all_band5']+=int(band.sum())
        with np.load(HERE/'geometry'/(row['sample_id']+'.npz'),allow_pickle=False) as g:
            keys,delta=g['keys'],g['delta'].astype(np.float32)
        if not len(keys):
            continue
        counts['frames_with_forecast']+=1
        ages.append((row['camera_stamp_ns']-row['previous_camera_stamp_ns'])/1e6)
        x=keys%416
        yy=keys//416
        xy=np.stack((x,yy),axis=-1).astype(np.float32)+delta
        xy[:,0]=np.clip(xy[:,0],0,415)
        xy[:,1]=np.clip(xy[:,1],1,318)
        source=torch.from_numpy(xy)
        grid=(2*(source+.5)/torch.tensor([416.,320.])-1)[None,:,None,:]
        truth=y.ravel()[keys]
        valid=truth<4
        area=band.ravel()[keys]
        length=np.linalg.norm(delta,axis=1)
        magnitudes.append(length[valid])
        masks=[valid,area,valid&(length<1),valid&(length>=1)&(length<3),valid&(length>=3)]
        counts['common_labeled']+=int(valid.sum())
        counts['common_band5']+=int(area.sum())
        for (_,count_name),mask in zip(regions[2:],masks[2:]):
            counts[count_name]+=int(mask.sum())
        for seed,teacher in seeds.items():
            prob=F.interpolate(torch.from_numpy(teacher[i].copy()).float()[None],size=(320,416),
                               mode='bilinear',align_corners=False).softmax(1)
            copy=prob[0,:,yy,x].argmax(0).numpy()
            motion=F.grid_sample(prob,grid,align_corners=False,mode='bilinear')[0,:,:,0].argmax(0).numpy()
            for (region,_),mask in zip(regions,masks):
                gt=truth[mask].astype(np.int32)
                changed[(seed,region,'fixed')]+=int(((motion[mask]==gt)&(copy[mask]!=gt)).sum())
                changed[(seed,region,'spoiled')]+=int(((motion[mask]!=gt)&(copy[mask]==gt)).sum())
                for method,pred in [('copy',copy),('motion',motion)]:
                    code=4*gt+pred[mask]
                    cm=np.bincount(code,minlength=16).reshape(4,4)
                    mats[(seed,region,method,'all')]+=cm
                    mats[(seed,region,method,row['session'])]+=cm
    detail=[]
    for (seed,region,method,session),cm in sorted(mats.items()):
        detail.append(dict(seed=seed,region=region,method=method,session=session,**group_matrix(cm)))
    summary=[]
    for region,key in regions:
        acc=[]
        for seed in SEEDS:
            cm=[mats[(seed,region,m,'all')] for m in ('copy','motion')]
            assert np.array_equal(cm[0].sum(1),cm[1].sum(1)) and int(cm[0].sum())==counts[key]
            copy,motion=[100*group_matrix(x)['miou'] for x in cm]
            fix,spoil=[changed[(seed,region,k)] for k in ('fixed','spoiled')]
            assert int(np.trace(cm[1])-np.trace(cm[0]))==fix-spoil
            acc.append((copy,motion))
            summary.append(dict(区域=region,种子=str(seed),同一批标注像素=counts[key],
                                原位复制_mIoU百分比=copy,车辆运动投影_mIoU百分比=motion,
                                差值_百分点=motion-copy,纠正像素=fix,新增错误像素=spoil))
        a,b=np.mean(acc,axis=0)
        summary.append(dict(区域=region,种子='三种子均值',同一批标注像素=counts[key],
                            原位复制_mIoU百分比=float(a),车辆运动投影_mIoU百分比=float(b),
                            差值_百分点=float(b-a),纠正像素='',新增错误像素=''))
    write_csv(HERE/'南区前帧传播对照.csv',list(summary[0]),summary)
    assert sum(counts[name] for _,name in regions[2:])==counts['common_labeled']
    q=np.quantile(np.concatenate(magnitudes),[.25,.5,.75,.9])
    save_json(HERE/'南区前帧传播核验.json',dict(utc=utc(),scope='whole fixed southern validation; previous RGB only with measured historical depth; no current image input',
              frames=len(rows),counts=dict(counts),actual_interval_ms=dict(min=min(ages),median=float(np.median(ages)),max=max(ages)),
              labeled_displacement_px={name:float(v) for name,v in zip(('p25','median','p75','p90'),q)},
              detail=detail,summary=summary))
    for r in summary:
        if r['种子']=='三种子均值': print(r,flush=True)

if __name__=='__main__':
    main()
