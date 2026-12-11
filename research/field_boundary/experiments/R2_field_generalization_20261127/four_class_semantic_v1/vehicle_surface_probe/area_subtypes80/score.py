"""Lock southern road thresholds before scoring the new route; retain per-seed and per-frame counts."""
import math
from pathlib import Path
import numpy as np
import torch
from train import D,B,ARMS,CELLS,SEEDS,PLAN,Head,read,save,digest,role_inputs,terrain_data,load_grid
from probe import standardize,interpolate,interpolation_lut
from score_probe import confusion

def metrics(cm):
    support=cm.sum(1);un=cm.sum(0)+support-cm.diagonal()
    iou=[float(cm[i,i]/un[i]) if support[i] else None for i in range(4)]
    return dict(confusion=cm.tolist(),support=support.tolist(),iou=iou,
                miou=float(np.mean(iou)) if all(v is not None for v in iou) else None,
                road_recall=float(cm[1,1]/support[1]) if support[1] else None,
                blocked_as_road=float(cm[3,1]/support[3]) if support[3] else None)
def threshold_app(margins,y,t):
    hit=margins>=t
    counts=np.bincount(y[hit],minlength=4);support=np.bincount(y,minlength=4)
    return dict(threshold=float(t),predicted_road_by_truth=counts.tolist(),
             road_recall=float(counts[1]/support[1]) if support[1] else None,
             blocked_as_road=float(counts[3]/support[3]) if support[3] else None)
def at90(margins,y):
    road=margins[y==1];k=len(road)-math.ceil(.9*len(road))
    return threshold_app(margins,y,float(np.partition(road,k)[k]))
def load_models():
    lock=read(D/'weights_lock.json');models={}
    for seed in SEEDS:
        for k,h in lock['runs'][str(seed)]['weights'].items():
            path=D/'runs'/str(seed)/(k+'.pt');assert digest(path)==h
            state=torch.load(path,map_location='cpu',weights_only=False)
            assert (state['epoch'],state['seed'],state['name'],state['inputs'])==(80,seed,k,lock['inputs'])
            m=Head(k.split('_')[-1],'_fine_' in k);m.load_state_dict(state['model'],strict=True)
            models[f'{seed}/{k}']=m.cuda().eval()
    assert len(models)==24
    return models
@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    models=load_models(); keys=list(models)
    lut,mix=interpolation_lut();norm=read(B/'training_normalization.json')
    labels={r['id']:r for r in read(D/'label_manifest.json')['assets'] if r['group']=='field'}
    sources={r['id']:r for r in read(D/'new_sensor_manifest.json') if r['role']=='field_test'}
    archive=read(B/'scores.json')
    out={};cut={}
    for role in ('south','new_field'):
        if role=='south': rows,targets=role_inputs('validation')
        else:
            marker=read(D/'thresholds_lock.json')
            assert marker['weights_lock_sha256']==digest(D/'weights_lock.json')
            cut=marker['thresholds'];rows=[dict(sample_id=s) for s in PLAN['field_test']]
        frames=[];ys=[];ss=[];margins={k:[] for k in keys};matrices={k:np.zeros((4,4),'int64') for k in keys}
        for idx,r in enumerate(rows):
            sid=r['sample_id']
            if role=='south':
                flat,val=terrain_data(B/'terrain_cache'/(sid+'.npz')); tar=targets[idx]
                grid=load_grid(sid)
            else:
                base=D/'sensor_cache/samples'/sid
                for j,name in [('grid_sha256','grid.npy'),('terrain_sha256','terrain.npz')]:
                    assert digest(base/name)==sources[sid][j]
                flat,val=terrain_data(base/'terrain.npz');grid=np.load(base/'grid.npy')
                path=D/'labels'/(sid+'.npz');assert digest(path)==labels[sid]['mask_sha256']
                with np.load(path) as z:tar=z['parent'];sub=z['subtype']
            tr=tar.ravel()[flat];keep=tr<4
            ids=torch.from_numpy(flat.astype(np.int64)).cuda()
            grid=torch.from_numpy(np.array(grid.reshape(-1,384))).cuda()
            terrain=torch.from_numpy(standardize(val,norm)).cuda()
            score=np.empty((len(keys),len(flat)),np.float32);pr=np.empty_like(score,dtype='uint8')
            for i in range(0,len(ids),4096):
                sl=slice(i,i+4096);ix=ids[sl]
                ca=interpolate(grid,lut[ix],mix[ix])
                logits=torch.stack([m(ca,terrain[sl]) for m in models.values()])
                pr[:,sl]=logits.argmax(2).to(torch.uint8).cpu().numpy()
                score[:,sl]=(logits[:,:,1]-logits[:,:,[0,2,3]].amax(2)).cpu().numpy()
            y=tr[keep]; ys.append(y)
            fp={'id':sid,'n':len(y)}
            if role=='new_field':
                ss.append(sub.ravel()[flat][keep])
                path=D/'predictions';path.mkdir(exist_ok=True)
                np.savez_compressed(path/(sid+'.npz'),flat=flat,target=tr,subtype=sub.ravel()[flat],
                    **{k.split('/')[1]:pr[i] for i,k in enumerate(keys) if k.startswith('2411/')})
                fp['models']={}
            for i,k in enumerate(keys):
                v=score[i,keep];assert np.isfinite(v).all()
                margins[k].append(v);cm=confusion(y,pr[i,keep]);matrices[k]+=cm
                if role=='new_field':fp['models'][k]=dict(default=metrics(cm),transferred=threshold_app(v,y,cut[k]))
            frames.append(fp)
            if (idx+1)%100==0 or idx+1==len(rows): print(role,idx+1,flush=True)
        y=np.concatenate(ys); full_s=np.concatenate(ss) if ss else None
        by_key={}
        for k in keys:
            seed,name=k.split('/'); vals=np.concatenate(margins[k])
            mm=metrics(matrices[k]); m90=at90(vals,y); info=dict(default=mm,matched_r90=m90)
            if role=='south':
                cut[k]=m90['threshold']
                if name in ('old_coarse_camera','old_coarse_joint'):
                    orig=archive['runs'][seed][name.split('_')[-1]]['all']['confusion']
                    info['original_confusion_abs_max']=int(np.abs(np.array(orig)-matrices[k]).max())
            else:
                info['transferred']=threshold_app(vals,y,cut[k])
                types={}
                for t,n in [(0,'person'),(1,'vehicle'),(2,'ditch'),(255,'other_or_unspecified')]:
                    ok=(y==3)&(full_s==t)
                    types[n]=dict(n=int(ok.sum()),matched_rate=float((vals[ok]>=m90['threshold']).mean()) if ok.any() else None,
                                  transferred_rate=float((vals[ok]>=cut[k]).mean()) if ok.any() else None)
                info['subtypes']=types
            by_key[k]=info
        out[role]=dict(frames=len(rows),frames_with_support=sum(f['n']>0 for f in frames),
               support=np.bincount(y,minlength=4).tolist(),runs=by_key)
        if role=='south':
            save(D/'thresholds_lock.json',dict(weights_lock_sha256=digest(D/'weights_lock.json'),
                source='south ground-truth road margin quantile, >= threshold, all ties included',
                road_positions=int((y==1).sum()),thresholds=cut))
        else:save(D/'field_frames.json',frames)
        del margins
    save(D/'scores.json',dict(weights_sha256=digest(D/'weights_lock.json'),thresholds_sha256=digest(D/'thresholds_lock.json'),
         label_sha256=digest(D/'label_manifest.json'),work_pixel='nearest current measured return, four-class argmax, unknown excluded',regions=out))
    save(D/'progress.json',dict(stage='四组与两种传感器评测完成',epochs=80,seeds=SEEDS))
if __name__=='__main__':main()
