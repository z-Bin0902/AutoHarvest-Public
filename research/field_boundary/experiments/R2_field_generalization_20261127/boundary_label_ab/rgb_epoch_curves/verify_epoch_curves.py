"""Read back the final and best public-facing weights and independently reproduce their scores."""
import hashlib
import numpy as np
import torch
from epoch_validation import ROOT, BASE, fit
from common import OUT, digest, load, write

ARMS=('old','restored')
TYPES=('cut','road','blocked')


def dilate_disk2(mask):
    height,width=mask.shape
    padded=np.pad(mask,2)
    return np.logical_or.reduce([padded[2+y:2+y+height,2+x:2+x+width]
                                 for y in range(-2,3) for x in range(-2,3) if x*x+y*y<=4])


def margins(pred,truth,support):
    result=[]
    for p,g,a in zip(pred,truth,support):
        output=p&a; target=g&a
        result.append([int((output&dilate_disk2(target)).sum()),int(output.sum()),
                       int((target&dilate_disk2(output)).sum()),int(target.sum())])
    return np.asarray(result)


@torch.inference_mode()
def verify_weights(file,epoch,reference,truths,protocol,initial,arm):
    state=torch.load(file,map_location='cpu',weights_only=True)
    assert (state['epoch'],state['protocol'],state['arm'],state['initial'])==(epoch,protocol,arm,initial)
    fit.SEED=2411;fit.fix_seed()
    encoder=fit.encoder().cuda().eval();head=fit.DenseModel('rgb').cuda().eval()
    encoder.load_state_dict(state['encoder'],strict=True);head.load_state_dict(state['head'],strict=True)
    assert all(torch.isfinite(x).all() for sub in ('head','encoder') for x in state[sub].values())
    counts=np.zeros((3,4),np.int64);conf=np.zeros((4,4),np.int64)
    per_frame={}
    for batch in fit.loader(list(truths),'fine','rgb'):
        with torch.autocast(device_type='cuda',dtype=torch.float16):
            sm,ed,_=fit.forward(head,encoder,fit.device(batch),'fine')
        shape=batch['sem'].shape[-2:]
        psem=fit.resize(sm,shape).argmax(1).cpu().numpy()
        edges=(fit.resize(ed,shape)>=0).cpu().numpy()
        for sid,label,pred,pedge in zip(batch['id'],batch['sem'].numpy(),psem,edges):
            rid,gt,area=truths[sid]
            b=margins(pedge,gt,area)
            v=label!=255
            cm=np.bincount(4*label[v].astype(int)+pred[v],minlength=16).reshape(4,4)
            counts+=b;conf+=cm
            per_frame[rid]=[b.tolist(),cm.tolist()]
    assert np.array_equal(counts,reference['boundary_counts'])
    assert np.array_equal(conf,reference['semantic_confusion'])
    if file.name=='final_weights.pt':
        for frame in load(file.parent/'final_validation_frames.json'):
            assert per_frame[frame['review_id']]==[frame['counts'],frame['semantic_confusion']]
    return digest(file)


def epoch_summaries(history):
    return {str(e):dict(train_loss=history[e]['train_loss'],validation_loss=history[e]['validation']['loss']['joint'],
               miou=history[e]['validation']['semantic_miou'],bf1=history[e]['validation']['boundary_f1'],
               precision=history[e]['validation']['boundary_precision'],recall=history[e]['validation']['boundary_recall'])
            for e in (0,1,5,10,20,30,40)}


def main():
    proto=load(ROOT/'protocol.json');signature=digest(ROOT/'protocol.json')
    assert proto['driver_sha256']==digest(ROOT/'train_rgb_epochs.py')
    assert proto['validation_code_sha256']==digest(ROOT/'epoch_validation.py')
    lock=load(OUT/'south_review/reference_lock.json')
    assert lock['reference_sha256']==proto['validation_reference']==digest(OUT/'south_review/AI独立描线.json')
    panel=load(OUT/'south_review/panel.json')['frames']
    truths={}
    for item in panel:
        sid=item['sample_id'];rid=item['review_id'];file=OUT/'south_review/reference_masks'/(rid+'.npz')
        assert digest(file)==lock['mask_sha256'][rid]
        with np.load(file) as f:truths[sid]=(rid,f['truth'],f['support'])
    histories={a:load(ROOT/a/'history.json') for a in ARMS}
    assert histories['old']['initial']==histories['restored']['initial']
    initial=histories['old']['initial']
    curves={}
    for arm in ARMS:
        file=histories[arm]
        assert file['protocol']==signature and file['arm']==arm
        history=file['epochs'];assert [r['epoch'] for r in history]==list(range(41))
        for row in history:
            e=row['epoch']
            if e:
                assert row['seen']==1333 and row['epoch_updates']==167 and row['updates']==e*167
                a=np.random.default_rng(np.random.SeedSequence([2411,e,41])).permutation(1333).astype(np.int64)
                assert hashlib.sha256(a.tobytes()).hexdigest()==row['order_sha256']
                assert row['order_sha256']==histories['restored']['epochs'][e]['order_sha256']
                assert np.isfinite(row['train_loss'])
            v=row['validation'];b=np.array(v['boundary_counts'])
            pr=np.divide(b[:,0],b[:,1],out=np.zeros(3),where=b[:,1]!=0);re=b[:,2]/b[:,3]
            f1=np.divide(2*pr*re,pr+re,out=np.zeros(3),where=pr+re!=0)
            assert np.allclose(f1,v['boundary_f1'],rtol=0,atol=1e-12)
            assert abs(np.mean(f1)-v['boundary_macro_f1'])<1e-12
            cm=np.array(v['semantic_confusion'])
            miou=(cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1)-cm.diagonal(),1)).mean()
            assert abs(miou-v['semantic_miou'])<1e-12
            assert abs(v['loss']['semantic']+.7*v['loss']['boundary']-v['loss']['joint'])<1e-10
        best=max(history[1:],key=lambda h:h['validation']['boundary_macro_f1'])['epoch']
        final=history[-1];best_rec=history[best]
        sha=verify_weights(ROOT/arm/'final_weights.pt',40,final['validation'],truths,signature,initial,arm)
        best_sha=verify_weights(ROOT/arm/'best_validation.pt',best,best_rec['validation'],truths,signature,initial,arm)
        curves[arm]=dict(epoch_points=40,examples_seen=1333*40,updates=final['updates'],
                         overflow_retries=sum(r.get('overflow_retries',0) for r in history),
                         fit_seconds=sum(r.get('fit_seconds',0) for r in history),initial_model_sha256=initial,
                         final_weights_sha256=sha,best_by_validation_macro_bf1_epoch=best,best_weights_sha256=best_sha,
                         best_metrics=best_rec['validation'],checkpoints=epoch_summaries(history))
    write(ROOT/'训练曲线核验.json',dict(protocol_sha256=signature,reference_sha256=lock['reference_sha256'],
          training_images=1333,validation_images=36,seeds=[2411],typed_order=TYPES,arms=curves,
          verification='All 80 epoch records recomputed from aggregate counts. Final and best weights independently loaded through the original RGB file loader and scored against each frozen reference in NumPy.'))
    print('Verified all 80 epochs and four saved model files.',flush=True)


if __name__=='__main__':
    main()
