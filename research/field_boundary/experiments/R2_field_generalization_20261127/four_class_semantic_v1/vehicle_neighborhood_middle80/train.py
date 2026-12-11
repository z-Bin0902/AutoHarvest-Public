"""One complete run with a successful-step journal, validation selection and epoch recovery."""
import argparse
import csv
import fcntl
import hashlib
import math
import os
import random
import time

import numpy as np
import torch

from common3d import SEEDS, EDGE_NAMES, REGION_NAMES, digest, read, run_dir
from point_data import PointFrames as FusionFrames
from fusion_data import OLD, P, epoch_draws
from paths import save as save_json
from geometry import COLUMNS
from config import utc, write_csv
from point_net import PointNet as FusionNet, signature
from train_semantic import (EPOCH_COLUMNS,cpu_weights,epoch_csv_row,evaluate,
                            prepare_steps,save_pt,weighted_sum)


def run(method,seed):
    assert method=="M"
    p = P
    tr=p['training']
    folder=run_dir(method,seed)
    sig = signature(method, seed)
    n,bs,updates=tr['epochs'],tr['batch_size'],tr['updates_per_epoch']
    assert (n,bs,updates)==(80,8,171)
    def live(phase,**kw):
        save_json(folder/'live.json',dict(phase=phase,utc=utc(),method=method,seed=seed,**kw))
    if (folder/'complete.json').exists():
        finished = read(folder/'complete.json')
        assert finished['signature'] == sig and finished['updates'] == 13680
        assert digest(folder/'best_validation.pt') == finished['best_sha256']
        return
    live('loading')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train,val = [FusionFrames(role, seed, method) for role in ('train','validation')]
    assert (train.size,val.size)==(1361,370)
    assert not {x['session'] for x in train.rows}.intersection(x['session'] for x in val.rows)
    model = FusionNet(method, seed)
    init=model.current.common_initialization()
    initial = read(OLD/'输入核验.json')['initial'][str(seed)]
    assert init == initial['shared'] and model.gate_initialization() == initial['gate']
    assert all(param.requires_grad for param in model.parameters())
    model.cuda()
    # Include all trainable point, decoder and temporal parameters in the second group.
    enc=list(model.current.backbone.parameters())
    ids={id(w) for w in enc}
    dec=[w for w in model.parameters() if id(w) not in ids]
    assert len(enc)+len(dec)==len(list(model.parameters()))
    peak=[tr['encoder_peak_lr'],tr['decoder_and_fusion_peak_lr']]
    opt=torch.optim.AdamW([dict(params=enc,lr=peak[0]),dict(params=dec,lr=peak[1])],
                          betas=tuple(tr['betas']),eps=tr['eps'],weight_decay=tr['weight_decay'])
    scaler=torch.cuda.amp.GradScaler(init_scale=64.)
    weights=torch.tensor(p['objective']['class_weights'],dtype=torch.float32,device='cuda')
    meta=dict(method=method,seed=seed,signature=sig,initial_common=init,train_frames=train.size,
              validation_frames=val.size,parameters=sum(w.numel() for w in model.parameters()),
              trainable_parameters=sum(w.numel() for w in model.parameters() if w.requires_grad),
              initial_gate=initial['gate'], history_train_frames=int(train.inputs['has_history'].sum()),gpu=torch.cuda.get_device_name(0))
    save_json(folder/'run.json',meta)
    history=[]
    selected=None
    best_epoch,best_miou=0,-1.
    ckpt=folder/'last.pt'
    groups={'图像编码器':model.current.backbone, '解码器':model.current.decoder,
            '雷达分支':model.radar, '前帧概率门':model.gate}
    initial_params={k:torch.cat([v.detach().flatten().cpu() for v in sub.parameters()]) for k,sub in groups.items()}
    gradient_groups = {
        "实测点": (model.radar.center.weight, (*COLUMNS[:25], *REGION_NAMES)),
        "三维实测边": (model.radar.edge_mlp[0].weight, EDGE_NAMES),
        "投影地表与分来源补深度": (model.radar.image[0].weight,
            (*[f"point_{i}" for i in range(32)], "measured_fraction", *COLUMNS[25:]))
    }
    observed_grad = {name: np.zeros(len(fields)) for name, (_, fields) in gradient_groups.items()}
    if ckpt.exists():
        ck=torch.load(ckpt,map_location='cpu',weights_only=True)
        assert (ck['signature'],ck['method'],ck['seed'])==(sig,method,seed)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler'])
        history,selected,best_epoch,best_miou=ck['history'],ck['best_model'],ck['best_epoch'],ck['best_miou']
        del ck
        assert [r['epoch'] for r in history]==list(range(1,len(history)+1))
    def publish():
        write_csv(folder/'epochs.csv',EPOCH_COLUMNS,[epoch_csv_row(r) for r in history])
        save_json(folder/'history.json',dict(epochs=history,best_miou=best_miou,best_epoch=best_epoch))
    def save_best():
        save_pt(folder/'best_validation.pt',dict(**meta,epoch=best_epoch,model=selected,miou=best_miou))
    if history:
        save_best()
    publish()
    steps=folder/'steps.csv'
    prepare_steps(steps,len(history)*updates)
    with steps.open('a',newline='') as stream:
        journal=csv.writer(stream)
        for epoch in range(len(history)+1,n+1):
            model.train()
            order,augment=epoch_draws(seed,epoch,train.size,p)
            torch.manual_seed(seed+10000*epoch)
            torch.cuda.manual_seed_all(seed+10000*epoch)
            numerator,denom,seen,retries=0.,0.,0,0
            start=time.perf_counter()
            for b,begin in enumerate(range(0,train.size,bs),1):
                indices=order[begin:begin+bs]
                update=(epoch-1)*updates+b
                factor=(update/updates if update<=updates else
                        .1+.9*(1+math.cos(math.pi*(update-updates)/((n-1)*updates)))/2)
                lr=[v*factor for v in peak]
                for group,rate in zip(opt.param_groups,lr):
                    group['lr']=rate
                data=train.batch(indices,augment)
                mass=float(train.class_mass[indices].sum())
                for attempt in range(8):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type='cuda',dtype=torch.float16):
                        loss=weighted_sum(model(data),data['sem'],weights)/mass
                    value=float(loss.detach())
                    if not math.isfinite(value):
                        raise FloatingPointError(('nonfinite loss',epoch,b))
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    if epoch == 1:
                        for group_name, (param, _) in gradient_groups.items():
                            axes = tuple(i for i in range(param.ndim) if i != 1)
                            grad = param.grad.detach().abs().amax(axes).cpu().numpy()
                            if np.isfinite(grad).all():
                                observed_grad[group_name] = np.maximum(observed_grad[group_name], grad)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),tr['gradient_clip_l2'])
                    old=scaler.get_scale()
                    scaler.step(opt)
                    scaler.update()
                    if scaler.get_scale()>=old:
                        break
                    retries+=1
                else:
                    raise FloatingPointError(('eight overflows',epoch,b))
                seen+=len(indices)
                numerator+=value*mass
                denom+=mass
                journal.writerow([utc(),epoch,b,update,len(indices),seen,value,numerator/denom,*lr,attempt])
                stream.flush()
                if b==1 or b%10==0 or b==updates:
                    live('training',epoch=epoch,batch=b,update=update,seen=seen,batch_loss=value,
                         train_loss_so_far=numerator/denom)
            os.fsync(stream.fileno())
            assert seen==train.size and math.isclose(denom,train.class_mass.sum(),rel_tol=1e-10)
            fit=time.perf_counter()-start
            live('validating',epoch=epoch,batch=updates,update=update,seen=seen,train_loss_so_far=numerator/denom)
            now=time.perf_counter()
            v=evaluate(model,val,bs,weights)
            entry=dict(epoch=epoch,updates=update,train_frames=seen,train_loss=numerator/denom,
                       validation=v,lr=lr,fit_seconds=fit,validation_seconds=time.perf_counter()-now,
                       overflow_retries=retries,utc=utc(),order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                       augmentation_sha256=hashlib.sha256(augment.tobytes()).hexdigest())
            history.append(entry)
            if epoch==1:
                channel_check = {name: dict(zip(fields, observed_grad[name].tolist()))
                                 for name, (_, fields) in gradient_groups.items()}
                assert all((values > 0).all() for values in observed_grad.values()), channel_check
                save_json(folder/'雷达逐通道梯度.json',channel_check)
                changes={}
                for key,sub in groups.items():
                    current=torch.cat([v.detach().flatten().cpu() for v in sub.parameters()])
                    diff=(current-initial_params[key]).abs()
                    changes[key]={'parameters':diff.numel(),'changed':int((diff>0).sum()),'max_abs':float(diff.max())}
                    assert changes[key]['changed']>0
                save_json(folder/'整网首轮参数核验.json',changes)
            this=cpu_weights(model)
            improved=v['miou']>best_miou
            if improved:
                selected,best_epoch,best_miou=this,epoch,v['miou']
            save_pt(ckpt,dict(**meta,history=history,model=this,best_model=selected,best_epoch=best_epoch,
                              best_miou=best_miou,optimizer=opt.state_dict(),scaler=scaler.state_dict()))
            if improved:
                save_best()
            publish()
            print(f"{utc()} {method} {seed} epoch {epoch:02}/80 train={entry['train_loss']:.5f} "
                  f"val={v['loss']:.5f} mIoU={v['miou']:.5f}",flush=True)
    assert len(history)==n and history[-1]['updates']==13680
    save_pt(folder/'final_weights.pt',dict(**meta,epoch=n,model=cpu_weights(model)))
    best=torch.load(folder/'best_validation.pt',map_location='cpu',weights_only=True)
    assert best['epoch']==best_epoch and best['signature']==sig
    model.load_state_dict(best['model'])
    check=evaluate(model,val,bs,weights)
    ref=history[best_epoch-1]['validation']
    assert check['confusion']==ref['confusion'] and abs(check['loss']-ref['loss'])<1e-5
    save_json(folder/'complete.json',dict(**meta,epochs=n,updates=n*updates,best_epoch=best_epoch,
              best_miou=best_miou,best_sha256=digest(folder/'best_validation.pt'),
              final_sha256=digest(folder/'final_weights.pt'),utc=utc()))
    live('complete',epoch=n,batch=updates,update=n*updates)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=('M',))
    parser.add_argument('seed',type=int,choices=SEEDS)
    args=parser.parse_args()
    run_dir(args.method, args.seed).mkdir(parents=True, exist_ok=True)
    with (run_dir(args.method,args.seed)/'.train.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.method,args.seed)
