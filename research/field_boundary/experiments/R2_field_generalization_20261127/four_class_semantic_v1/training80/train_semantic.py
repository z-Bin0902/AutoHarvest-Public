"""Train one run, exposing each genuine optimizer step and each full validation pass."""
import argparse
import csv
import fcntl
import hashlib
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from files import OUT, ROOT, PROTOCOL, contract, digest, read, run_folder, save_json, utc, write_csv
from semantic_data import Frames
from semantic_model import FourClassNet

STEP_COLUMNS = ['utc','epoch','batch','update','frames_in_batch','frames_this_epoch',
                'batch_loss','epoch_loss_so_far','lr_encoder','lr_decoder','overflow_retries']
EPOCH_COLUMNS = ['epoch','updates','train_frames','validation_frames','train_loss','validation_loss',
                 'miou','iou_unharvested','iou_road','iou_harvested','iou_nontraversable',
                 'lr_encoder','lr_decoder','fit_seconds','validation_seconds','overflow_retries','utc']

def epoch_csv_row(row):
    val = row['validation']
    values = [row['epoch'],row['updates'],row['train_frames'],val['frames'],row['train_loss'],val['loss'],
              val['miou'],*val['iou'],*row['lr'],row['fit_seconds'],row['validation_seconds'],row['overflow_retries'],row['utc']]
    return dict(zip(EPOCH_COLUMNS,values))

def metric(cm):
    union = cm.sum(0) + cm.sum(1) - cm.diagonal()
    iou = [float(cm[i,i] / u) if u else None for i,u in enumerate(union)]
    return iou, float(np.mean([v for v in iou if v is not None]))

def weighted_sum(logits, sem, weights):
    return F.cross_entropy(logits, sem.long(), weight=weights, ignore_index=255, reduction='sum')

@torch.inference_mode()
def evaluate(model, frames, batch_size, weights):
    model.eval()
    by_session = {}
    numerator = 0.
    mass = float(frames.class_mass.sum())
    for start in range(0, frames.size, batch_size):
        indices = np.arange(start, min(start+batch_size, frames.size))
        batch = frames.batch(indices)
        with torch.autocast(device_type='cuda', dtype=torch.float16):
            logits = model(batch)
            numerator += float(weighted_sum(logits, batch['sem'], weights))
        pred = logits.argmax(1).byte().cpu().numpy()
        for idx, inferred in zip(indices, pred):
            truth = frames.labels[idx]
            # Ignored pixels are encoded above bin 15 and are excluded from the matrix.
            keys = truth.astype(np.int32).ravel() * 4 + inferred.ravel()
            cm = np.bincount(keys, minlength=16)[:16].reshape(4,4)
            session = frames.rows[idx]['session']
            if session not in by_session:
                by_session[session] = np.zeros((4,4), dtype=np.int64)
            by_session[session] += cm
    total = sum(by_session.values())
    assert np.array_equal(total.sum(1), frames.counts.sum(0))
    iou, miou = metric(total)
    assert math.isfinite(numerator / mass) and 0. <= miou <= 1.
    return {'frames':frames.size, 'loss':numerator/mass, 'miou':miou, 'iou':iou,
            'confusion':total.tolist(), 'session_confusion':{k:v.tolist() for k,v in by_session.items()}}

def epoch_draws(seed, epoch, size, protocol):
    order = np.random.default_rng(np.random.SeedSequence([seed, epoch, 41])).permutation(size)
    aug = protocol['training']['augmentation']
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 73]))
    apply = rng.random(size) < aug['probability']
    a = np.where(apply, rng.uniform(*aug['contrast_range'], size=size), 1.)
    b = np.where(apply, rng.uniform(*aug['brightness_offset_range'], size=size), 0.)
    params = np.column_stack((a,b)).astype(np.float32)
    assert np.array_equal(np.sort(order), np.arange(size))
    return order, params

def save_pt(path, obj):
    tmp = path.with_suffix('.part.pt')
    torch.save(obj, tmp)
    os.replace(tmp, path)

def cpu_weights(model):
    return {k:v.detach().to('cpu', copy=True) for k,v in model.state_dict().items()}

def prepare_steps(path, committed):
    if path.exists():
        with path.open(newline='') as f:
            rows = list(csv.DictReader(f))
        if len(rows) < committed:
            raise ValueError('The checkpoint is ahead of its step journal')
        assert all(int(r['update']) == i for i,r in enumerate(rows[:committed],1))
        if len(rows) != committed:
            write_csv(path, STEP_COLUMNS, rows[:committed])
    elif committed:
        raise FileNotFoundError(path)
    else:
        write_csv(path, STEP_COLUMNS, [])

def code_signature(protocol_hash):
    paths = [OUT/'files.py', OUT/'semantic_data.py', OUT/'semantic_model.py', Path(__file__),
             ROOT.parent/'code/paper_model.py', ROOT.parent/'code/prepare_cache.py']
    return {'protocol':protocol_hash, 'code':{p.name:digest(p) for p in paths}}

def run(method, seed, path):
    protocol, lock = contract()
    training = protocol['training']
    assert method in protocol['design']['main_comparison'] and seed in training['seeds']
    signature = code_signature(digest(PROTOCOL))
    maximum = training['epochs']
    updates = training['updates_per_epoch']
    batch_size = training['batch_size']
    p_hash = signature['protocol']
    if (path/'complete.json').is_file():
        complete = read(path/'complete.json')
        assert complete['signature'] == signature and complete['updates'] == maximum*updates
        return
    def live(phase, **values):
        save_json(path/'live.json', {'method':method,'seed':seed,'phase':phase,'utc':utc(),**values})
    live('loading')
    print(utc(), method, seed, 'loading training and southern validation', flush=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    train = Frames('train', method, protocol, lock)
    val = Frames('validation', method, protocol, lock)
    assert math.ceil(train.size/batch_size) == updates and maximum*updates == training['successful_updates_per_run']
    assert {r['session'] for r in train.rows}.isdisjoint(r['session'] for r in val.rows)
    model = FourClassNet(method, seed, protocol)
    init_hash = model.common_initialization()
    model.cuda()
    weights = torch.tensor(protocol['objective']['class_weights'], dtype=torch.float32, device='cuda')
    peak = [training['encoder_peak_lr'], training['decoder_and_fusion_peak_lr']]
    opt = torch.optim.AdamW([{'params':model.backbone.parameters(),'lr':peak[0]},
                             {'params':model.decoder.parameters(),'lr':peak[1]}],
                            betas=tuple(training['betas']), eps=training['eps'], weight_decay=training['weight_decay'])
    scaler = torch.cuda.amp.GradScaler(init_scale=64.)
    params = list(model.parameters())
    history, best_weights, best_epoch, best_miou = [], None, 0, -1.
    ckpt = path/'last.pt'
    if ckpt.is_file():
        c = torch.load(ckpt, map_location='cpu', weights_only=True)
        assert (c['signature'],c['method'],c['seed'],c['initial_common']) == (signature,method,seed,init_hash)
        model.load_state_dict(c['model']); opt.load_state_dict(c['optimizer']); scaler.load_state_dict(c['scaler'])
        history,best_weights,best_epoch,best_miou = c['history'],c['best_model'],c['best_epoch'],c['best_miou']
        del c
        assert [r['epoch'] for r in history] == list(range(1,len(history)+1))
    meta = dict(method=method,seed=seed,signature=signature,initial_common=init_hash,
                gpu=torch.cuda.get_device_name(0),output_classes=4,train_frames=train.size,validation_frames=val.size)
    save_json(path/'run.json',meta)
    def publish():
        save_json(path/'history.json',{**meta,'epochs':history,'best_epoch':best_epoch,'best_miou':best_miou})
        write_csv(path/'epochs.csv',EPOCH_COLUMNS,[epoch_csv_row(r) for r in history])
    def publish_best():
        save_pt(path/'best_validation.pt',dict(**meta,epoch=best_epoch,miou=best_miou,model=best_weights))
    if history:
        publish_best()
    publish()
    step_path = path/'steps.csv'
    prepare_steps(step_path, len(history)*updates)
    with step_path.open('a', newline='') as stream:
        log = csv.writer(stream)
        for epoch in range(len(history)+1,maximum+1):
            order, augment = epoch_draws(seed,epoch,train.size,protocol)
            torch.manual_seed(seed+10000*epoch)
            torch.cuda.manual_seed_all(seed+10000*epoch)
            model.train()
            start = time.perf_counter()
            sum_nll = sum_mass = 0.
            seen = retried = 0
            for b,pos in enumerate(range(0,train.size,batch_size),1):
                indices = order[pos:pos+batch_size]
                update = (epoch-1)*updates+b
                if update <= updates:
                    factor = update/updates
                else:
                    t = (update-updates)/((maximum-1)*updates)
                    factor = .1 + .9*(1+math.cos(math.pi*t))/2
                lr = [x*factor for x in peak]
                for group, rate in zip(opt.param_groups,lr):
                    group['lr'] = rate
                batch = train.batch(indices,augment)
                mass = float(train.class_mass[indices].sum())
                for attempt in range(8):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type='cuda',dtype=torch.float16):
                        loss = weighted_sum(model(batch),batch['sem'],weights) / mass
                    value = float(loss.detach())
                    if not math.isfinite(value):
                        raise FloatingPointError((method,seed,epoch,b,'nonfinite loss'))
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params,training['gradient_clip_l2'])
                    prior = scaler.get_scale()
                    scaler.step(opt); scaler.update()
                    if scaler.get_scale() >= prior:
                        break
                    retried += 1
                else:
                    raise FloatingPointError((method,seed,epoch,b,'repeated gradient overflow'))
                seen += len(indices)
                sum_nll += value*mass; sum_mass += mass
                log.writerow([utc(),epoch,b,update,len(indices),seen,value,sum_nll/sum_mass,*lr,attempt])
                if b == 1 or b % 10 == 0 or b == updates:
                    stream.flush()
                    live('training',epoch=epoch,batch=b,update=update,seen=seen,batch_loss=value,
                         train_loss_so_far=sum_nll/sum_mass,lr_encoder=lr[0],lr_decoder=lr[1])
            os.fsync(stream.fileno())
            assert seen == train.size and math.isclose(sum_mass,train.class_mass.sum(),rel_tol=1.e-10)
            fit_seconds = time.perf_counter()-start
            live('validating',epoch=epoch,batch=updates,update=update,seen=seen,train_loss_so_far=sum_nll/sum_mass)
            just = time.perf_counter()
            v = evaluate(model,val,batch_size,weights)
            row = dict(epoch=epoch,updates=update,train_frames=seen,train_loss=sum_nll/sum_mass,validation=v,
                       lr=lr,fit_seconds=fit_seconds,validation_seconds=time.perf_counter()-just,
                       overflow_retries=retried,utc=utc(),order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                       augmentation_sha256=hashlib.sha256(augment.tobytes()).hexdigest())
            history.append(row)
            improved = v['miou'] > best_miou
            current = cpu_weights(model)
            if improved:
                best_weights,best_epoch,best_miou = current,epoch,v['miou']
            save_pt(ckpt,dict(**meta,history=history,model=current,optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                              best_model=best_weights,best_epoch=best_epoch,best_miou=best_miou))
            if improved:
                publish_best()
            publish()
            print(f"{utc()} {method} {seed} epoch {epoch:02}/{maximum} train={row['train_loss']:.5f} "
                  f"val={v['loss']:.5f} mIoU={v['miou']:.5f} IoU={v['iou']}",flush=True)
    assert len(history) == maximum and history[-1]['updates'] == training['successful_updates_per_run']
    save_pt(path/'final_weights.pt',dict(**meta,epoch=maximum,miou=history[-1]['validation']['miou'],model=cpu_weights(model)))
    # Reload the actual selected file and replay validation before declaring completion.
    saved = torch.load(path/'best_validation.pt',map_location='cpu',weights_only=True)
    assert saved['epoch'] == best_epoch and saved['signature'] == signature
    model.load_state_dict(saved['model']); replay = evaluate(model,val,batch_size,weights)
    recorded = history[best_epoch-1]['validation']
    assert replay['confusion'] == recorded['confusion'] and abs(replay['loss']-recorded['loss']) < 1.e-5
    save_json(path/'complete.json',dict(**meta,utc=utc(),epochs=maximum,updates=history[-1]['updates'],
              best_epoch=best_epoch,best_miou=best_miou,best_validated=replay,
              best_sha256=digest(path/'best_validation.pt'),final_sha256=digest(path/'final_weights.pt')))
    live('complete',epoch=maximum,update=training['successful_updates_per_run'],best_miou=best_miou)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('method'); parser.add_argument('seed',type=int)
    args = parser.parse_args()
    folder = run_folder(args.method,args.seed); folder.mkdir(parents=True,exist_ok=True)
    with (folder/'.run.lock').open('a') as lockfile:
        fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.method,args.seed,folder)
