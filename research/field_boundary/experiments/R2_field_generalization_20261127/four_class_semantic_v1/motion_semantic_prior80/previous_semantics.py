"""Evaluate each frozen epoch-80 RGB predictor on earlier images only. No labels are opened."""
import fcntl
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import cv2

from experiment import BASE,HERE,ROOT,SEEDS,contract,digest,manifest,prepare_dir,read,save_json,teacher_file
from semantic_model import FourClassNet


@torch.inference_mode()
def prepare_seed(seed,protocol,lock):
    old = BASE/'rgb'/f'seed_{seed}'
    source = old/'final_weights.pt'
    ck_hash = digest(source)
    assert read(old/'complete.json')['final_sha256']==ck_hash
    model = FourClassNet('rgb',seed,protocol)
    ck = torch.load(source,weights_only=True,map_location='cpu')
    assert ck['epoch']==80 and ck['seed']==seed
    model.load_state_dict(ck['model'])
    model.cuda().eval()
    samples = (ROOT/protocol['data']['sample_root']).resolve()
    for role in ('train','validation','test'):
        rows = manifest(role,protocol,lock)
        dst = teacher_file(seed,role)
        info = dst.with_suffix('.json')
        fp = dict(teacher_sha256=ck_hash,manifest_sha256=digest(ROOT/(role+'.jsonl')),
                  predictor_code=digest(HERE/'previous_semantics.py'),seed=seed,role=role,epoch=80)
        if dst.exists() and info.exists():
            cached = read(info)
            if all(cached[k]==v for k,v in fp.items()) and digest(dst)==cached['sha256']:
                continue
        temp = dst.with_suffix('.part.npy')
        result = np.lib.format.open_memmap(temp,mode='w+',dtype=np.float16,shape=(len(rows),4,80,104))
        result[:] = 0.
        indices = [i for i,r in enumerate(rows) if r['previous_camera_stamp_ns'] is not None]
        def prior(i):
            image = cv2.imread(str(samples/rows[i]['frame_dir']/'previous.png'),cv2.IMREAD_COLOR)
            assert image is not None and image.shape==(1240,1624,3)
            canvas = np.zeros((320,416,3),np.uint8)
            canvas[1:319] = cv2.resize(image,(416,318),interpolation=cv2.INTER_AREA)[:,:,::-1]
            return canvas
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0,len(indices),12):
                ids = indices[start:start+12]
                rgb = torch.from_numpy(np.stack(list(pool.map(prior,ids)))).cuda().float().div_(255.)
                with torch.autocast(device_type='cuda',dtype=torch.float16):
                    layers=model.backbone((rgb.permute(0,3,1,2)-model.mean)/model.std,
                                           output_hidden_states=True,return_dict=True).hidden_states
                    logits,_,_=model.decoder(layers,{})
                assert torch.isfinite(logits).all()
                result[ids] = logits.half().cpu().numpy()
        result.flush()
        del result
        os.replace(temp,dst)
        save_json(info,dict(**fp,sha256=digest(dst),usable_previous=len(indices),rows=len(rows)))
        print('previous predictions',seed,role,len(indices),'of',len(rows),flush=True)


if __name__=='__main__':
    prepare_dir()
    with (HERE/'.teacher.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        protocol,lock=contract()
        for seed in SEEDS:
            prepare_seed(seed,protocol,lock)
