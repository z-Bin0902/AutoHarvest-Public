"""Bounded human-supervised adaptation of EfficientSAM3's native semantic head.

Uses four fixed text prompts and the existing semantic_seg output. This is a
closed agricultural class readout, not the old nine-prompt instance-mask union.
Unknown human pixels never enter the loss. Only frozen image/text backbones are
cached; grounding and semantic outputs use the unmodified native forward.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from .agriculture import (NAMES, UNKNOWN, TAXONOMY, confusion, scores,
    resolve, sha256, write_json)
from .finetune import COLORS, validate_selection

TRAIN_PREFIXES = ('segmentation_head.pixel_decoder.',
                  'segmentation_head.cross_attend_prompt.',
                  'segmentation_head.cross_attn_norm.',
                  'segmentation_head.semantic_seg_head.')

def read_plan(path):
    plan=json.loads(Path(path).read_text())
    manifest=Path(plan['source_manifest'])
    if sha256(manifest)!=plan['source_manifest_sha256']:
        raise ValueError('human manifest changed')
    if plan['taxonomy_id']!=TAXONOMY or plan['class_names']!=NAMES:
        raise ValueError('four-class contract mismatch')
    if len(plan['prompts'])!=4 or plan['confidence_threshold']!=.5:
        raise ValueError('fixed four prompts and threshold required')
    code=('import json,sys;sys.path.insert(0,sys.argv[1]);'
          'from autohar_segformer.agriculture import load_manifest;'
          'print(json.dumps(load_manifest(sys.argv[2])))')
    data,audit=json.loads(subprocess.check_output(['/usr/bin/python3','-c',code,
        str(Path(__file__).resolve().parents[1]),str(manifest)],text=True))
    samples=validate_selection(data,plan)
    return plan,manifest,samples,audit

def to_device(value,device):
    import torch
    if isinstance(value,torch.Tensor): return value.detach().to(device)
    if isinstance(value,list): return [to_device(v,device) for v in value]
    if isinstance(value,dict): return {k:to_device(v,device) for k,v in value.items()}
    return value

def parameter_hash(model,trainable):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        if name.startswith(TRAIN_PREFIXES)==trainable:
            h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class NativeSemanticSAM:
    def __init__(self,plan,checkpoint=None):
        sys.path.insert(0,plan['source_code'])
        import torch
        from sam3.model_builder import build_efficientsam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model.data_misc import FindStage
        torch.set_num_threads(2)
        if not torch.cuda.is_available(): raise RuntimeError('existing Jetson CUDA required')
        base=Path(plan['base_checkpoint'])
        if sha256(base)!=plan['base_checkpoint_sha256']: raise ValueError('base weight changed')
        self.plan=plan
        self.model=build_efficientsam3_image_model(
            bpe_path=str(Path(plan['source_code'])/'sam3/assets/bpe_simple_vocab_16e6.txt.gz'),
            device='cpu',backbone_type='efficientvit',model_name='b1',
            text_encoder_type='MobileCLIP-S0',text_encoder_context_length=16,
            checkpoint_path=None,load_from_HF=False,enable_inst_interactivity=False)
        state=torch.load(checkpoint or base,map_location='cpu',weights_only=True)
        self.model.load_state_dict(state['model'],strict=True)
        self.loaded_tensors=len(state['model']); del state
        self.model.eval().to('cuda')
        for name,p in self.model.named_parameters(): p.requires_grad_(name.startswith(TRAIN_PREFIXES))
        self.processor=Sam3Processor(self.model,resolution=plan['image_resolution'],device='cuda')
        self.stage=FindStage(img_ids=torch.zeros(4,dtype=torch.long,device='cuda'),
            text_ids=torch.arange(4,device='cuda'),input_boxes=None,input_boxes_mask=None,
            input_boxes_label=None,input_points=None,input_points_mask=None)
        with torch.no_grad():
            self.text=self.model.backbone.forward_text(plan['prompts'],device='cuda')
        self.geometry=self.model._get_dummy_prompt(num_prompts=4)

    def encode(self,image):
        import torch
        from torchvision.transforms.v2.functional import to_image
        with torch.no_grad():
            tensor=self.processor.transform(to_image(image).to('cuda')).unsqueeze(0)
            backbone=self.model.backbone.forward_image(tensor)
            backbone.update(self.text)
        return backbone

    def semantic_logits(self,features):
        out=self.model.forward_grounding(backbone_out=dict(features),find_input=self.stage,
            find_target=None,geometric_prompt=self.geometry)
        return out['semantic_seg'][:,0].unsqueeze(0)

def target_at_size(mask,shape,device='cuda'):
    import torch
    nearest=getattr(Image,'Resampling',Image).NEAREST
    resized=np.array(Image.fromarray(mask.astype(np.uint16)).resize((shape[1],shape[0]),nearest),dtype=np.int64)
    resized[resized==UNKNOWN]=255
    return torch.from_numpy(resized).unsqueeze(0).to(device)

def masked_loss(logits,target,weights=None):
    import torch.nn.functional as F
    if not (target!=255).any(): raise ValueError('no human-labelled pixels')
    return F.cross_entropy(logits,target,weight=weights,ignore_index=255)

def load_pair(sample,manifest):
    rgb=Image.open(resolve(manifest.parent,sample['image'])).convert('RGB')
    truth=np.array(Image.open(resolve(manifest.parent,sample['mask'])),dtype=np.uint16)
    return rgb,truth

def probe(args):
    import torch
    if args.output.exists(): raise FileExistsError('choose a new probe output')
    plan,manifest,samples,audit=read_plan(args.plan)
    torch.manual_seed(plan['training']['seed']); torch.cuda.manual_seed_all(plan['training']['seed'])
    runtime=NativeSemanticSAM(plan); model=runtime.model
    sid=plan['probe_sample_id']
    if sid not in plan['train_ids']: raise ValueError('probe must use training data only')
    rgb,truth=load_pair(samples[sid],manifest)
    frozen=parameter_hash(model,False); before=parameter_hash(model,True)
    torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
    features=runtime.encode(rgb)
    logits=runtime.semantic_logits(features); logits.retain_grad()
    target=target_at_size(truth,logits.shape[-2:])
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=plan['training']['lr'],weight_decay=.01)
    loss=masked_loss(logits,target)
    if not torch.isfinite(loss): raise FloatingPointError('nonfinite probe loss')
    loss.backward()
    ignored_gradient=logits.grad.permute(0,2,3,1)[target==255]
    assert torch.count_nonzero(ignored_gradient)==0
    active=[name for name,p in model.named_parameters() if p.grad is not None and torch.count_nonzero(p.grad)>0]
    assert active and all(name.startswith(TRAIN_PREFIXES) for name in active)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    optimizer.step(); torch.cuda.synchronize()
    assert parameter_hash(model,False)==frozen
    assert parameter_hash(model,True)!=before
    report={'passed':True,'sample_id':sid,
        'forward_path':'unmodified native forward_grounding semantic_seg output',
        'loss':float(loss.detach()),'gradient_norm':float(norm),'ignored_gradient_zero':True,
        'frozen_state_unchanged':True,'native_head_state_updated':True,
        'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'total_parameters':sum(p.numel() for p in model.parameters()),
        'nonzero_gradient_parameter_names':active,'output_shape':list(logits.shape),
        'cuda_peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,
        'seconds':time.perf_counter()-start,'probe_weights_saved':False,'label_audit':audit}
    args.output.mkdir(parents=True); write_json(args.output/'report.json',report)
    print(json.dumps(report),flush=True)

def train(args):
    import torch
    if args.output.exists(): raise FileExistsError('choose a new training directory')
    plan,manifest,samples,audit=read_plan(args.plan)
    checkpoint_dir=Path(plan['checkpoint_directory'])
    if checkpoint_dir.exists(): raise FileExistsError('checkpoint already exists')
    proof=json.loads(args.probe_report.read_text())
    if not (proof['passed'] and proof['ignored_gradient_zero'] and proof['frozen_state_unchanged']):
        raise ValueError('native-forward GPU probe must pass before training')
    cfg=plan['training']
    if not 1<=cfg['steps']<=1000 or cfg['batch_size_images']!=1:
        raise ValueError('bounded single-image trial required')
    torch.manual_seed(cfg['seed']); torch.cuda.manual_seed_all(cfg['seed'])
    torch.backends.cudnn.benchmark=False
    rng=random.Random(cfg['seed'])
    runtime=NativeSemanticSAM(plan); model=runtime.model
    before_frozen=parameter_hash(model,False); before_head=parameter_hash(model,True)
    params=[p for p in model.parameters() if p.requires_grad]
    initial={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    cache={}; counts=np.zeros(4,dtype=np.int64)
    shape=proof['output_shape'][-2:]
    args.output.mkdir(parents=True)
    write_json(args.output/'plan.json',plan); write_json(args.output/'label_audit.json',audit)
    torch.cuda.reset_peak_memory_stats(); cache_start=time.perf_counter()
    for sid in plan['train_ids']:
        rgb,truth=load_pair(samples[sid],manifest)
        features=to_device(runtime.encode(rgb),'cpu')
        target=target_at_size(truth,shape,device='cpu')
        valid=target.numpy(); counts+=np.bincount(valid[valid!=255],minlength=4)
        cache[sid]=(features,target)
        print(json.dumps({'cached_training_image':sid}),flush=True)
    if not (counts>0).all(): raise ValueError('all four classes need human support')
    cache_seconds=time.perf_counter()-cache_start
    weights=np.clip(np.sqrt(counts.sum()/(4*counts)),.5,3); weights/=weights.mean()
    loss_weights=torch.tensor(weights,dtype=torch.float32,device='cuda')
    optimizer=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    report={'status':'RUNNING','plan':plan,'plan_sha256':sha256(args.plan),
        'runner_sha256':sha256(Path(__file__)),'torch_version':str(torch.__version__),
        'trainable_parameters':sum(p.numel() for p in params),
        'total_parameters':sum(p.numel() for p in model.parameters()),
        'trainable_parameter_names':list(initial),'loss_class_weights':weights.tolist(),
        'training_class_pixels_at_output_size':counts.tolist(),'cache_seconds':cache_seconds,
        'frozen_state_hash_before':before_frozen,'head_state_hash_before':before_head,
        'validation_used_for_selection':False,'external_unknown_id':UNKNOWN,'loss_ignore_id':255,
        'forward_path':'unmodified native SAM forward_grounding semantic_seg',
        'baseline_readout_changed_from_historical_instance_union':True,
        'source_model_unchanged':True,'probe_checkpoint_reused':False}
    write_json(args.output/'training_report.json',report)
    queue=[]; exposures=Counter(); losses=[]; torch.cuda.synchronize(); start=time.perf_counter()
    with (args.output/'loss.jsonl').open('x') as log:
        for step in range(1,cfg['steps']+1):
            if not queue:
                queue=list(plan['train_ids']); rng.shuffle(queue)
            sid=queue.pop(); exposures[sid]+=1
            features=to_device(cache[sid][0],'cuda'); target=cache[sid][1].to('cuda')
            warmup=cfg['warmup_steps']
            factor=step/max(warmup,1) if step<=warmup else .1+.9*(1-(step-warmup)/max(1,cfg['steps']-warmup))**.9
            optimizer.param_groups[0]['lr']=cfg['lr']*factor
            optimizer.zero_grad(set_to_none=True)
            logits=runtime.semantic_logits(features)
            if list(logits.shape[-2:])!=shape: raise ValueError('native output shape changed')
            if step==1: logits.retain_grad()
            loss=masked_loss(logits,target,loss_weights)
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite training loss')
            loss.backward()
            if step==1:
                assert torch.count_nonzero(logits.grad.permute(0,2,3,1)[target==255])==0
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                report['ignored_output_gradient_zero']=True
            norm=torch.nn.utils.clip_grad_norm_(params,cfg['gradient_clip'],error_if_nonfinite=True)
            optimizer.step()
            row={'step':step,'sample_id':sid,'loss':float(loss.detach()),'gradient_norm_before_clip':float(norm),
                'lr':optimizer.param_groups[0]['lr'],'elapsed_s':time.perf_counter()-start}
            losses.append(row['loss']); log.write(json.dumps(row)+'\n')
            if step==1 or step%10==0 or step==cfg['steps']:
                log.flush(); print(json.dumps(row),flush=True)
            del logits,loss,features,target
    torch.cuda.synchronize()
    report.update(status='COMPLETE',optimizer_steps=cfg['steps'],training_seconds=time.perf_counter()-start,
        training_sample_exposures=dict(exposures),loss_first_20_mean=float(np.mean(losses[:20])),
        loss_last_20_mean=float(np.mean(losses[-20:])),cuda_peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
        frozen_state_hash_after=parameter_hash(model,False),head_state_hash_after=parameter_hash(model,True))
    assert report['frozen_state_hash_after']==before_frozen
    assert report['head_state_hash_after']!=before_head
    assert sha256(Path(plan['base_checkpoint']))==plan['base_checkpoint_sha256']
    assert sha256(manifest)==plan['source_manifest_sha256']
    report['parameter_max_abs_updates']={n:float((p.detach().cpu()-initial[n]).abs().max())
        for n,p in model.named_parameters() if p.requires_grad}
    report['frozen_state_unchanged']=True
    checkpoint_dir.mkdir(parents=True)
    weight=checkpoint_dir/'efficientsam3_agriculture.pt'
    torch.save({'model':{k:v.detach().cpu() for k,v in model.state_dict().items()}},weight)
    report['checkpoint']=str(weight); report['checkpoint_sha256']=sha256(weight)
    write_json(checkpoint_dir/'training_manifest.json',report)
    write_json(args.output/'training_report.json',report)
    print(json.dumps({'training_complete':True,'checkpoint':str(weight),'seconds':report['training_seconds']}),flush=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['probe','train'])
    ap.add_argument('--plan',type=Path,required=True); ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--probe-report',type=Path)
    args=ap.parse_args(); {'probe':probe,'train':train}[args.action](args)

if __name__=='__main__': main()
