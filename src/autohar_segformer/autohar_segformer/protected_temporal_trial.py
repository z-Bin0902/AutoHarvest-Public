"""Fixed protected A/P/T trial; immutable dark300 features and causal human supervision."""
import argparse
from collections import Counter
from dataclasses import asdict
import gc
import json
from pathlib import Path
import time
import traceback
import numpy as np
from PIL import Image
from . import temporal_trial as old
from .images import ImageGeometry, letterbox, restore_probabilities
from .agriculture import UNKNOWN, confusion, scores
ARMS=('single_frame_dark300','protected_adapter','protected_consistency_adapter')
SIZE,STEPS,BATCH,SEED=512,300,2,20260927
MODEL_SHA=old.MODEL_SHA
sha,write=old.sha256,old.write_json

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def content_mask(g):
    value=np.zeros((SIZE,SIZE),np.uint8)
    value[g['top']:g['top']+g['resized_h'],g['left']:g['left']+g['resized_w']]=1
    return value

def actual_history(current,history):
    if len(history)!=2:return []
    times=[current['header_ns']]+[f['header_ns'] for f in history]
    if not times[0]>times[1]>times[2] or times[0]-times[2]>250_000_000:return []
    if any(f['sequence_id']!=current['sequence_id'] or f['shape_hw']!=current['shape_hw'] for f in history):return []
    return history

def audit_inputs(args):
    data,previous=read(args.manifest),read(args.old_results/'cache/manifest.json')
    if data['status']!='COMPLETE' or previous['status']!='COMPLETE':raise ValueError('completed input manifests required')
    if previous['source_model_sha256']!=MODEL_SHA or sha(args.model/'model.safetensors')!=MODEL_SHA:raise ValueError('dark300 identity changed')
    if len(previous['frames'])!=198:raise ValueError('exact original 198-frame cache required')
    samples=data['samples']
    if Counter(s['split'] for s in samples)!={'train':23,'validation':6}:raise ValueError('original 23/6 split required')
    original=read(args.old_results.parent/'contexts/manifest.json');by_id={s['id']:s for s in original['samples']}
    if len({s['id'] for s in samples})!=29:raise ValueError('duplicate sample ID')
    identities={}
    for sample in samples:
        stripped={k:v for k,v in sample.items() if k not in ('consistency_previous','js_context_available')}
        if stripped!=by_id[sample['id']]:raise ValueError('original context record changed')
        if actual_history(sample['current'],sample['history'])!=sample['history']:raise ValueError('original causal window changed')
        frames=[sample['current']]+sample['history']
        if sample['split']=='train':
            pair=sample['consistency_previous']
            if pair['current']!=sample['history'][0] or pair['history'][0]!=sample['history'][1]:raise ValueError('not genuine preceding context')
            if sample['js_context_available']:
                if actual_history(pair['current'],pair['history'])!=pair['history']:raise ValueError('invalid t-3 window')
            elif len(pair['history'])!=1:raise ValueError('do not invent unavailable history')
            frames+=pair['history'][1:]
        for frame in frames:
            for key in [('time',frame['header_ns']),('rgb',frame['rgb_sha256'])]:
                if key in identities and identities[key]!=sample['split']:raise ValueError('cross-split context overlap')
                identities[key]=sample['split']
    return data,previous

def cpu_js_support(sample,cache,grid,valid,contents):
    import torch
    from torch.nn import functional as F
    from .temporal_constraints import warp_probabilities,js_support
    probs=[]
    for frame in (sample['current'],sample['history'][0]):
        _,logits=old.load_cache(cache['frames'][frame['image_sha256']])
        probs.append(F.interpolate(torch.from_numpy(logits),(SIZE,SIZE),mode='bilinear',align_corners=False).softmax(1))
    g=torch.from_numpy(grid[None]);active=probs[0].amax(1)<.9;previous_active=probs[1].amax(1)<.9
    warped_active=F.grid_sample(previous_active[:,None].float(),g,mode='bilinear',padding_mode='zeros',align_corners=True)[:,0]>0
    target_entry=cache['targets'][sample['id']]
    if sha(target_entry['file'])!=target_entry['sha256']:raise ValueError('training target cache changed')
    target=torch.from_numpy(np.load(target_entry['file'],allow_pickle=False)[None]).long()
    support=js_support(probs[0],warp_probabilities(probs[1],g),active,warped_active,torch.from_numpy(valid[None]),target)
    if not sample['js_context_available']:support=torch.zeros_like(support)
    reviewed=target!=255
    return dict(js_support_pixels=int(support.sum()),js_reviewed_support_pixels=int((support&reviewed).sum()),
                js_unreviewed_support_pixels=int((support&~reviewed).sum()),
                current_active_content_pixels=int((active&torch.from_numpy(contents[0][None].astype(bool))).sum()),
                previous_active_content_pixels=int((previous_active&torch.from_numpy(contents[1][None].astype(bool))).sum()))

def prepare_flow(args,data,cache):
    import cv2
    import torch
    from .continuity import estimate_flow,alignment,Settings
    if args.flow_cache.exists():raise FileExistsError('new flow output required')
    args.flow_cache.mkdir(parents=True);cv2.setNumThreads(1);torch.set_num_threads(2)
    rows=[];started=time.perf_counter()
    try:
        for sample in data['samples']:
            if sample['split']!='train':continue
            current,previous=sample['current'],sample['history'][0];canvases=[];contents=[]
            for frame in (current,previous):
                canvas,g=letterbox(old.checked_image(frame),SIZE,SIZE,tuple(cache['fill_rgb']))
                if asdict(g)!=cache['frames'][frame['image_sha256']]['geometry']:raise ValueError('flow/feature letterbox differs')
                canvases.append(canvas);contents.append(content_mask(asdict(g)))
            backward,forward=estimate_flow(*canvases);mx,my,geometric=alignment(backward,forward,Settings(fb_max_pixels=1.5))
            past_rgb=cv2.remap(canvases[1].astype(np.float32)/255.,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            photo=np.mean(np.abs(canvases[0].astype(np.float32)/255.-past_rgb),axis=-1)
            past_content=cv2.remap(contents[1].astype(np.float32),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            pg=cache['frames'][previous['image_sha256']]['geometry']
            continuous_inside=((mx>=pg['left'])&(mx<=pg['left']+pg['resized_w']-1)
                               &(my>=pg['top'])&(my<=pg['top']+pg['resized_h']-1))
            # Exact coordinate bounds complement OpenCV's quantized interpolation weights.
            content=(contents[0]>0)&(past_content>=.99999)&continuous_inside
            valid=geometric&content&(photo<=.10)
            grid=np.stack((2*mx/(SIZE-1)-1,2*my/(SIZE-1)-1),-1).astype(np.float32)
            if not np.isfinite(grid).all():raise FloatingPointError('nonfinite grid')
            path=args.flow_cache/(sample['id']+'.npz')
            np.savez_compressed(path,grid=grid,geometry_valid=valid.astype(np.uint8),content_current=contents[0],content_previous=contents[1])
            stats=cpu_js_support(sample,cache,grid,valid,contents)
            row=dict(sample_id=sample['id'],file=str(path),sha256=sha(path),current_image_sha256=current['image_sha256'],
                previous_image_sha256=previous['image_sha256'],current_header_ns=current['header_ns'],previous_header_ns=previous['header_ns'],
                content_pixels=int(contents[0].sum()),full_warp_content_pixels=int(content.sum()),
                flow_fb_supported_pixels=int((geometric&content).sum()),photometric_supported_pixels=int(((photo<=.10)&content).sum()),
                geometry_valid_pixels=int(valid.sum()),geometry_valid_fraction=float(valid.mean()),
                geometry_valid_content_fraction=float(valid.sum()/max(1,contents[0].sum())),
                js_context_available=bool(sample['js_context_available']),**stats)
            rows.append(row);print(json.dumps({'flow_prepared':sample['id'],'n':len(rows),'valid_pixels':int(valid.sum()),**stats}),flush=True)
        if len(rows)!=23:raise AssertionError('23 train flows required')
        report=dict(status='COMPLETE',frames=rows,contexts_manifest_sha256=sha(args.manifest),old_cache_manifest_sha256=sha(args.old_results/'cache/manifest.json'),
            direction='current to actual t-1',resolution=[512,512],grid_sample_align_corners=True,forward_backward_max_pixels=1.5,
            rgb_normalized_mean_absolute_max=.10,excludes_letterbox_padding=True,requires_full_warped_content_support=True,
            human_gt_use='only training-current GT veto for JS support audit',cpu_probability_support_audit=True,
            cuda_used=False,threshold_tuning=False,script_sha256=sha(__file__),elapsed_s=time.perf_counter()-started,opencv=cv2.__version__)
        write(args.flow_cache/'manifest.json',report);return report
    except BaseException as error:
        write(args.flow_cache/'failure.json',dict(status='FAILED',error=repr(error),traceback=traceback.format_exc()));raise

def get_flow(args):
    report=read(args.flow_cache/'manifest.json')
    if report['status']!='COMPLETE' or report['contexts_manifest_sha256']!=sha(args.manifest):raise ValueError('completed matching flow cache required')
    if report['old_cache_manifest_sha256']!=sha(args.old_results/'cache/manifest.json'):raise ValueError('parent cache changed')
    return report

def fixed_plan(args,data,cache,flow):
    package=Path(__file__).resolve().parent;train_ids=[s['id'] for s in data['samples'] if s['split']=='train']
    if old.batch_schedule(train_ids)!=read(args.old_results/'batch_schedule.json'):raise ValueError('original schedule differs')
    return dict(status='FIXED_BEFORE_TRAINING',methods=list(ARMS),contexts_manifest=str(args.manifest),contexts_manifest_sha256=sha(args.manifest),
        source_model=str(args.model),source_model_sha256=MODEL_SHA,old_cache_manifest_sha256=sha(args.old_results/'cache/manifest.json'),old_cache_frames=len(cache['frames']),
        new_feature_policy='only actual t-3; previous 198 feature files read-only',old_batch_schedule_sha256=sha(args.old_results/'batch_schedule.json'),
        flow_manifest_sha256=sha(args.flow_cache/'manifest.json'),sequence_manifest_sha256=sha(args.sequence_manifest),
        narrow_checks_sha256=sha(args.plan.parent/'narrow_checks.json'),
        source_code_sha256={n:sha(package/n) for n in ('protected_temporal_trial.py','temporal_constraints.py','temporal_attention.py','temporal_trial.py','images.py')},
        training=dict(steps_per_adapter=STEPS,batch_size=BATCH,seed=SEED,learning_rate=.001,weight_decay=.01,warmup_steps=10,gradient_clip=1.,final_lr_factor=.1,
            train_ids=train_ids,checkpoint_selection='fixed final step, no development selection',current_manual_ce=True,previous_manual_or_pseudo_ce=False,
            kl_coefficient=.1,kl_mask='own content AND active; normalize each frame then mean current/previous',js_coefficients={ARMS[1]:0.,ARMS[2]:.1},
            js_normalization='each pair then batch mean',js_both_sides_receive_gradients=True,history_missing_policy='baseline fallback; JS disabled',
            loss_weights=cache['loss_weights'],training_class_pixels=cache['training_class_pixels']),
        protection=dict(grid=[512,512],base_high_confidence_threshold=.9,active='base max<.9, including unknown',residual='upsample32to512 then tanh times1',
            exact_probability_preservation=True,output_unknown_threshold=.5,unknown_id=UNKNOWN,restoration='canonical nearest'),
        consistency=dict(direction='current to previous',align_corners=True,forward_backward_max_pixels=1.5,rgb_mean_absolute_max=.10,
            exclude_padding=True,warped_previous_active='bilinear>0',support='geometry AND (current active OR warped previous active)',
            reject_double_high_confidence_class_disagreement=True,human_gt_use='current reviewed GT only vetoes contradicting base classes'),
        validation_scope='six reused development checks; not independent accuracy',source_states_preserved=True,no_ros_defaults_changed=True)

def extend_cache(args,data,previous):
    import torch
    from .engine import SegformerPredictor
    from .agriculture import NAMES
    frames=dict(previous['frames']);added={}
    for sample in data['samples']:
        if sample['split']=='train' and sample['js_context_available']:
            for frame in sample['consistency_previous']['history']:
                if frame['image_sha256'] not in frames:added[frame['image_sha256']]=frame
    destination=args.output/'new_feature_cache';destination.mkdir();before=None;after=None
    if added:
        predictor=SegformerPredictor(str(args.model),confidence_threshold=.5)
        if [predictor.labels[i] for i in range(4)]!=NAMES or predictor.processor.do_reduce_labels:raise ValueError('four-class checkpoint required')
        model=predictor.model.eval().requires_grad_(False);before=old.state_digest(model);captured={}
        def capture(module,inputs):captured['feature']=torch.nn.functional.adaptive_avg_pool2d(inputs[0],(32,32)).detach()
        hook=model.decode_head.classifier.register_forward_pre_hook(capture)
        try:
            for index,(key,frame) in enumerate(added.items()):
                canvas,g=letterbox(old.checked_image(frame),SIZE,SIZE,tuple(previous['fill_rgb']))
                pixels=predictor.processor(images=canvas,do_resize=False,return_tensors='pt')['pixel_values'].to('cuda')
                with torch.inference_mode():
                    logits=model(pixel_values=pixels).logits.float();feature=captured.pop('feature').float()
                if logits.shape!=(1,4,128,128) or feature.shape!=(1,256,32,32):raise ValueError('unexpected B0 dimensions')
                if not torch.isfinite(logits).all() or not torch.isfinite(feature).all():raise FloatingPointError('nonfinite new cache')
                path=destination/(key+'.npz');np.savez(path,feature=feature.cpu().numpy(),logits=logits.cpu().numpy())
                frames[key]=dict(frame=frame,file=str(path),sha256=sha(path),geometry=asdict(g))
                old.progress(args.output,'cache_new_t_minus_3',completed=index+1,total=len(added))
            after=old.state_digest(model)
            if before!=after:raise AssertionError('base parameters/buffers changed')
        finally:hook.remove()
        del predictor,model,pixels,logits,feature,captured
        gc.collect();torch.cuda.empty_cache()
    for key,entry in previous['frames'].items():
        if frames[key]!=entry or sha(entry['file'])!=entry['sha256']:raise ValueError('original cache changed')
    result=dict(previous);result.update(frames=frames,parent_cache_manifest_sha256=sha(args.old_results/'cache/manifest.json'),
        contexts_manifest_sha256=sha(args.manifest),reused_frames=len(previous['frames']),new_frames=len(added),new_frame_keys=list(added),
        base_state_sha256_before=before,base_state_sha256_after=after)
    write(args.output/'cache_manifest.json',result);return result

def load_training(data,cache,flow):
    memory={};records={};flow_by_id={r['sample_id']:r for r in flow['frames']}
    for sample in data['samples']:
        if sample['split']!='train':continue
        frames=[sample['current']]+sample['history']+sample['consistency_previous']['history']
        for frame in frames:
            key=frame['image_sha256']
            if key not in memory:memory[key]=old.load_cache(cache['frames'][key])
        target_entry=cache['targets'][sample['id']]
        if sha(target_entry['file'])!=target_entry['sha256']:raise ValueError('target changed')
        target=np.load(target_entry['file'],allow_pickle=False);fr=flow_by_id[sample['id']]
        if sha(fr['file'])!=fr['sha256']:raise ValueError('flow changed')
        with np.load(fr['file'],allow_pickle=False) as z:geometry={k:z[k].copy() for k in z.files}
        records[sample['id']]=(sample,target,geometry)
    return records,memory

def apply_frame(adapter,current,history,memory):
    import torch
    from .temporal_constraints import constrained_probabilities
    feature,logits=memory[current['image_sha256']]
    feature=torch.from_numpy(feature).to('cuda');logits=torch.from_numpy(logits).to('cuda')
    past=[torch.from_numpy(memory[h['image_sha256']][0]).to('cuda') for h in history]
    return constrained_probabilities(adapter,feature,past,logits,output_size=SIZE)

def train(args,data,cache,flow,plan):
    import torch
    from torch.nn import functional as F
    from .temporal_constraints import weighted_active_ce,masked_kl,masked_js,warp_probabilities,js_support
    records,memory=load_training(data,cache,flow);schedule=old.batch_schedule(list(records))
    write(args.output/'batch_schedule.json',schedule)
    weights=torch.tensor(cache['loss_weights'],dtype=torch.float32,device='cuda');reports={};initialization=None
    for arm in ARMS[1:]:
        folder=args.output/arm;folder.mkdir();adapter=old.new_adapter().train()
        initial={n:t.detach().cpu().clone() for n,t in adapter.state_dict().items()};digest=old.state_digest(adapter)
        if initialization is not None and initialization!=digest:raise AssertionError('different initialization')
        initialization=digest;optimizer=torch.optim.AdamW(adapter.parameters(),lr=.001,weight_decay=.01)
        report=dict(status='TRAINING',arm=arm,plan_sha256=sha(args.plan),initialization_sha256=digest,
            source_code_sha256=plan['source_code_sha256'],source_model_sha256=MODEL_SHA,cache_manifest_sha256=sha(args.output/'cache_manifest.json'),
            contexts_manifest_sha256=sha(args.manifest),batch_schedule_sha256=sha(args.output/'batch_schedule.json'),base_loaded_during_training=False,
            checkpoint_selection='fixed step300',previous_frame_supervision='KL and optional JS only; no manual/pseudo CE')
        write(folder/'training_report.json',report);losses=[];exposures=Counter();skipped_steps=0;torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
        with (folder/'loss.jsonl').open('w',encoding='utf-8') as log:
            for step,ids in enumerate(schedule,1):
                optimizer.zero_grad(set_to_none=True);ps=[];targets=[];actives=[];kls=[];jss=[];kl_counts=[];js_counts=[]
                for sid in ids:
                    sample,target,geo=records[sid];exposures[sid]+=1
                    prob,basep,active=apply_frame(adapter,sample['current'],sample['history'],memory)
                    pair=sample['consistency_previous']
                    previous,previous_base,previous_active=apply_frame(adapter,pair['current'],actual_history(pair['current'],pair['history']),memory)
                    tgt=torch.from_numpy(target[None]).long().to('cuda')
                    content=torch.from_numpy(geo['content_current'][None].astype(bool)).to('cuda')
                    previous_content=torch.from_numpy(geo['content_previous'][None].astype(bool)).to('cuda')
                    grid=torch.from_numpy(geo['grid'][None]).to('cuda');geometric=torch.from_numpy(geo['geometry_valid'][None].astype(bool)).to('cuda')
                    for p,b,m in ((prob,basep,content&active),(previous,previous_base,previous_content&previous_active)):
                        kl,count=masked_kl(p,b,m);kls.append(kl);kl_counts.append(int(count))
                    warped=warp_probabilities(previous,grid);warped_base=warp_probabilities(previous_base,grid).detach()
                    warped_active=F.grid_sample(previous_active[:,None].float(),grid,mode='bilinear',padding_mode='zeros',align_corners=True)[:,0]>0
                    support=js_support(basep,warped_base,active,warped_active,geometric,tgt).detach()
                    if not sample['js_context_available']:support=torch.zeros_like(support)
                    js,count=masked_js(prob,warped,support);jss.append(js);js_counts.append(int(count))
                    ps.append(prob);targets.append(tgt);actives.append(active&content)
                ce,ce_count=weighted_active_ce(torch.cat(ps),torch.cat(targets),weights,torch.cat(actives))
                kl=torch.stack(kls).mean();js=torch.stack(jss).mean();loss=ce+.1*kl+(.1 if arm==ARMS[2] else 0.)*js
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
                has_graph=loss.requires_grad
                if has_graph:
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True)
                else:
                    norm=0.;skipped_steps+=1
                factor=step/10 if step<=10 else .1+.9*(1-(step-10)/(STEPS-10))**.9
                optimizer.param_groups[0]['lr']=.001*factor
                if has_graph:optimizer.step()
                row=dict(step=step,sample_ids=ids,loss=float(loss.detach()),ce=float(ce.detach()),kl=float(kl.detach()),js=float(js.detach()),
                    active_reviewed_pixels=int(ce_count),kl_pixels_by_frame=kl_counts,js_pixels_by_pair=js_counts,
                    gradient_norm_before_clip=float(norm),lr=optimizer.param_groups[0]['lr'],backward_skipped=not has_graph)
                losses.append(row);log.write(json.dumps(row)+'\n')
                if step==1 or step%25==0:
                    log.flush();old.progress(args.output,'train_protected_adapter',arm=arm,step=step,steps=STEPS,loss=row['loss'],js=row['js'],js_pixels=sum(js_counts))
        torch.cuda.synchronize();changes={n:float((v.detach().cpu()-initial[n]).abs().max()) for n,v in adapter.named_parameters()}
        if any(changes[n]<=0 for n in ('output.weight','query.weight','key.weight','value.weight')):raise AssertionError('adapter did not update')
        path=folder/'adapter.pt';torch.save({n:v.detach().cpu() for n,v in adapter.state_dict().items()},path)
        report.update(status='COMPLETE',scheduled_steps=STEPS,optimizer_steps=STEPS-skipped_steps,skipped_backward_steps=skipped_steps,training_seconds=time.perf_counter()-started,
            loss_first_25_mean=float(np.mean([r['loss'] for r in losses[:25]])),loss_last_25_mean=float(np.mean([r['loss'] for r in losses[-25:]])),
            training_sample_exposures=dict(exposures),parameter_max_abs_updates=changes,checkpoint=str(path),checkpoint_sha256=sha(path),
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        write(folder/'training_report.json',report);reports[arm]=report
        del adapter,optimizer,prob,previous,loss,ce,kl,js,ps,kls,jss
        gc.collect();torch.cuda.empty_cache()
    return reports

def load_adapters(args,reports):
    import torch
    adapters={}
    for arm in ARMS[1:]:
        path=args.output/arm/'adapter.pt'
        if sha(path)!=reports[arm]['checkpoint_sha256']:raise ValueError('checkpoint changed')
        model=old.new_adapter();model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        adapters[arm]=model.eval().requires_grad_(False)
    return adapters

def restored(prob,geometry):
    full=restore_probabilities(prob[0].permute(1,2,0).cpu().numpy(),ImageGeometry(**geometry))
    confidence=full.max(-1);argmax=full.argmax(-1).astype(np.uint16);labels=argmax.copy();labels[confidence<.5]=UNKNOWN
    return labels,confidence,argmax,full

def predict(current,history,cache,adapters):
    import torch
    memory={f['image_sha256']:old.load_cache(cache['frames'][f['image_sha256']]) for f in [current]+history}
    result={};timing={};checks={};base_full=None
    with torch.inference_mode():
        for arm in ARMS[1:]:
            torch.cuda.synchronize();start=time.perf_counter()
            probability,basep,active=apply_frame(adapters[arm],current,history,memory)
            torch.cuda.synchronize();timing[arm]=(time.perf_counter()-start)*1000
            geometry=cache['frames'][current['image_sha256']]['geometry']
            if base_full is None:
                labels,confidence,argmax,base_full=restored(basep,geometry)
                result[ARMS[0]]=(labels,confidence,argmax);timing[ARMS[0]]=0.
            labels,confidence,argmax,full=restored(probability,geometry);high=result[ARMS[0]][1]>=.9
            difference=float(np.max(np.abs(full[high]-base_full[high]))) if high.any() else 0.
            changed=int(np.count_nonzero(labels[high]!=result[ARMS[0]][0][high]))
            if difference!=0. or changed:raise AssertionError('protected original-grid probabilities changed')
            checks[arm]=dict(protected_pixels=int(high.sum()),max_abs_probability_difference=difference,label_changes=changed)
            result[arm]=(labels,confidence,argmax)
    return result,timing,checks

def evaluate(args,data,cache,adapters):
    folder=args.output/'evaluation';folder.mkdir();rows=[]
    matrices={s:{arm:np.zeros((4,5),np.int64) for arm in ARMS} for s in ('train','validation')}
    for index,sample in enumerate(data['samples']):
        predictions,timing,checks=predict(sample['current'],sample['history'],cache,adapters)
        truth=old.checked_mask(sample,sample['current']['shape_hw']);dest=folder/sample['id'];dest.mkdir()
        row=dict(sample_id=sample['id'],split=sample['split'],image=sample['current']['image'],image_sha256=sample['current']['image_sha256'],
            mask=sample['mask'],mask_sha256=sample['mask_sha256'],source_state=sample['source_state'],protected_probability_checks=checks,arms={})
        for arm,(labels,confidence,argmax) in predictions.items():
            path=dest/(arm+'.png');Image.fromarray(labels).save(path)
            cp=dest/(arm+'_confidence.npy');np.save(cp,confidence,allow_pickle=False)
            ap=dest/(arm+'_argmax.png');Image.fromarray(argmax).save(ap)
            matrix=confusion(truth,labels);matrices[sample['split']][arm]+=matrix
            row['arms'][arm]=dict(labels=str(path),labels_sha256=sha(path),confidence=str(cp),confidence_sha256=sha(cp),argmax=str(ap),argmax_sha256=sha(ap),
                confusion_4x5=matrix.tolist(),scores=scores(matrix),changed_from_baseline=old.error_changes(truth,predictions[ARMS[0]][0],labels),
                unknown_fraction=float(np.mean(labels==UNKNOWN)),class_fraction=[float(np.mean(labels==c)) for c in range(4)],cached_adapter_probability_ms=timing[arm])
        rows.append(row);write(dest/'result.json',row);old.progress(args.output,'evaluate',completed=index+1,total=29)
    report=dict(status='COMPLETE',frames=rows,source_model_sha256=MODEL_SHA,plan_sha256=sha(args.plan),
        groups={s:{arm:dict(confusion_4x5=m.tolist(),scores=scores(m)) for arm,m in arms.items()} for s,arms in matrices.items()},
        threshold=.5,protected_threshold=.9,development_reused=True,train_metrics_are_resubstitution=True,independent_field_accuracy_established=False)
    write(folder/'report.json',report)

def sequence_predictions(args,cache,adapters):
    from .temporal_attention import valid_past_frames
    frames=old.prepare_sequence(args.sequence_manifest);rows=[];history=[];folder=args.output/'sequence';folder.mkdir()
    for index,current in enumerate(frames):
        past=valid_past_frames(current,history)
        if history and not past:history=[]
        predictions,timing,checks=predict(current,past,cache,adapters);dest=folder/('%04d'%index);dest.mkdir()
        row=dict(index=index,frame_index=current['frame_index'],sequence_id=current['sequence_id'],header_ns=current['header_ns'],image=current['image'],
            image_sha256=current['image_sha256'],source_state=current['source_state'],history_frames=len(past),protected_probability_checks=checks,arms={})
        for arm,(labels,confidence,argmax) in predictions.items():
            path=dest/(arm+'.png');Image.fromarray(labels).save(path)
            row['arms'][arm]=dict(labels=str(path),labels_sha256=sha(path),unknown_fraction=float(np.mean(labels==UNKNOWN)),
                class_fraction=[float(np.mean(labels==c)) for c in range(4)],changed_from_baseline_fraction=float(np.mean(labels!=predictions[ARMS[0]][0])),
                cached_adapter_probability_ms=timing[arm])
            if arm==ARMS[0]:
                gp=dest/'baseline_protected.png';Image.fromarray((confidence>=.9).astype(np.uint8)*255).save(gp)
                ap=dest/'baseline_argmax.png';Image.fromarray(argmax).save(ap)
                row.update(baseline_protected=str(gp),baseline_protected_sha256=sha(gp),baseline_argmax=str(ap),baseline_argmax_sha256=sha(ap))
        rows.append(row);history=(history+[current])[-2:]
        if index==0 or (index+1)%10==0:old.progress(args.output,'sequence_predictions',completed=index+1,total=120)
    write(folder/'prediction_manifest.json',dict(status='COMPLETE',frames=rows,source_model_sha256=MODEL_SHA));return rows

def transition_counts(current,previous,support):
    kc=current<4;kp=previous<4;both=support&kc&kp;changes=(current!=previous)&support
    n=int(support.sum());known=int(both.sum());kk=int(((current!=previous)&both).sum());ku=int((support&(kc!=kp)).sum())
    return dict(support_pixels=n,both_known_pixels=known,both_unknown_pixels=int((support&~kc&~kp).sum()),
        known_to_known_changes=kk,known_unknown_transitions=ku,all_changes=int(changes.sum()),
        change_fraction=float(changes.sum()/n) if n else None,known_class_change_fraction=float(kk/known) if known else None,
        current_unknown_fraction=float((support&~kc).sum()/n) if n else None)

def sequence_metrics(args,rows):
    import cv2
    from .continuity import estimate_flow,alignment,Settings
    cv2.setNumThreads(1);previous=None
    sources={f['image_sha256']:f for f in old.prepare_sequence(args.sequence_manifest)}
    for index,row in enumerate(rows):
        rgb=old.checked_image(sources[row['image_sha256']])
        predictions={arm:np.asarray(Image.open(v['labels']),np.uint16) for arm,v in row['arms'].items()}
        protected=np.asarray(Image.open(row['baseline_protected']))>0;raw=np.asarray(Image.open(row['baseline_argmax']),np.uint16)
        if previous and previous['row']['sequence_id']==row['sequence_id'] and 0<row['header_ns']-previous['row']['header_ns']<=250_000_000:
            backward,forward=estimate_flow(rgb,previous['rgb']);mx,my,support=alignment(backward,forward,Settings())
            warp=lambda a:cv2.remap(a.astype(np.float32),mx,my,cv2.INTER_NEAREST,borderValue=UNKNOWN)
            pp=warp(previous['protected'])>0;pa=warp(previous['argmax']).astype(np.uint16);same=raw==pa
            gates={'both_protected':protected&pp,'current_only_protected':protected&~pp,'previous_only_protected':~protected&pp,'neither_protected':~protected&~pp}
            strata={gate+'__base_'+state:support&mask&agreement for gate,mask in gates.items() for state,agreement in [('same',same),('different',~same)]}
            for arm in ARMS:
                before=warp(previous['labels'][arm]).astype(np.uint16)
                row['arms'][arm]['previous_frame']=transition_counts(predictions[arm],before,support)
                row['arms'][arm]['baseline_gate_strata']={key:transition_counts(predictions[arm],before,mask) for key,mask in strata.items()}
        previous=dict(row=row,rgb=rgb,labels=predictions,protected=protected,argmax=raw)
        if index==0 or (index+1)%10==0:old.progress(args.output,'sequence_common_flow_metrics',completed=index+1,total=120)
    write(args.output/'sequence/report.json',dict(status='COMPLETE',frames=rows,source_state='INVALID',model_sha256=MODEL_SHA,
        source_manifest_sha256=sha(args.sequence_manifest),common_support_for_all_arms=True,
        baseline_gate_stratification='4 original confidence>=.9 gate states crossed with nearest-warped base argmax agreement',
        consistency_is_not_accuracy=True,known_unknown_transitions_reported_separately=True,plan_sha256=sha(args.plan)))

def execute(args,data,previous,flow,plan):
    import torch
    if read(args.plan)!=plan:raise ValueError('fixed plan does not match current inputs/code')
    cached=args.output.exists()
    if cached:
        meta=read(args.output/'run_manifest.json')
        if args.action!='run' or meta['status']!='CACHE_COMPLETE' or meta['plan_sha256']!=sha(args.plan):
            raise FileExistsError('only completed immutable cache preparation may continue')
        cache=read(args.output/'cache_manifest.json')
        if sha(args.output/'cache_manifest.json')!=meta['cache_manifest_sha256']:raise ValueError('prepared cache manifest changed')
        for arm in ARMS[1:]:
            if (args.output/arm).exists():raise FileExistsError('training may not overwrite an existing arm')
    else:
        args.output.mkdir(parents=True);write(args.output/'plan.json',plan)
    metadata=dict(status='RUNNING',arguments={k:str(v) for k,v in vars(args).items()},model_sha256=MODEL_SHA,
                  plan_sha256=sha(args.plan),source_code_sha256=plan['source_code_sha256'],methods=list(ARMS))
    write(args.output/'run_manifest.json',metadata)
    try:
        if not torch.cuda.is_available():raise RuntimeError('verified CUDA runtime required')
        torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
        with old.gpu_lock(args.gpu_lock):
            if not cached:cache=extend_cache(args,data,previous)
            if args.action=='prepare-cache':
                metadata.update(status='CACHE_COMPLETE',cache_manifest_sha256=sha(args.output/'cache_manifest.json'))
                write(args.output/'run_manifest.json',metadata);write(args.output/'progress.json',dict(status='CACHE_COMPLETE',stage='no_training_started'))
                print(json.dumps({'status':'CACHE_COMPLETE','reused':cache['reused_frames'],'new':cache['new_frames']}),flush=True);return
            trained=train(args,data,cache,flow,plan);adapters=load_adapters(args,trained)
            evaluate(args,data,cache,adapters);rows=sequence_predictions(args,cache,adapters)
            del adapters;gc.collect();torch.cuda.empty_cache()
        sequence_metrics(args,rows)
        if sha(args.model/'model.safetensors')!=MODEL_SHA:raise AssertionError('base changed')
        if sha(args.old_results/'cache/manifest.json')!=plan['old_cache_manifest_sha256']:raise AssertionError('parent cache manifest changed')
        metadata.update(status='COMPLETE',source_model_unchanged=True,old_cache_manifest_unchanged=True,
                        checkpoints={arm:r['checkpoint_sha256'] for arm,r in trained.items()})
        write(args.output/'run_manifest.json',metadata);write(args.output/'progress.json',dict(status='COMPLETE',stage='complete'))
        print(json.dumps({'status':'COMPLETE','output':str(args.output)}),flush=True)
    except BaseException as error:
        write(args.output/'failure.json',dict(status='FAILED',error=repr(error),traceback=traceback.format_exc()))
        write(args.output/'progress.json',dict(status='FAILED',error=repr(error)));raise

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare-flow','write-plan','prepare-cache','run'])
    for name in ('manifest','old-results','output','model','gpu-lock','sequence-manifest','flow-cache','plan'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    for key,value in vars(args).items():
        if isinstance(value,Path):setattr(args,key,value.resolve())
    data,cache=audit_inputs(args)
    if args.action=='prepare-flow':prepare_flow(args,data,cache);return
    flow=get_flow(args);plan=fixed_plan(args,data,cache,flow)
    if args.action=='write-plan':
        if args.plan.exists():
            if read(args.plan)!=plan:raise FileExistsError('existing fixed plan differs')
        else:write(args.plan,plan)
        print(json.dumps({'plan':str(args.plan),'sha256':sha(args.plan),'status':'FIXED_BEFORE_TRAINING'}));return
    execute(args,data,cache,flow,plan)

if __name__=='__main__':main()
