"""Audit the fixed validation scores and compare them with contours from the same semantic output."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
import run_experiment as ex
from metrics import frame_counts,summary,resize
from geo_inventory import OUT,source_rows
from area_split import write

COLOURS=((215,38,104),(0,120,240),(255,174,34))
def from_regions(label):
    encoded=np.zeros(label.shape,np.uint8)
    lookup=np.array([[0,2,1,4],[2,0,2,0],[1,2,0,4],[4,0,4,0]],np.uint8)
    for a,b in ((np.s_[1:,:],np.s_[:-1,:]),(np.s_[:,1:],np.s_[:,:-1])):
        face=lookup[label[a],label[b]]
        encoded[a]|=face;encoded[b]|=face
    return np.stack([(encoded&k)!=0 for k in (1,2,4)])
def stats(counts):
    info=summary(np.eye(4,dtype=int),counts)
    return [dict(precision=float(pm/max(pn,1)),recall=float(gm/max(gn,1)),truth_pixels=int(gn),predicted_pixels=int(pn),
                 prediction_to_truth=float(pn/max(gn,1)),f1=v)
            for (pm,pn,gm,gn),v in zip(counts,info['boundary_f1'])]
def example_ids(val):
    rows={r['sample_id']:r for r in source_rows()};ids=[];used=set()
    for i in range(3):
        pool=[sid for sid in val if rows[sid]['boundary_positive_pixels'][i]>0 and rows[sid]['session'] not in used]
        pool.sort(key=lambda sid:(rows[sid]['boundary_positive_pixels'][i],sid))
        choice=pool[len(pool)//2];ids.append(choice);used.add(rows[choice]['session'])
    return ids
def overlay(rgb,masks,valid,thicken=False):
    opacity=.9 if thicken else .65
    backdrop=rgb.astype(float)*.75
    backdrop[~valid]=rgb[~valid]*.20
    for mask,colour in zip(masks,COLOURS):
        show=mask&valid
        if thicken:show=(cv2.dilate(show.astype(np.uint8),np.ones((3,3),np.uint8))!=0)&valid
        backdrop[show]=backdrop[show]*(1-opacity)+np.array(colour)*opacity
    return Image.fromarray(np.uint8(backdrop))
def montage(folder,ids,examples):
    w,h=416,320
    panel=Image.new('RGB',(4*w,3*(h+34)+53),(247,249,251));draw=ImageDraw.Draw(panel)
    fp='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    font=ImageFont.truetype(fp,19);small=ImageFont.truetype(fp,15)
    for col,name in enumerate(('Raw RGB','Reference interfaces','Boundary head (p >= 0.5)','Semantic transitions')):
        draw.text((col*w+9,9),name,font=font,fill=(27,44,61))
    for row,sid in enumerate(ids):
        y=49+row*(h+34)
        rgb,gt,direct,derived=examples[sid];valid=gt!=255
        target=np.stack([((gt&k)!=0)&valid for k in (1,2,4)])
        images=(Image.fromarray(rgb),overlay(rgb,target,valid,True),overlay(rgb,direct,valid),overlay(rgb,derived,valid,True))
        for col,img in enumerate(images):panel.paste(img,(col*w,y))
        draw.text((8,y+h+6),['Cut-line example','Field-road example','Blocked-area example'][row]+'   |   '+sid,font=small,fill=(27,44,61))
    panel.save(folder/'验证预测对照.jpg',quality=92)
def run():
    folder=OUT/'diagnostics';folder.mkdir(exist_ok=True)
    cohorts=json.loads((OUT/'split/cohorts.json').read_text());val=cohorts['validation'];ids=example_ids(val)
    assert set(val).isdisjoint(cohorts['heldout'])
    trial={'seed':2411,'validation_frames':len(val),'matched_radius_px':2,'selected_visual_examples':ids,
           'selection_rule':'A median-by-native-positive-pixel observation for each type, from three distinct validation sessions. Images picked without using predictions.',
           'support_note':'The visible supervision mask is applied for scoring and display only, never as model input.',
           'variants':{}}
    ex.fix_seed()
    for variant in ('rgb','full'):
        run=OUT/'runs'/(variant+'__all_train');state=torch.load(run/'fine_complete.pt',map_location='cpu')
        model=ex.DenseModel(variant).cuda().eval();model.load_state_dict(state['head'])
        enc=ex.encoder().cuda().eval();enc.load_state_dict(state['encoder'])
        cm=np.zeros((4,4),np.int64);c_head=np.zeros((3,4),np.int64);c_sem=np.zeros_like(c_head)
        total_valid=0;examples={};empty=[0,0,0];fp_empty=[0,0,0];confidence_n=0;confidence_cells=0;sum_conf=0.
        with torch.inference_mode():
            for batch in ex.loader(val,'fine',variant):
                device=ex.device(batch)
                with torch.autocast(device_type='cuda',dtype=torch.float16):
                    sem,ed,_=ex.forward(model,enc,device,'fine')
                shape=batch['sem'].shape[-2:]
                seg=resize(sem,shape).argmax(1).byte().cpu().numpy()
                direct=(resize(ed,shape)>=0).cpu().numpy()
                if 'confidence' in batch:
                    conf=batch['confidence'].numpy();confidence_n+=int((conf>0).sum());confidence_cells+=conf.size;sum_conf+=float(conf.sum())
                for i,sid in enumerate(batch['id']):
                    y=batch['sem'][i].numpy();gt=batch['edge'][i].numpy();derived=from_regions(seg[i])
                    m,a=frame_counts(y,gt,seg[i],direct[i]);_,b=frame_counts(y,gt,seg[i],derived)
                    cm+=m;c_head+=a;c_sem+=b;total_valid+=int((gt!=255).sum())
                    for k in range(3):
                        if a[k,3]==0:
                            empty[k]+=1;fp_empty[k]+=int(a[k,1])
                    if variant=='full' and sid in ids:
                        examples[sid]=(batch['rgb'][i].numpy(),gt,direct[i],derived)
        base=json.loads((run/'metrics.json').read_text())
        assert c_head.tolist()==base['boundary_counts'] and abs(summary(cm,c_head)['miou']-base['miou'])<1e-10
        trial['variants'][variant]=dict(direct=stats(c_head),derived=stats(c_sem),evaluable_pixels=total_valid,
             frames_without_gt=empty,predicted_boundary_pixels_in_frames_without_gt=fp_empty)
        if variant=='full':
            trial['validation_temporal_support']=dict(grid_cells=confidence_cells,nonzero=confidence_n,fraction=confidence_n/confidence_cells,mean=sum_conf/confidence_cells)
            montage(folder,ids,examples)
        del model,enc;torch.cuda.empty_cache()
    write(folder/'validation_diagnostic.json',trial)
    print('Independent validation recount and semantic contour diagnostic complete.',flush=True)
if __name__=='__main__':run()
