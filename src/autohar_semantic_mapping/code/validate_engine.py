"""Same-source FP32/FP16 consistency and isolated batch-one latency, not map accuracy."""
from bindings import *
from resource_guard import check
from trt_predictor import TensorRTPredictor
import numpy as np,torch,time
from PIL import Image
from transformers import SegformerForSemanticSegmentation

def main():
    check();torch.set_num_threads(2);cfg=read(ROOT/'config/run.json');trt=TensorRTPredictor(cfg)
    old=Path('/home/router/Data/semantic_mapping_live_20261027T013453Z/results/measured_v2_new_map/examples')
    files=sorted(old.glob('*/original.png'))
    assert len(files)>=3,files
    model=SegformerForSemanticSegmentation.from_pretrained(NEW_MODEL,local_files_only=True).eval().requires_grad_(False).cuda()
    rows=[];last=None
    for path in files:
        rgb=np.array(Image.open(path).convert('RGB'));x,g=trt.preprocess(rgb);box,profile=trt.predict(rgb);last=rgb
        with torch.inference_mode():
            logits=model(pixel_values=torch.from_numpy(x[None]).cuda()).logits
            ref=torch.nn.functional.interpolate(logits.float(),(512,512),mode='bilinear',align_corners=False)
            actual=torch.from_numpy(box).permute(2,0,1)[None].cuda()
            def restore(v):
                return torch.nn.functional.interpolate(v[:,:,g.top:g.top+g.resized_h,g.left:g.left+g.resized_w],rgb.shape[:2],mode='bilinear',align_corners=False).softmax(1)
            a=restore(ref);b=restore(actual);diff=(a-b).abs();lab=a.argmax(1);other=b.argmax(1)
            rows.append(dict(file=str(path),source_sha256=sha(path),mean_probability_error=float(diff.mean()),
                max_probability_error=float(diff.max()),pixel_agreement=float((lab==other).float().mean()),
                per_reference_class_agreement=[float((other[lab==i]==i).float().mean()) if (lab==i).any() else None for i in range(4)],
                **profile))
    del model;torch.cuda.empty_cache();times=[]
    for i in range(50):
        check() if i%10==0 else None
        _,p=trt.predict(last);times.append(p)
    p50={k:float(np.median([r[k] for r in times])) for k in times[0]}
    passed=all(r['pixel_agreement']>.995 and r['mean_probability_error']<.005 for r in rows)
    write(ROOT/'evidence/engine_validation.json',dict(passed=passed,rows=rows,latency_p50_ms=p50,
        repeats=len(times),batch=1,roi_bottom=1240,weights_unchanged=sha(NEW_MODEL/'model.safetensors')==cfg['model_id'].split(':')[1],
        comparison='Numerical consistency on existing validation images; not independent map accuracy or sustained ROS throughput'))
    print(json.dumps(dict(passed=passed,p50=p50,agreement=[r['pixel_agreement'] for r in rows])),flush=True)
    if not passed:raise RuntimeError('FP16 consistency acceptance failed')

if __name__=='__main__':main()
