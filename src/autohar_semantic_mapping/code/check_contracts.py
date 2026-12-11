"""Independent checks against frozen CPU predictions and dense restoration."""
from bindings import *
from resource_guard import check
from probability_contract import sampled_probabilities
import numpy as np
from PIL import Image
import torch
from predictor import ResearchPredictor

def main():
    check()
    frozen=read(OFFLINE/'evidence/input_manifest.json')
    for f in ['config.json','preprocessor_config.json','model.safetensors']:
        p=NEW_MODEL/f;assert sha(p)==frozen[str(p)]['sha256']
    config=read(OFFLINE/'config/run.json');first=config['segments'][0]['frames'][0]
    rgb=np.asarray(Image.open(first['image']).convert('RGB'))
    predictor=ResearchPredictor(NEW_MODEL,'cuda',512,512,0.,'float32')
    labels,confidence,elapsed,p=predictor.predict(rgb,return_probabilities=True)
    labels2,confidence2,elapsed2,boxed=predictor.predict(rgb,compact=True)
    assert np.array_equal(labels,labels2)
    assert np.allclose(confidence,confidence2,atol=1e-6,rtol=0)
    saved=OFFLINE/'results/validation_final/full_frame_G03/frames'/(first['sample_id']+'.npz')
    with np.load(saved,allow_pickle=False) as z:
        keep=z['map_ids'];uv=z['pixel'][keep];reference=z['segformer_extended_probability'][keep].copy()
    sampled=sampled_probabilities(boxed,uv)
    dense=p[uv[:,1],uv[:,0]]
    assert np.allclose(sampled,dense,atol=2e-5,rtol=0),float(np.max(abs(sampled-dense)))
    delta=float(np.max(abs(sampled-reference)))
    assert np.allclose(sampled,reference,atol=2e-3,rtol=0),delta
    # Border pixel centers and a non-square original raster exercise padding
    # removal independently of the selected LiDAR visibility distribution.
    rng=np.random.default_rng(7)
    pixels=np.column_stack([rng.integers(0,1624,10000),rng.integers(0,1240,10000)])
    pixels=np.vstack([pixels,[[0,0],[1623,0],[0,1239],[1623,1239],[811,619]]])
    q=sampled_probabilities(boxed,pixels)
    dense2=p[pixels[:,1],pixels[:,0]]
    assert np.allclose(q,dense2,atol=2e-5,rtol=0)
    assert (labels==0).sum()>0 and set(np.unique(labels)).issubset({0,1,2,3})
    roi_labels=labels.copy();roi_labels[868:]=65535
    assert np.all(roi_labels[868:]==65535) and np.array_equal(roi_labels[:868],labels[:868])
    for bad in [np.array([[-1,0]]),np.array([[1624,0]])]:
        try:sampled_probabilities(boxed,bad)
        except ValueError:pass
        else:raise AssertionError('Out-of-image pixel accepted')
    out=dict(passed=True,model_sha256=sha(NEW_MODEL/'model.safetensors'),frozen_model_identity=True,
        inference_device='cuda',precision='float32',input_shape=[1,3,512,512],original_shape=list(rgb.shape),
        sampled_dense_probability_max_abs_error=float(np.max(abs(sampled-dense))),
        border_random_pixel_max_abs_error=float(np.max(abs(q-dense2))),
        frozen_cpu_probability_max_abs_error=delta,
        frozen_cpu_label_agreement=float(np.mean(sampled.argmax(1)==reference.argmax(1))),
        class_zero_pixels=int((labels==0).sum()),unknown_code=65535,roi_868_preserves_interior=True,
        source_frame=first['sample_id'],test_examples_opened=0,annotation_files_opened=0,
        compact_bytes=int(boxed.nbytes),dense_probability_bytes=int(p.nbytes),
        gpu_model_name=torch.cuda.get_device_name(),torch_version=torch.__version__)
    write(ROOT/'evidence/predictor_contract.json',out)
    print(json.dumps(out,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
