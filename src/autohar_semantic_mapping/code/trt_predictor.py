"""Frozen SegFormer B0, original training preprocessing, TensorRT batch one."""
from bindings import *
import importlib.util,time
import numpy as np
import torch
import tensorrt as trt
from perception_native import normalization_table, normalize_chw

def training_module():
    spec=importlib.util.spec_from_file_location('readonly_segformer_training',RESEARCH/'segformer_b0_single/train_image.py')
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod

class TensorRTPredictor:
    def __init__(self,cfg):
        torch.set_num_threads(2);self.original=training_module();self.cfg=cfg
        self.normalization = normalization_table(self.original.MEAN, self.original.STD)
        manifest=read(ROOT/'evidence/engine_manifest.json')
        if sha(cfg['engine'])!=manifest['engine_sha256'] or manifest['model_id']!=cfg['model_id']:
            raise ValueError('Engine/model binding mismatch')
        self.logger=trt.Logger(trt.Logger.WARNING);self.runtime=trt.Runtime(self.logger)
        self.engine=self.runtime.deserialize_cuda_engine(Path(cfg['engine']).read_bytes())
        if self.engine is None:raise RuntimeError('Engine cannot load on this Jetson')
        self.context=self.engine.create_execution_context();self.stream=torch.cuda.Stream(priority=-1 if cfg.get('dual_model',{}).get('enabled') else 0)
        self.tensors=[]
        for i in range(self.engine.num_bindings):
            typ=self.engine.get_binding_dtype(i)
            dtype=torch.float32 if typ==trt.float32 else torch.float16
            self.tensors.append(torch.empty(tuple(self.engine.get_binding_shape(i)),device='cuda',dtype=dtype))
        self.inputs=[i for i in range(self.engine.num_bindings) if self.engine.binding_is_input(i)]
        self.outputs=[i for i in range(self.engine.num_bindings) if not self.engine.binding_is_input(i)]
        assert len(self.inputs)==len(self.outputs)==1
        assert tuple(self.tensors[self.outputs[0]].shape)==(1,4,512,512)
        self.bindings=[x.data_ptr() for x in self.tensors]
        self.info=dict(model_id=cfg['model_id'],model_path=str(NEW_MODEL),architecture='SegFormer-B0',backend='TensorRT',
            precision=manifest['precision'],input_shape=[1,3,512,512],engine_sha256=manifest['engine_sha256'],
            preprocessing='Original frozen training pair(augment=False)',classes=NAMES[:4],unknown=65535)
        # Warm-up is measured separately and never called frame throughput.
        x=np.zeros((3,512,512),np.float32)
        for _ in range(5):self.forward(x)

    def preprocess(self,rgb):
        # Same image operations as training pair(augment=False), without its unused label mask.
        original=self.original
        canvas,g=original.letterbox(rgb,original.SIZE,original.SIZE,original.FILL)
        return normalize_chw(canvas, self.normalization),g

    def forward(self,x):
        with torch.inference_mode(),torch.cuda.stream(self.stream):
            self.tensors[self.inputs[0]].copy_(torch.from_numpy(x[None]))
            ok=self.context.execute_async_v2(self.bindings,self.stream.cuda_stream)
            if not ok:raise RuntimeError('TensorRT inference failed')
            out=self.tensors[self.outputs[0]][0].permute(1,2,0).float().contiguous().cpu().numpy()
        self.stream.synchronize()
        return out

    def predict(self,rgb):
        begin=time.monotonic_ns();x,g=self.preprocess(rgb);prepared=time.monotonic_ns()
        boxed=self.forward(x);done=time.monotonic_ns()
        if not np.isfinite(boxed).all():raise ValueError('Nonfinite TensorRT logits')
        return boxed,dict(preprocess_ms=(prepared-begin)/1e6,engine_and_transfer_ms=(done-prepared)/1e6,
                          predictor_ms=(done-begin)/1e6)
