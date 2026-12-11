"""Build a derived TensorRT engine; frozen model/preprocessing remain read-only."""
from bindings import *
from resource_guard import check
import time
import torch
import tensorrt as trt
from transformers import SegformerForSemanticSegmentation

def main():
    check();torch.set_num_threads(2);cfg=read(ROOT/'config/run.json')
    onnx=ROOT/'models/segformer_b0.onnx';engine_path=Path(cfg['engine'])
    model=SegformerForSemanticSegmentation.from_pretrained(NEW_MODEL,local_files_only=True).eval().requires_grad_(False)
    assert model.config.num_labels==4
    class Wrapped(torch.nn.Module):
        def __init__(self):super().__init__();self.network=model
        def forward(self,x):
            return torch.nn.functional.interpolate(self.network(pixel_values=x).logits.float(),(512,512),mode='bilinear',align_corners=False)
    t=time.monotonic()
    if not onnx.exists():
        with torch.inference_mode():
            torch.onnx.export(Wrapped(),torch.zeros(1,3,512,512),str(onnx),opset_version=17,
                input_names=['pixels'],output_names=['boxed_logits'],do_constant_folding=True)
    print('ONNX ready',flush=True);check()
    logger=trt.Logger(trt.Logger.WARNING);builder=trt.Builder(logger)
    network=builder.create_network(1<<int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser=trt.OnnxParser(network,logger)
    if not parser.parse(onnx.read_bytes()):raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config=builder.create_builder_config();config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,1<<30)
    config.set_flag(trt.BuilderFlag.FP16)
    # Mixed precision keeps normalization/softmax numerically stable.
    config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
    forced=[]
    for i in range(network.num_layers):
        layer=network.get_layer(i)
        if layer.type==trt.LayerType.SOFTMAX or 'LayerNorm' in layer.name or 'layer_norm' in layer.name:
            if layer.num_outputs and layer.get_output(0).dtype==trt.float32:
                layer.precision=trt.float32;forced.append(layer.name)
    blob=builder.build_serialized_network(network,config)
    if blob is None:raise RuntimeError('TensorRT engine build failed')
    engine_path.write_bytes(bytes(blob))
    write(ROOT/'evidence/engine_manifest.json',dict(model_id=cfg['model_id'],model_sha256=sha(NEW_MODEL/'model.safetensors'),
        onnx_sha256=sha(onnx),engine_sha256=sha(engine_path),tensorrt=trt.__version__,torch=torch.__version__,
        batch=1,input_shape=[1,3,512,512],output_shape=[1,4,512,512],precision='FP16 with sensitive FP32 layers',
        fp32_layers=forced,elapsed_s=time.monotonic()-t,original_model_modified=False))
    print('ENGINE ready '+str(engine_path),flush=True)

if __name__=='__main__':main()
