"""Reuse the deployed B0 loader and the frozen training RGB preprocessing."""
from bindings import *
import importlib.util
import time
import numpy as np
from autohar_segformer.engine import SegformerPredictor

class ResearchPredictor(SegformerPredictor):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.model.requires_grad_(False)
        spec=importlib.util.spec_from_file_location('readonly_segformer_training',RESEARCH/'segformer_b0_single/train_image.py')
        self.original=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=self.original
        spec.loader.exec_module(self.original)
        assert self.original.SIZE==self.height==self.width==512
        assert self.model.config.num_labels==4 and self.model.config.semantic_loss_ignore_index==255
        assert np.allclose(self.processor.image_mean,self.original.MEAN)
        assert np.allclose(self.processor.image_std,self.original.STD)
        assert not self.processor.do_reduce_labels
        self.colors=np.asarray(COLORS[:4],np.uint8)
        self.info.update(resize='training pair(): 512 letterbox; bilinear logits; crop padding; bilinear original raster; softmax',
                         palette_rgb=self.colors.tolist(),adapter_source=str(Path(__file__)))
        self.last_boxed_logits=None

    def predict(self,rgb,*,return_probabilities=False,compact=False):
        t0=time.perf_counter();torch=self.torch
        x,_,g,_=self.original.pair(rgb,np.zeros(rgb.shape[:2],np.uint8),augment=False)
        with torch.inference_mode(),torch.autocast(device_type=self.device,
                enabled=self.precision=='float16',dtype=torch.float16):
            logits=self.model(pixel_values=torch.from_numpy(x[None]).to(self.device)).logits
        with torch.inference_mode():
            boxed=torch.nn.functional.interpolate(logits.float(),(512,512),mode='bilinear',align_corners=False)
            cropped=boxed[:,:,g.top:g.top+g.resized_h,g.left:g.left+g.resized_w]
            restored=torch.nn.functional.interpolate(cropped,rgb.shape[:2],mode='bilinear',align_corners=False)
            full=restored.softmax(1)
            scores,ids=full.max(1)
            labels=ids[0].cpu().numpy().astype(np.uint16)
            confidence=scores[0].cpu().numpy()
            if compact:compact_logits=boxed[0].permute(1,2,0).contiguous().cpu().numpy()
            elif return_probabilities:probability=full[0].permute(1,2,0).contiguous().cpu().numpy()
        labels[confidence<self.threshold]=65535
        elapsed=(time.perf_counter()-t0)*1000
        if compact:return labels,confidence,elapsed,compact_logits
        if return_probabilities:return labels,confidence,elapsed,probability
        return labels,confidence,elapsed
