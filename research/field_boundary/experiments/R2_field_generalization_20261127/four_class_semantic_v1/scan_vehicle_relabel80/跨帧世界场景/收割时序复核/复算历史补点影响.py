"""在当前三维中融合训练目录运行，只在内存中关闭四个历史补点通道并复核南区。"""
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path.cwd()))
from compare import capture
from common3d import HERE, BASE, CLASSES, digest, read
from fusion_data import P
from geometry import COLUMNS,I
from point_data import PointFrames
from point_net import PointNet


def main(out):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    weights=torch.tensor(P["objective"]["class_weights"],dtype=torch.float32,device="cuda")
    selected=read(HERE/"评测权重锁定.json")["models"]
    original={r["seed"]:r for r in read(HERE/"整图评分.json")["runs"]
              if r["role"]=="validation" and r["encoder"]=="vehicle"}
    start=I["history_depth"]-I["local_depth"]
    assert start==3 and COLUMNS[I["history_depth"]:] == ("history_depth","history_valid","history_support","history_age")
    records=[]
    for locked in selected:
        seed=locked["seed"]
        f=PointFrames("validation",seed,"M")
        present=(f.fills[:,start+1]>0).flatten(1).any(1).cpu().numpy()
        saved=read(BASE/"实测与补深度范围.json")["validation"]["history_filled"]
        assert int(present.sum())==saved["frames_with_value"]
        keep_layers=f.fills[:,:start].clone()
        path=HERE/locked["file"]
        assert digest(path)==locked["sha256"]==original[seed]["weight_sha256"]
        state=torch.load(path,map_location="cpu",weights_only=True)
        model=PointNet("M",seed)
        model.load_state_dict(state["model"],strict=True)
        on,yp=capture(model,f,weights,True)
        assert on["confusion"]==original[seed]["confusion"]
        f.fills[:,start:].zero_()
        assert torch.equal(keep_layers,f.fills[:,:start]) and f.fills[:,start:].count_nonzero()==0
        off,yq=capture(model,f,weights,True)
        valid=f.labels<4; changed=(yp!=yq)&valid
        assert not np.any((yp!=yq)[~present])
        delta=(np.array([off["miou"],*off["iou"]])-np.array([on["miou"],*on["iou"]]))*100
        records.append(dict(seed=seed,epoch=locked["epoch"],weight_sha256=locked["sha256"],
             with_history=on,without_history=off,delta_pp=delta.tolist(),frames_with_history=int(present.sum()),
             valid_pixels=int(valid.sum()),changed_valid_pixels=int(changed.sum()),
             changed_valid_frames=int(np.any(changed,axis=(1,2)).sum())))
        print(seed,delta,flush=True)
        del state,model,f,keep_layers,yp,yq
        gc.collect()
        torch.cuda.empty_cache()
    summary=dict(方法="最新车辆三维邻域中融合已锁定的三组权重。在南区370帧上成对推理。只将历史深度、有效占比、支持数、时龄置零。保留当前实测、当前帧补点、RGB前帧与当前帧。两次均按原整幅有效像素累计混淆矩阵，开启历史时逐项复现归档。",metric_order=["mIoU",*CLASSES],runs=records,
                 mean_delta_pp=np.mean([r["delta_pp"] for r in records],axis=0).tolist())
    (out/"南区关闭历史补点实测.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n")
    print("平均 关闭减开启",summary["mean_delta_pp"],flush=True)


if __name__=="__main__":main(Path(sys.argv[1]))

