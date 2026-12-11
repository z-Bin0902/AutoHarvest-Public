"""Physical height distributions of real labeled southern anchors at network resolution."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
CLASSES=("未收割作物","道路","已收区","不可通行区")
BANDS=("全部","小于10米","10至不足20米","至少20米")
METRICS=("邻域P90减P10","邻域最高减最低","邻域高度标准差")

def summarize(values):
    a=np.concatenate(values)
    p=np.percentile(a,[0,5,50,95,100])
    return dict(zip(("最小","P5","中位数","P95","最大"),[round(float(x)*100,4) for x in p]))

def main():
    arrays=ROOT/"validation"
    info=json.loads((ROOT/"validation_inputs.json").read_bytes())
    centers=np.load(arrays/"centers.npy",mmap_mode="r")
    cells=np.load(arrays/"pixels.npy",mmap_mode="r")
    sizes=np.load(arrays/"lengths.npy")
    y=np.load(ROOT.parent/"camera_history_current_lidar80/targets/validation.npy",mmap_mode="r")
    assert len(y)==len(centers)==info["frames"]==370
    samples={(c,b):[[],[],[]] for c in CLASSES for b in BANDS}
    counts={c:dict(标注像素=0,实测点=0,有效高差点=0) for c in CLASSES}
    for i,mask in enumerate(y):
        n=int(sizes[i]);f=centers[i,:n]
        labels=mask.ravel()[cells[i,:n]]; valid=(f[:,31]==1)
        depth=f[:,0].astype(np.float32)*50
        raw_range=f[:,26].astype(np.float32)-f[:,25].astype(np.float32)
        attributes=(f[:,27],raw_range,f[:,28])
        assert np.all(raw_range[valid]+2e-3>=f[valid,27])
        for j,name in enumerate(CLASSES):
            present=labels==j;usable=present&valid
            counts[name]["标注像素"]+=int((mask==j).sum())
            counts[name]["实测点"]+=int(present.sum())
            counts[name]["有效高差点"]+=int(usable.sum())
            for band,inside in zip(BANDS,(True,depth<10,(depth>=10)&(depth<20),depth>=20)):
                selected=usable&inside
                if selected.any():
                    for dest,v in zip(samples[name,band],attributes):
                        dest.append(v[selected].astype(np.float32))
    dist={}
    for (name,band),columns in samples.items():
        dist.setdefault(name,{})[band]=dict(点数=sum(map(len,columns[0])),
            厘米={k:summarize(v) for k,v in zip(METRICS,columns) if v})
    for c in CLASSES:
        assert dist[c]["全部"]["点数"]==counts[c]["有效高差点"]==sum(dist[c][b]["点数"] for b in BANDS[1:])
    result=dict(方法="南区370帧，在训练输入网格按人工标签归类实测中心点。对每个中心1米内最多32个通过断层筛选的实际回波计算区域相对高差，至少3个回波。保留整片起伏、鲁棒高差与标准差，单位为厘米。距离档采用相机光轴深度。类别是中心点标签。",数量=counts,分类与距离范围=dist)
    tmp=ROOT/"南区区域高差核验.part.json"
    tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(ROOT/"南区区域高差核验.json")
    print([(c,dist[c]["全部"]["厘米"][METRICS[0]]) for c in CLASSES])
if __name__=="__main__":
    main()
