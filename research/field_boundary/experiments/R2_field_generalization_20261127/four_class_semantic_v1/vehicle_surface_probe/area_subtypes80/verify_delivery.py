"""Replay the held-out route and verify the delivered experiment, annotations and media."""
import csv
import json
import math
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote
import numpy as np
import torch
from score import D,B,SEEDS,ARMS,CELLS,PLAN,read,save,digest,load_models,interpolation_lut,terrain_data,standardize,interpolate

class Links(HTMLParser):
    def __init__(self):super().__init__();self.urls=[]
    def handle_starttag(self,tag,attrs):
        for k,v in attrs:
            if k in ('href','src','poster') and v:self.urls.append(v)
@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    models=load_models();scores=read(D/'scores.json');rout=scores['regions']['new_field'];norm=read(B/'training_normalization.json')
    threshold=read(D/'thresholds_lock.json')['thresholds'];lut,mix=interpolation_lut()
    cms={k:np.zeros((4,4),np.int64) for k in models};matched={k:np.zeros(4,np.int64) for k in models}
    fixed={k:np.zeros(4,np.int64) for k in models};gt=np.zeros(4,np.int64);seen=0
    source={r['id']:r for r in read(D/'new_sensor_manifest.json')}
    for sid in PLAN['field_test']:
        path=D/'sensor_cache/samples'/sid
        r=source[sid];ledger=read(path/'record.json');assert ledger['camera_stamp_ns']==r['camera']['stamp_ns'] and ledger['lidar_stamp_ns']==r['lidar']['stamp_ns']
        with np.load(D/'labels'/(sid+'.npz')) as z:tar=z['parent']
        flat,raw=terrain_data(path/'terrain.npz');geo=torch.from_numpy(standardize(raw,norm)).cuda()
        grid=torch.from_numpy(np.load(path/'grid.npy').reshape(-1,384)).cuda()
        y=tar.ravel()[flat];gt+=np.bincount(y[y<4],minlength=4);seen+=len(y)
        for s in range(0,len(flat),4096):
            sl=slice(s,s+4096);pos=torch.from_numpy(flat[sl].astype('int64')).cuda()
            cam=interpolate(grid,lut[pos],mix[pos]);target=y[sl];ok=target<4
            for k,m in models.items():
                logits=m(cam,geo[sl])
                if m.arm=='camera':
                    # No point arrays are required to create this placeholder from the camera feature tensor.
                    blank=cam.new_zeros((len(cam),13))
                    assert torch.equal(m(cam,blank),logits)
                arr=logits.cpu().numpy()[ok];yy=target[ok].astype('int64');pred=arr.argmax(1)
                cms[k]+=np.bincount(yy*4+pred,minlength=16).reshape(4,4)
                margin=arr[:,1]-np.max(arr[:,[0,2,3]],axis=1)
                matched[k]+=np.bincount(yy[margin>=rout['runs'][k]['matched_r90']['threshold']],minlength=4)
                fixed[k]+=np.bincount(yy[margin>=threshold[k]],minlength=4)
    np.testing.assert_array_equal(gt,rout['support'])
    for k in models:
        rr=rout['runs'][k];np.testing.assert_array_equal(cms[k],rr['default']['confusion'])
        for counts,which in [(matched,'matched_r90'),(fixed,'transferred')]:
            np.testing.assert_array_equal(counts[k],rr[which]['predicted_road_by_truth'])
        assert matched[k][1]>=math.ceil(.9*gt[1])
    nlabels=0
    for p in (D/'labelme').glob('*/*.json'):
        a=read(p);assert (p.parent/a['imagePath']).resolve().is_file() and a['imageWidth']==1624 and a['imageHeight']==1240
        nlabels+=1
    assert nlabels==len(read(D/'label_manifest.json')['assets'])
    tables={}
    for file,expected in [('逐种子成绩.csv',48),('同种子配对差值.csv',96)]:
        with (D/file).open(encoding='utf-8-sig') as f:tables[file]=len(list(csv.DictReader(f)))
        assert tables[file]==expected
    files=['作业区补样与障碍细分对照.html','不可通行区细分试标.html','训练进度.html','新路段八种预测同屏.mp4','新路段同屏样例.jpg','三种子训练曲线.png','逐种子成绩.csv','同种子配对差值.csv','实验说明.md','scores.json','label_manifest.json','area_audit.json','weights_lock.json','thresholds_lock.json']
    links={}
    for f in files[:3]:
        parser=Links();parser.feed((D/f).read_text())
        for url in parser.urls:
            assert (D/unquote(url.split('#')[0])).is_file(),(f,url)
        links[f]=len(parser.urls)
    media=read(D/'video_check.json');assert media['checked_all_eight_confusions'] and media['media']['nb_frames']=='42'
    save(D/'verification.json',dict(heldout_models_replayed=len(models),all_argmax_confusions_reproduced=True,
         all_matched_and_transferred_threshold_counts_reproduced=True,
         camera_only_real_vs_zero_lidar_logits_bit_exact=True,total_observed_field_positions=seen,
         field_labelled_positions=gt.tolist(),editable_labelme_files=nlabels,verified_links=links,rows=tables,
         checks={f:digest(D/f) for f in files},media=media))
if __name__=='__main__':main()
