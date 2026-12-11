"""Rebuild current camera and vehicle-frame lidar independently of pilot annotations."""
from survey import HERE,PAPER,DATA,RELEASE,rec
import hashlib
import json
import sys
import cv2
import numpy as np
from PIL import Image
sys.path.insert(0,str(HERE.parent))
import terrain
sys.path.insert(0,str(PAPER/'legacy_dual_backbone_eval'))
from image_features import Encoder, MODEL_SHA
def prepare():
    plan=json.loads((HERE/'split_plan.json').read_text())
    catalog={r['id']:r for f in HERE.glob('catalog_*.json') for r in json.loads(f.read_text())}
    old=[json.loads(l) for role in ('train','validation','test') for l in (PAPER/(role+'.jsonl')).read_text().splitlines()]
    past_cam={int(r['camera_stamp_ns']) for r in old}; past_lid={int(r['lidar_stamp_ns']) for r in old}
    old_sessions={r['session'] for r in old}
    root=HERE/'sensor_cache'
    encoder=Encoder()
    manifest=[]
    for role in ('train_add','field_test'):
        for sid in sorted(plan[role],key=lambda s:(catalog[s]['session'],catalog[s]['camera']['stamp_ns'])):
            info=catalog[sid];ct=info['camera']['stamp_ns'];lt=info['lidar']['stamp_ns']
            assert info['session'] not in old_sessions and ct not in past_cam and lt not in past_lid
            assert abs(ct-lt)<=60e6 and abs(info['gnss']['stamp_ns']-ct)<=100e6
            if role=='field_test': assert info['distance_m']>=600
            rec.generate(dict(id=sid,batch='raw_observation_only',session=info['session'],time=ct,
                    shapes=[],defer_annotations=True,split=role),root)
            dest=root/'samples'/sid
            record=json.loads((dest/'record.json').read_text())
            for key in ('camera','lidar'):
                assert all(record['source'][key][k]==info[key][k] for k in ('id','db','receipt_ns','stamp_ns'))
            rgb=np.asarray(Image.open(dest/'image.png').convert('RGB'))
            assert hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()==info['rgb_sha256']
            np.save(dest/'grid.npy',encoder.encode(rgb).reshape(37,37,384))
            with np.load(dest/'fusion.npz') as f:
                flat,rep=terrain.choose_pixels(f['source_index'],f['uv'],f['depth_m'],f['xyz'][:,2],f['intensity'])
                features=terrain.features_from_points(f['xyz'],f['intensity'],f['range_m'],rep)
            terrain.save_npz(dest/'terrain.npz',dict(flat=flat,features=features,columns=np.asarray(terrain.COL)))
            manifest.append(dict(**info,role=role,actual_motion=record['motion_method'],visible_pixels=len(flat),
                      camera_model_sha256=MODEL_SHA,serialized_lidar_sha256=record['source']['lidar']['cdr_sha256'],
                      grid_sha256=hashlib.sha256((dest/'grid.npy').read_bytes()).hexdigest(),
                      terrain_sha256=hashlib.sha256((dest/'terrain.npz').read_bytes()).hexdigest()))
            print(role,sid,len(flat),record['motion_method'],flush=True)
    assert len(set(r['camera']['stamp_ns'] for r in manifest))==len(manifest)==len(set(r['lidar']['stamp_ns'] for r in manifest))
    assert {r['session'] for r in manifest if r['role']=='train_add'}.isdisjoint(r['session'] for r in manifest if r['role']=='field_test')
    (HERE/'new_sensor_manifest.json').write_text(json.dumps(manifest,indent=1))
if __name__=='__main__':prepare()
