"""One-time configuration preparation; the running navigation process is C++."""
from bindings import *
import argparse
import copy
import numpy as np
from scipy.signal import sosfilt_zi
from pose_quality import DEFAULTS
from pkg_harvester_localization.harvest_map import mount_rotation

def prepare(cfg, out):
    cfg=copy.deepcopy(cfg);nav=cfg['navigation']
    nav['pose_quality']={**DEFAULTS,**nav.get('pose_quality',{})}
    nav['cpp_mount_rotation']=mount_rotation(nav).tolist()
    nav['cpp_sos_zi']=sosfilt_zi(np.asarray(nav['fusion']['imu_filter']['sos'])).tolist()
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if cfg['source_mode']=='original_bag_replay':
        path=out/'navigation_receipts.jsonl'
        with np.load(cfg['timestamp_index'],allow_pickle=False) as data, path.open('w') as f:
            for kind,prefix in [(0,'imu_data'),(1,'gnss_nav')]:
                # NpzFile access decompresses an array on every lookup; load each once.
                headers=data[prefix+'_header'];receipts=data[prefix+'_recorder']
                order=np.argsort(headers,kind='stable')
                for i in order:
                    f.write(json.dumps([kind,int(headers[i]),int(receipts[i])])+'\n')
        cfg['cpp_receipt_index']=str(path)
    path=out/'navigation_cpp_config.json';write(path,cfg)
    return path

def executable():
    from ament_index_python.packages import get_package_prefix
    path=Path(get_package_prefix('autohar_semantic_mapping'))/'lib/autohar_semantic_mapping/navigation_cpp'
    if not path.is_file():raise RuntimeError('Build autohar_semantic_mapping before using C++ navigation')
    return str(path)

def run(cfg, out):
    path=prepare(cfg,out)
    os.execv(executable(),[executable(),'--config',str(path),'--output',str(out)])

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();run(read(args.config),Path(args.output))

if __name__=='__main__':main()
