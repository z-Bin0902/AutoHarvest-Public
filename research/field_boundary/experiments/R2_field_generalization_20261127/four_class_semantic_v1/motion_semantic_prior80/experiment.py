"""Paths and the prespecified four-class temporal comparison."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT/'training80'
sys.path.insert(0,str(BASE))
from files import contract, digest, manifest, read, save_json, utc

METHODS = ('copy','motion','attention')
NAMES = {'copy':'前帧原位复制','motion':'车辆运动投影','attention':'车辆运动投影＋局部时间注意力'}
SEEDS = (2411,7351,9817)


def run_dir(method,seed):
    return HERE/'runs'/method/('seed_'+str(seed))


def prepare_dir():
    (HERE/'posterior').mkdir(exist_ok=True)
    for seed in SEEDS:
        for method in METHODS:
            run_dir(method,seed).mkdir(parents=True,exist_ok=True)


def teacher_file(seed,role):
    return HERE/'posterior'/f'previous_logits_{seed}_{role}.npy'


def training_signature(seed):
    geo = read(HERE/'geometry_complete.json')
    source = ['experiment.py','motion_geometry.py','prepare_history.py','previous_semantics.py',
              'temporal_model.py','train_motion.py','protocol.json']
    old = ['semantic_data.py','semantic_model.py','train_semantic.py','files.py']
    posterior = {}
    for role in ('train','validation'):
        path = teacher_file(seed,role)
        meta = read(path.with_suffix('.json'))
        assert meta['predictor_code']==digest(HERE/'previous_semantics.py') and meta['seed']==seed
        assert meta['manifest_sha256']==digest(ROOT/(role+'.jsonl'))
        posterior[role]=digest(path)
        assert posterior[role]==meta['sha256']
    return dict(code={p:digest(HERE/p) for p in source}, base={p:digest(BASE/p) for p in old},
                shared_model=digest(ROOT.parent/'code/paper_model.py'),
                data_protocol=digest(ROOT/'training_protocol.json'),split=digest(ROOT/'split_lock.json'),
                geometry=geo['audit_sha256'],
                previous=posterior)
