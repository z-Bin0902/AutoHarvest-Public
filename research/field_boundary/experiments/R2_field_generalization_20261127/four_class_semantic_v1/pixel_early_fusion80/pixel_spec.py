"""Immutable inputs and paths for the single-frame pixel fusion comparison."""
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
DATASET = OUT.parent
BASE = DATASET / 'training80'
sys.path.insert(0, str(BASE))

from files import (PROTOCOL, contract as base_contract, digest, manifest, read,
                   save_json, utc, write_csv)

ARMS = ('measured', 'local_fill')
SEEDS = (2411, 7351, 9817)
NAMES = {'rgb': '纯 RGB', 'measured': '实测点前融合', 'local_fill': '实测点＋局部补深度'}
CLASSES = ('未收割作物', '道路', '已收区', '不可通行区')
SPEC = OUT / 'protocol.json'
CACHE = OUT / 'estimated_depth'

def contract():
    protocol, lock = base_contract()
    settings = read(SPEC)
    assert tuple(settings['arms']) == ARMS and tuple(settings['seeds']) == SEEDS
    assert protocol['training']['seeds'] == list(SEEDS) and protocol['training']['epochs'] == settings['epochs'] == 80
    assert [lock['splits'][key]['frames'] for key in ('train', 'validation', 'test')] == [1333, 370, 160]
    protocol['design']['main_comparison'] = list(ARMS)
    return protocol, lock

def folder(method, seed):
    if method == 'rgb':
        return BASE / 'rgb' / f'seed_{seed}'
    assert method in ARMS and seed in SEEDS
    return OUT / 'runs' / method / f'seed_{seed}'

def raster_path(row):
    return BASE / 'lidar_raster' / (row['sample_id'] + '.npy')

def estimate_path(row):
    return CACHE / (row['sample_id'] + '.npy')

def prep_signature():
    return {p.name: digest(p) for p in (SPEC, OUT/'depth_layers.py', OUT/'prepare.py', BASE/'semantic_data.py', DATASET/'split_lock.json')}

def signature(base_hash):
    assert base_hash == digest(PROTOCOL)
    prepared = read(OUT/'cache_complete.json')
    assert prepared['source'] == prep_signature()
    paths = (OUT/'pixel_spec.py', OUT/'pixel_model.py', OUT/'train.py', BASE/'files.py',
             BASE/'semantic_model.py', BASE/'semantic_data.py', BASE/'train_semantic.py',
             DATASET.parent/'code/paper_model.py')
    return {'protocol': digest(SPEC), 'base_protocol': base_hash, 'code': {p.name: digest(p) for p in paths},
            'cache': prepared['aggregate_sha256'], 'source': prepared['source']}
