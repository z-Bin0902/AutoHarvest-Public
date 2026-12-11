"""Paths and controls for the two single-factor comparisons."""
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
DATASET = OUT.parent
PRIOR = DATASET / 'motion_semantic_prior80'
PROJECT = DATASET.parent
sys.path.insert(0, str(PRIOR))
from experiment import SEEDS, contract, digest, manifest, read, save_json, utc

ARMS = ('spread', 'quality')
NAMES = {'attention': '原模型', 'spread': '只改取点', 'quality': '只改图块权重'}
CACHE = OUT / 'sensor_cache'

def run_dir(arm, seed):
    root = PRIOR if arm == 'attention' else OUT
    return root / 'runs' / arm / f'seed_{seed}'

def cache_path(row):
    return CACHE / row['cache_file']

def prep_signature():
    return {p.name: digest(p) for p in (OUT/'prepare.py', OUT/'protocol.json',
            PROJECT/'code'/'prepare_cache.py', DATASET/'split_lock.json')}

def signature(seed, arm):
    from experiment import training_signature
    previous = training_signature(seed)
    baseline = read(run_dir('attention',seed)/'complete.json')
    assert previous == baseline['signature'] and baseline['epochs'] == 80
    ready = read(OUT/'cache_complete.json')
    assert ready['signature'] == prep_signature()
    return {'baseline': previous, 'arm': arm, 'seed': seed,
            'cache': ready['aggregate_sha256'],
            'comparison': {n: digest(OUT/n) for n in ('protocol.json','paths.py','prepare.py','comparison.py','train.py')}}
