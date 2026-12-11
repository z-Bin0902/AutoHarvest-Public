"""Protocol and data integrity shared by training and evaluation."""
from pathlib import Path
import sys
OUT = Path(__file__).resolve().parent
DS = OUT.parent
OLD = DS/'pixel_early_fusion80'
sys.path.insert(0,str(OLD))
import pixel_spec as prior
from files import PROTOCOL, digest, manifest, read, save_json, utc, write_csv
from pixel_spec import SEEDS, CLASSES

def contract():
    p,lock = prior.contract()
    s = read(OUT/'protocol.json')
    assert s['seeds']==list(SEEDS) and s['epochs']==p['training']['epochs']
    assert s['splits']=={k:v['frames'] for k,v in lock['splits'].items()}
    p['design']['main_comparison']=['history']
    return p,lock

def folder(method,seed):
    if method=='history':
        assert seed in SEEDS
        return OUT/'runs'/f'seed_{seed}'
    return prior.folder(method,seed)

def signature(base_hash):
    cache=read(OUT/'cache_complete.json')
    assert cache['aggregate_sha256']==digest(OUT/'cache_index.json')
    from build_history import signature as current_inputs
    assert cache['source']==current_inputs()
    code=[OUT/'history_spec.py',OUT/'history_model.py',OUT/'fit.py']
    return dict(protocol=digest(OUT/'protocol.json'),baseline=prior.signature(base_hash),
                input_cache=cache['aggregate_sha256'],inputs=cache['source'],code={p.name:digest(p) for p in code})
