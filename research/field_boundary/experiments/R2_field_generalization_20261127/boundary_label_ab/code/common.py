import hashlib
import json
import os
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
BASE = OUT.parent
RELEASE = BASE.parents[3] / 'field_boundary_fusion_R2_20261127'
SEEDS = (2411, 7351, 9817)
NAMES = ('接茬线', '道路边', '不可通行区边')


def read(path):
    return Path(path).read_text(encoding='utf-8')


def load(path):
    return json.loads(read(path))


def write(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+'.part')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
