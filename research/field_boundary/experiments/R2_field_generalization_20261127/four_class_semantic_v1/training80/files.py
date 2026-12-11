"""Dataset contract and durable progress files for the 80-epoch experiment."""
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
PROTOCOL = ROOT / 'training_protocol.json'

def read(path):
    return json.loads(path.read_bytes())

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def utc():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def save_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)

def write_csv(path, columns, rows):
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)

def contract():
    protocol = read(PROTOCOL)
    assert protocol['training']['epochs'] == 80
    lock_path = ROOT / protocol['split_lock']
    assert digest(lock_path) == protocol['split_lock_sha256']
    return protocol, read(lock_path)

def manifest(role, protocol, lock):
    name = protocol['data']['manifest'][role]
    path = ROOT / name
    assert digest(path) == lock['manifest_sha256'][name]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == len({r['sample_id'] for r in rows}) == lock['splits'][role]['frames']
    return rows

def run_folder(method, seed):
    return OUT / method / ('seed_' + str(seed))
