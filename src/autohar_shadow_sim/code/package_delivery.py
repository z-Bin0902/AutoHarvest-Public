"""Assemble the viewer delivery for one finished full run (derived files only; originals untouched)."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
from sim_paths import ROOT  # noqa: E402


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    args = ap.parse_args()
    run = Path(args.run).resolve()
    out = run / 'delivery'
    out.mkdir(exist_ok=True)
    subprocess.run([os.environ.get('SIM_PY', 'python3'), '-B', str(HERE / 'build_viewer.py'), '--input', str(run),
                    '--output', str(out)], check=True)
    for name in ['shadow_sim.mp4', 'summary.json', 'events.json', 'ticks.jsonl']:
        dst = out / name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.link(run / name, dst)  # hard link: no second copy of the video
    shutil.copy(ROOT / '说明.txt', out / '说明.txt')
    snaps = sorted(run.glob('snapshot_*.png'))
    (out / 'snapshots').mkdir(exist_ok=True)
    for p in snaps:
        shutil.copy(p, out / 'snapshots' / p.name)
    with zipfile.ZipFile(out / '程序与配置.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for folder in ['code', 'config']:
            for p in sorted((ROOT / folder).rglob('*')):
                if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('.'):
                    z.write(p, p.relative_to(ROOT))
        z.write(ROOT / '说明.txt', '说明.txt')
    manifest = {str(p.relative_to(out)): dict(bytes=p.stat().st_size, sha256=sha(p))
                for p in sorted(out.rglob('*')) if p.is_file()}
    (ROOT / 'evidence' / ('delivery_manifest_%s.json' % run.name)).write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(out / 'index.html')


if __name__ == '__main__':
    main()
