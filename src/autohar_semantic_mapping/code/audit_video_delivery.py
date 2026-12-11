"""Read-only preservation audit and content manifest for the finished delivery."""
from bindings import *
import argparse
import datetime
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True)
    args = parser.parse_args()
    output = Path(args.input).resolve()
    verification = read(output / 'verification.json')
    assert verification['passed'] and verification['full_bag']

    checks = {}
    for name in ('protected_before', 'previous_before'):
        before = read(ROOT / 'evidence' / (name + '.json'))
        changed = []
        for path, old in before.items():
            expected = old if isinstance(old, str) else old['sha256']
            actual = sha(path) if Path(path).is_file() else None
            if actual != expected:
                changed.append(dict(path=path, before=expected, after=actual))
        checks[name] = dict(files=len(before), method='sha256', changed=changed)

    raw_before = read(ROOT / 'evidence/raw_files_before.json')
    raw_changes = []
    for path, old in raw_before.items():
        actual = stat(path) if Path(path).exists() else None
        if actual is None or any(actual[key] != old[key] for key in ('size', 'mtime_ns', 'inode')):
            raw_changes.append(dict(path=path, before=old, after=actual))
    checks['raw_files'] = dict(files=len(raw_before), method='size+mtime_ns+inode', changed=raw_changes,
        note='Original SQLite recordings opened read-only and immutable; each consumed message has a payload SHA256 in source_messages.csv. This is not a before/after whole-bag content hash.')

    engine = read(ROOT / 'evidence/engine_manifest.json')
    cfg = read(output / 'run_config.json')
    actual_engine_hash = sha(cfg['engine'])
    checks['frozen_engine'] = dict(path=cfg['engine'], expected_sha256=engine['engine_sha256'],
        actual_sha256=actual_engine_hash, unchanged=actual_engine_hash == engine['engine_sha256'])

    admission = read(ROOT / 'evidence/resource_admission.json')
    observed = []
    for process in admission.get('python_processes', []):
        if 'semantic_mapping_' not in process['argv']:
            continue
        proc = Path('/proc') / str(process['pid']) / 'cmdline'
        try:
            current = proc.read_bytes().replace(b'\0', b' ').decode().strip()
        except (FileNotFoundError, PermissionError):
            current = None
        observed.append(dict(pid=process['pid'], initial_argv=process['argv'], current_argv=current))

    passed = all(not checks[name]['changed'] for name in ('protected_before', 'previous_before', 'raw_files'))
    passed = passed and checks['frozen_engine']['unchanged']
    result = dict(passed=passed, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        checks=checks, existing_processes_read_only_observation=observed,
        limitations='Process observations show current state only; unrelated tasks may start/exit independently. No signals were sent to existing user processes.')
    write(ROOT / 'evidence/preservation_after.json', result)
    assert passed, result

    paths = []
    for folder in ('code', 'config', 'results/delivery'):
        paths.extend(p for p in (ROOT / folder).rglob('*') if p.is_file() and not p.name.startswith('._') and '__pycache__' not in p.parts)
    paths.append(ROOT / 'README.txt')
    for name in ('summary.json', 'verification.json', 'runtime_manifest.json', 'video_summary.json',
                 'semantic_mapping_full.mp4', 'final_frame.png', 'final_semantic_raster.png',
                 'semantic_map.npz', 'semantic_xy.npz', 'map_evidence.npz', 'source_messages.csv',
                 'frames.jsonl', 'source_frames.jsonl', 'video_frames.jsonl'):
        paths.append(output / name)
    paths.extend(p for p in (output / 'deltas').glob('*.npz') if not p.name.startswith('._'))
    paths.extend(p for p in (ROOT / 'evidence').glob('*.json') if p.name != 'delivery_manifest.json' and not p.name.startswith('._'))
    paths.extend([ROOT / 'tools/ffmpeg/usr/bin/ffmpeg', ROOT / 'tools/ffmpeg/usr/bin/ffprobe'])
    manifest = {str(path.relative_to(ROOT)): dict(size=path.stat().st_size, sha256=sha(path))
                for path in sorted(set(paths))}
    version = subprocess.check_output([str(ROOT / 'tools/ffmpeg/usr/bin/ffmpeg'), '-version'], text=True).splitlines()[0]
    write(ROOT / 'evidence/delivery_manifest.json', dict(utc=result['utc'], files=manifest,
        codec_version=version, model_id=cfg['model_id'], model_sha256=engine['model_sha256'],
        engine_sha256=actual_engine_hash, full_video_verification_passed=True, preservation_passed=passed))
    print(json.dumps(dict(passed=passed, protected_files=checks['protected_before']['files'],
        previous_files=checks['previous_before']['files'], raw_files=checks['raw_files']['files'],
        manifest_files=len(manifest)), ensure_ascii=False))


if __name__ == '__main__':
    main()
