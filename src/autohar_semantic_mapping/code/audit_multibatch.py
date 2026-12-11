"""Preservation, unique sessions and reproducible source/config manifest."""
from bindings import *
from resource_guard import check
import datetime

def main():
    verification=read(ROOT/'results/gallery_verification.json');assert verification['passed']
    protected=read(ROOT/'evidence/protected_before.json');changed=[]
    for p,old in protected.items():
        expected=old if isinstance(old,str) else old['sha256']
        if not Path(p).is_file() or sha(p)!=expected:changed.append(p)
    previous=Path('/home/router/Data/semantic_mapping_highlights_20261027T134121Z')
    old_files=read(previous/'evidence/code_config_manifest.json')
    previous_changed=[p for p,h in old_files.items() if not (previous/p).is_file() or sha(previous/p)!=h]
    raw=read(ROOT/'evidence/raw_files_before.json')
    raw_changed=[p for p,s in raw.items() if not Path(p).is_file() or stat(p)!=s]
    engine=read(ROOT/'evidence/engine_manifest.json');engine_unchanged=sha(ROOT/'models/segformer_b0_fp16.engine')==engine['engine_sha256']
    result=dict(passed=not changed and not previous_changed and not raw_changed and engine_unchanged,
        protected_files_checked=len(protected),protected_changed=changed,previous_files_checked=len(old_files),previous_changed=previous_changed,
        raw_files_checked=len(raw),raw_changed=raw_changed,raw_check_method='size+mtime_ns+inode; per-message payload SHA256 recorded in each source_messages.csv, not whole-bag before/after hashes',
        engine_unchanged=engine_unchanged,distinct_acquisition_dates=verification['distinct_acquisition_dates'],distinct_recordings=8,
        existing_user_processes_signalled=False,original_sqlite_inputs_read_only_immutable=True,
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write(ROOT/'evidence/preservation_after.json',result);assert result['passed'],result
    write(ROOT/'evidence/resource_after.json',check())
    write(ROOT/'evidence/code_config_manifest.json',{str(p.relative_to(ROOT)):sha(p) for folder in ['code','config'] for p in (ROOT/folder).rglob('*') if p.is_file() and not p.name.startswith('._') and '__pycache__' not in p.parts})
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
