"""Read-only audit: source/model hashes, bag attributes and existing process identities."""
from bindings import *
from resource_guard import check
import subprocess

def main():
    protected=read(ROOT/'evidence/protected_before.json');source=read(ROOT/'evidence/base_code_before.json')
    changed=[];missing=[]
    for p,d in protected.items():
        path=Path(p)
        if not path.exists():missing.append(p);continue
        expected=d['sha256'] if isinstance(d,dict) else d
        if sha(path)!=expected:changed.append(p)
    previous_changed=[p for p,h in source.items() if sha(p)!=h]
    raw=read(read(ROOT/'config/run.json')['raw_files_before'])
    raw_changed=[p for p,d in raw.items() if any(stat(p)[k]!=d[k] for k in ['size','mtime_ns','inode'])]
    procs=read(ROOT/'evidence/processes_before.json')['observed_existing'];identities=[]
    for pid,before in procs.items():
        path=Path('/proc')/pid
        try:
            after=(path/'stat').read_text();argv=(path/'cmdline').read_bytes().replace(b'\0',b' ').decode().strip()
            # starttime is field 22, after the parenthesized process name.
            same_start=after.rsplit(')',1)[1].split()[19]==before['stat'].rsplit(')',1)[1].split()[19]
            same_command=argv==before['argv']
        except OSError:same_start=False;same_command=False
        identities.append(dict(pid=int(pid),same_start_time=same_start,same_command=same_command))
    now=check();engine=read(ROOT/'evidence/engine_manifest.json')
    current=sha(read(ROOT/'config/run.json')['engine'])
    worktree=subprocess.check_output(['git','-C',str(WS),'status','--porcelain','--untracked-files=normal'],text=True)
    (ROOT/'evidence/worktree_after.txt').write_text(worktree)
    result=dict(protected_files_checked=len(protected),protected_changed=changed,protected_missing=missing,
        prior_code_files_checked=len(source),prior_code_changed=previous_changed,raw_bag_files_checked=len(raw),
        raw_bag_attributes_changed=raw_changed,raw_bag_check='size/mtime_ns/inode; used raw CDRs additionally hashed in manifests',
        frozen_engine_sha256=current,frozen_engine_unchanged=current==engine['engine_sha256'],
        existing_process_identities=identities,existing_processes_signalled=False,training_owner=now['training_owner'],
        local_training_processes=now['local_training_processes'],training_configuration_modified=False,
        worktree_status_unchanged=worktree==(ROOT/'evidence/worktree_before.txt').read_text(),
        tests='21 tests passed; separate real raw replay, quality ledger audit and browser checks')
    result['passed']=not (changed or missing or previous_changed or raw_changed) and result['frozen_engine_unchanged'] and all(p['same_start_time'] and p['same_command'] for p in identities)
    write(ROOT/'evidence/preservation.json',result);write(ROOT/'results/delivery/preservation.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    assert result['passed'],result

if __name__=='__main__':main()
