"""Read-only admission and monitoring. Never signals another task."""
from bindings import *
import subprocess

def check():
    p=RESEARCH/'fusion'
    states={f:read(p/f) for f in ['joint_early_training_20261023/queue_status.json','training_priority_20261024/sequence_status.json']}
    if any(v.get('owner')!='cloud' or v.get('status')!='MIGRATED' for v in states.values()):
        raise RuntimeError('Local training ownership changed; stop this benchmark only')
    offenders=[];processes=[]
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:argv=(entry/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace').strip()
        except (OSError,ProcessLookupError):continue
        if not argv:continue
        if 'python' not in argv.split(' ')[0]:continue
        processes.append(dict(pid=int(entry.name),argv=argv))
        if str(ROOT) in argv or 'continue_cloud_sequence.py' in argv:continue
        if any(x in argv for x in ['train.py','joint_engine.py','run_joint_queue.py','run_priority_sequence.py','torchrun','train_models.py','train_image.py']):
            offenders.append(dict(pid=int(entry.name),argv=argv))
    if offenders:raise RuntimeError('Other local training detected: '+json.dumps(offenders))
    available=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024
    if available<12*1024**3:raise RuntimeError('Insufficient shared memory; stop own benchmark')
    return dict(passed=True,local_training_processes=offenders,python_processes=processes,available_bytes=available,
                training_owner='cloud',training_policy_modified=False)

if __name__=='__main__':
    result=check();write(ROOT/'evidence/resource_admission.json',result);print(json.dumps(result,ensure_ascii=False))
