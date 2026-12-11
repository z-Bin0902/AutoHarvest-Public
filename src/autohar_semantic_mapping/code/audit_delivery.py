from bindings import *
from resource_guard import check
import argparse,csv,subprocess
def main(out):
    out=Path(out);cfg=read(out/'replay_config.json');protected=read(ROOT/'evidence/protected_before.json')
    changed=[];missing=[]
    for path,old in protected.items():
        p=Path(path)
        if not p.exists():missing.append(path)
        elif sha(p)!=old['sha256']:changed.append(path)
    write(ROOT/'evidence/protected_after.json',dict(checked_files=len(protected),unchanged=not changed and not missing,changed=changed,missing=missing))
    write(ROOT/'evidence/resource_after.json',check())
    write(ROOT/'evidence/delivery_manifest.json',dict(source_files={str(p.relative_to(ROOT)):dict(sha256=sha(p),size=p.stat().st_size)
        for directory in ['code','config','models'] for p in (ROOT/directory).rglob('*') if p.is_file() and not p.name.startswith('.') and '__pycache__' not in p.parts},
        source_hash_check='evidence/protected_after.json',output=str(out),model_id=cfg['model_id'],engine=read(ROOT/'evidence/engine_manifest.json')))
    split=read(SPLIT/'split_manifest.json');clips=read(SPLIT/'causal_clips.json')['records'];session=cfg['session']
    assignments={r['family']:r for r in split['family_assignments']};relevant=[r for r in clips if r['family'].startswith(session+'/')]
    cameras={};clouds={}
    for r in relevant:
        for f in r['frames']:cameras.setdefault((f['source_db'],int(f['message_id'])),set()).add(r['partition'])
    for r in assignments.values():
        k=r['source_lidar_key']
        if k[0]==session:clouds.setdefault((k[1],int(k[2])),set()).add(r['partition'])
    with (out/'source_messages.csv').open() as f:rows=list(csv.DictReader(f))
    overlaps={'image':{'train':0,'val':0,'test':0},'cloud':{'train':0,'val':0,'test':0}}
    for r in rows:
        k=r['kind']
        if k not in overlaps:continue
        for partition in (cameras if k=='image' else clouds).get((f'rosbag2_{r["file"]}.db3',int(r['id'])),[]):overlaps[k][partition]+=1
    ts=[int(r['stamp_ns']) for r in rows if r['kind']=='image'];anchors=sorted((max(f['header_ns'] for f in r['frames']),r) for r in relevant)
    touched=[r for t,r in anchors if min(ts)<=t<=max(ts)];before=max((t,r) for t,r in anchors if t<=min(ts));after=min((t,r) for t,r in anchors if t>=max(ts))
    scope=dict(test_payload_overlap=overlaps['image']['test']+overlaps['cloud']['test'],known_source_key_overlap=overlaps,
        touched_anchor_partitions=sorted({r['partition'] for r in touched}),touched_components=sorted({assignments[r['family']]['component_id'] for r in touched}),
        bracketing_anchor_partitions=[before[1]['partition'],after[1]['partition']],annotations_used_for_map=False,
        raw_source_header_bounds_ns=[min(ts),max(ts)])
    write(out/'input_split_audit.json',scope)
    assert scope['test_payload_overlap']==0,scope
    print(json.dumps(dict(protected_files=len(protected),changed=changed,missing=missing,input_scope=scope),ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output');a=p.parse_args();main(a.output)
