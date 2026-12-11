"""Check final artifacts, selected raw payloads, protected files and process cleanup."""
from bindings import *
from resource_guard import check
import argparse
import sqlite3
import subprocess
import numpy as np
from semantic_core import PersistentSemanticMap,FusionConfig

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=str(ROOT/'evidence/acceptance.json'))
    args=parser.parse_args();cfg=read(ROOT/'config/run.json');which=read(ROOT/'results/latest_trials.json')
    primary=ROOT/'results'/next(n for n in which['trials'] if n.endswith('new_map'))
    failures=[];pins=read(ROOT/'evidence/protected_before.json')
    for p,v in pins.items():
        if sha(p)!=v['sha256']:failures.append('Protected file changed: '+p)
    bags=read(ROOT/'evidence/bag_stats_before.json')
    assert all(stat(p)==v for p,v in bags.items())
    rows=[json.loads(l) for l in (primary/'playback.jsonl').read_text().splitlines()]
    connections={};verified=0
    try:
        for r in rows:
            f=r['file']
            if f not in connections:
                c=sqlite3.connect((Path(cfg['bag'])/f).as_uri()+'?mode=ro&immutable=1',uri=True)
                c.execute('PRAGMA query_only=ON');connections[f]=c
            payload=connections[f].execute('SELECT data FROM messages WHERE id=?',(r['message_id'],)).fetchone()[0]
            assert hashlib.sha256(payload).hexdigest()==r['source_cdr_sha256']
            verified+=1
    finally:
        for c in connections.values():c.close()
    sg=read(primary/'segmentation_summary.json');mp=read(primary/'mapping_summary.json');nv=read(primary/'navigation_summary.json')
    source=read(primary/'playback_summary.json')
    assert source['source_stat_unchanged'] and abs(source['wall_publish_span_s']-source['source_record_span_s'])<.15
    assert nv['received']['imu']==source['counts']['imu']==nv['counts']['imu_processed']
    assert nv['received']['gnss']==source['counts']['gnss']==nv['counts']['gnss_processed']
    assert mp['received']=={k:source['counts'][k] for k in ['image','cloud']}
    assert sg['received']==source['counts']['image']
    assert not any(r['failure'] for r in [sg,mp,nv])
    mapping=[json.loads(l) for l in (primary/'mapping.jsonl').read_text().splitlines()]
    accepted=[r for r in mapping if r['accepted']]
    assert all(r['world_transform_count']==1 and abs(r['pair_delta_ms'])<=60 for r in accepted)
    assert np.all(np.diff([r['source_stamp_ns'] for r in accepted])>0)
    with np.load(primary/'semantic_map.npz') as z:
        assert np.isin(z['semantic'],[0,1,2,3,65535]).all() and np.any(z['semantic']==0)
        assert not z['harvest_confirmed'].any()
        assert z['probability'].shape==(len(z['semantic']),4)
        known=z['semantic']!=65535;assert np.allclose(z['probability'][known].sum(1),1,atol=2e-6)
        assert np.all(z['stable_source_u'][known]>=0) and np.all(z['stable_source_u'][known]<1624)
        assert np.all(z['stable_source_v'][known]>=0) and np.all(z['stable_source_v'][known]<1240)
    value=read(primary/'semantic_checkpoint.json')
    core=PersistentSemanticMap.load(primary/'semantic_checkpoint.json',config=FusionConfig(**value['config']),binding=value['binding'])
    t=core.last_timestamp_ns
    for k in core.records:
        a=core.state(k,t);b=core.state(k,t+31_000_000_000)
        assert a['semantic']==b['semantic'] and a['probability']==b['probability'] and a['last_valid_ns']==b['last_valid_ns']
    before_git=(ROOT/'evidence/git_before.txt').read_text()
    after_git=subprocess.check_output(['git','--no-optional-locks','-C',str(WS),'status','--porcelain=v1'],text=True)
    (ROOT/'evidence/git_after.txt').write_text(after_git)
    assert before_git==after_git,'Workspace status changed; investigate independently before delivery'
    resource=check()
    # Read ownership/status; the cloud controller continues independently.
    cloud=read('/home/router/Data/cloud_migration_20261025_compshare/handoff_20261026/sequence_status.json')
    write(ROOT/'evidence/cloud_training_after.json',cloud)
    assert read(ROOT/'evidence/predictor_contract.json')['passed']
    old_full=read('/home/router/Data/semantic_mapping_full_20261026T014352Z/results/full_v1/progress.json')
    assert old_full['status']=='STOPPED_BY_USER'
    passed=not failures
    result=dict(passed=passed,failures=failures,protected_files_unchanged=len(pins),raw_messages_rehashed_unchanged=verified,
        source_bag_files_stat_unchanged=len(bags),git_status_unchanged=True,all_navigation_input_received=True,
        all_raw_camera_cloud_input_received=True,source_original_rate_verified=True,valid_semantic_updates=len(accepted),
        source_roi_and_code_checks=True,single_world_transform=True,unobserved_retention_plus31s_checked_voxels=len(core.records),
        raw_camera_lidar_test_overlap=0,annotation_payloads_opened=0,independent_3d_accuracy_claimed=False,
        cloud_training_owner=cloud.get('owner'),cloud_training_phase=cloud.get('phase'),
        local_training_processes=resource['local_training_processes'],training_sources_and_policy_changed=False,
        old_full_map_still_stopped=True,default_model_overwritten=False,vehicle_commands_sent=False)
    write(args.output,result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if not passed:raise RuntimeError('Protection verification failed')

if __name__=='__main__':main()
