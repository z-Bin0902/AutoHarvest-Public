from pkg_harvester_walk_runtime.field_capture import BagProgress


def test_health_requires_new_samples_and_independent_disk_progress(tmp_path):
    required=('/imu/data','/iv_points')
    counts=dict.fromkeys(required,0)
    bag=BagProgress()
    first=tmp_path/'rosbag2_0.db3'
    first.write_bytes(b'file header')
    assert not bag.sample(tmp_path,required,0,counts)['ready']
    first.write_bytes(b'metadata only')
    assert bag.sample(tmp_path,required,1,counts)['missing']==list(required)
    counts['/imu/data']=1
    assert bag.sample(tmp_path,required,2,counts)['missing']==['/iv_points']
    counts['/iv_points']=1
    assert bag.sample(tmp_path,required,3,counts)['ready']
    counts['/iv_points']=2
    (tmp_path/'rosbag2_1.db3').write_bytes(b'new split')
    assert bag.sample(tmp_path,required,11,counts)['missing']==['/imu/data']
    attached=BagProgress()
    assert not attached.sample(tmp_path,required,11,counts)['ready']
    counts.update({'/iv_points':3,'/imu/data':2})
    assert not attached.sample(tmp_path,required,12,counts)['ready']

def test_wal_commits_count_as_disk_progress_without_main_database_growth(tmp_path):
    import sqlite3
    path=tmp_path/'rosbag2_0.db3'
    db=sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA wal_autocheckpoint=0')
    db.execute('CREATE TABLE messages(data BLOB)')
    db.commit()
    original=(path.stat().st_size,path.stat().st_mtime_ns)
    progress=BagProgress()
    required=('/can_rx',)
    assert not progress.sample(tmp_path,required,0,{'/can_rx':0})['ready']
    db.execute('INSERT INTO messages VALUES (?)',(b'committed CAN payload',))
    db.commit()
    assert (path.stat().st_size,path.stat().st_mtime_ns)==original
    status=progress.sample(tmp_path,required,1,{'/can_rx':1})
    assert status['ready'] and status['last_write_age_s']==0
    assert status['active_file_bytes']>path.stat().st_size
    # Receiving new messages without any further disk writes is still unhealthy.
    status=progress.sample(tmp_path,required,10,{'/can_rx':2})
    assert not status['ready'] and status['last_write_age_s']==9
    db.close()
