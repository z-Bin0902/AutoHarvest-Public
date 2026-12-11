import json
import sqlite3
import time
from pathlib import Path

from pkg_harvester_walk_runtime.saved_statistics import SavedBagCounts, can_interface_status

CAMERA, CLOUD, CAN = '/camera/image_raw', '/iv_points', '/can_rx'


def database(path, wal=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    if wal:
        db.execute("PRAGMA journal_mode=WAL")
    db.executescript('CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT);'
                    'CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB);')
    db.executemany('INSERT INTO topics VALUES (?, ?)', [(1, CAMERA), (2, CLOUD), (3, CAN)])
    db.commit()
    return db


def write(db, topics):
    db.executemany('INSERT INTO messages(topic_id, timestamp, data) VALUES (?, 0, ?)',
                   [(topic, b'payload-not-decoded') for topic in topics])


def test_counts_only_committed_records_and_all_splits(tmp_path):
    directory = tmp_path / 'bag'
    db = database(directory / 'bag_0.db3')
    write(db, [1, 1, 2, 3])
    db.commit()
    counts = SavedBagCounts((CAMERA, CLOUD))
    assert counts.sample(directory)['counts'] == {CAMERA: 2, CLOUD: 1}
    write(db, [1, 2])
    assert counts.sample(directory)['counts'] == {CAMERA: 2, CLOUD: 1}
    db.commit()
    assert counts.sample(directory)['counts'] == {CAMERA: 3, CLOUD: 2}
    db.close()
    db = database(directory / 'bag_1.db3')
    write(db, [1, 2, 2])
    db.commit()
    db.close()
    result = counts.sample(directory)
    assert result['counts'] == {CAMERA: 4, CLOUD: 4}
    assert result['complete'] and result['files'] == 2
    assert counts.sample(directory)['counts'] == result['counts']


def test_missing_busy_and_bounded_queries_do_not_claim_complete(tmp_path, monkeypatch):
    counts = SavedBagCounts((CAN,), batch_rows=2)
    assert counts.sample(tmp_path)['counts'] is None
    db = database(tmp_path / 'can_0.db3')
    write(db, [3] * 5)
    db.commit()
    assert counts.sample(tmp_path)['counts'][CAN] == 2
    assert not counts.sample(tmp_path)['complete']
    assert counts.sample(tmp_path)['counts'][CAN] == 5
    write(db, [3])
    db.commit()
    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError('database is locked')
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, 'connect', unavailable)
        started = time.monotonic()
        result = counts.sample(tmp_path)
    assert time.monotonic() - started < .5
    assert result['counts'][CAN] == 5 and not result['complete'] and result['error']
    assert counts.sample(tmp_path)['counts'][CAN] == 6
    db.close()


def test_replaced_split_does_not_retain_previous_counts(tmp_path):
    path = tmp_path / 'bag_0.db3'
    db = database(path)
    write(db, [1, 1, 1])
    db.commit()
    db.close()
    counts = SavedBagCounts((CAMERA,))
    assert counts.sample(tmp_path)['counts'][CAMERA] == 3
    path.rename(tmp_path / 'previous.backup')
    db = database(path)
    write(db, [1])
    db.commit()
    db.close()
    assert counts.sample(tmp_path)['counts'][CAMERA] == 1


def test_can_current_state_does_not_reuse_stale_or_failed_monitor(tmp_path):
    logs = tmp_path / 'logs'
    logs.mkdir()
    path = logs / 'can_status.json'
    assert can_interface_status(tmp_path)['interface_state'] is None
    report = dict(status='BUS_OFF', updated_ns=time.time_ns(),
                  interface=dict(linkinfo=dict(info_data=dict(state='BUS-OFF'))))
    path.write_text(json.dumps(report))
    assert can_interface_status(tmp_path)['interface_state'] == 'BUS-OFF'
    report['status'] = 'MONITOR_ERROR'
    path.write_text(json.dumps(report))
    assert can_interface_status(tmp_path)['interface_state'] is None
    report.update(status='RECEIVING', updated_ns=time.time_ns() - 4_000_000_000)
    report['interface']['linkinfo']['info_data']['state'] = 'ERROR-ACTIVE'
    path.write_text(json.dumps(report))
    assert can_interface_status(tmp_path)['interface_state'] is None
    report['updated_ns'] = time.time_ns()
    path.write_text(json.dumps(report))
    assert can_interface_status(tmp_path)['interface_state'] == 'ERROR-ACTIVE'

def test_legacy_bag_is_skipped_without_acquiring_a_sqlite_read_lock(tmp_path, monkeypatch):
    db = database(tmp_path / 'legacy_0.db3', wal=False)
    write(db, [1])
    db.commit()
    def forbidden(*args, **kwargs):
        raise AssertionError('statistics must not open a live legacy SQLite bag')
    monkeypatch.setattr(sqlite3, 'connect', forbidden)
    result = SavedBagCounts((CAMERA,)).sample(tmp_path)
    assert result['counts'] is None and not result['complete']
    assert 'WAL' in result['error']
    # The same writer remains free to commit while statistics are unavailable.
    write(db, [1])
    db.commit()
    db.close()


def test_incomplete_bag_header_is_skipped_without_sqlite(tmp_path, monkeypatch):
    (tmp_path / 'new_0.db3').write_bytes(b'SQLite')
    def forbidden(*args, **kwargs):
        raise AssertionError('incomplete bag must not be opened through SQLite')
    monkeypatch.setattr(sqlite3, 'connect', forbidden)
    result = SavedBagCounts((CAMERA,)).sample(tmp_path)
    assert result['counts'] is None and not result['complete'] and result['error']
