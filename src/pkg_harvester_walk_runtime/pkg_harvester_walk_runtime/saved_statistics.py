"""Read committed bag counts off the ROS/control thread; never decode payloads."""
import json
import sqlite3
import threading
import time
from pathlib import Path


class SavedBagCounts:
    """Incremental, bounded reads across all bag splits. Cached counts are lower bounds."""
    def __init__(self, topics, batch_rows=4096, query_budget_s=.04):
        self.topics = tuple(topics)
        self.batch_rows = batch_rows
        self.query_budget_s = query_budget_s
        self.files = {}

    def sample(self, directory):
        paths = sorted(Path(directory).glob('*.db3'))
        errors = []
        entries = []
        for path in paths:
            key = str(path)
            try:
                stat = path.stat()
                identity = (stat.st_dev, stat.st_ino)
                try:
                    wal = Path(str(path) + '-wal').stat()
                    wal_signature = (wal.st_size, wal.st_mtime_ns)
                except FileNotFoundError:
                    wal_signature = None
                signature = (stat.st_size, stat.st_mtime_ns, wal_signature)
                item = self.files.get(key)
                if item is None or item['identity'] != identity:
                    item = dict(identity=identity, signature=None, last_id=0,
                                counts=dict.fromkeys(self.topics, 0), checked=False, complete=False)
                    self.files[key] = item
                entries.append(item)
                if item['complete'] and item['signature'] == signature:
                    continue
                # Never acquire a SQLite read lock on a live rollback-journal bag:
                # rosbag's default MEMORY writer can abort on that lock. Inspect
                # the file header without SQLite; only WAL permits this reader.
                with path.open('rb') as stream:
                    header = stream.read(20)
                if header[:16] != b'SQLite format 3\x00' or header[18:20] != b'\x02\x02':
                    raise ValueError('live saved counts require a WAL recorder; legacy bag skipped')
                deadline = time.monotonic() + self.query_budget_s
                db = sqlite3.connect(path.as_uri() + '?mode=ro', uri=True,
                                     timeout=.01, isolation_level=None)
                try:
                    db.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
                    db.execute('PRAGMA query_only=ON')
                    db.execute('BEGIN')
                    topic_names = dict(db.execute('SELECT id, name FROM topics'))
                    maximum = db.execute('SELECT coalesce(max(id), 0) FROM messages').fetchone()[0]
                    previous = item['last_id'] if maximum >= item['last_id'] else 0
                    counts = dict(item['counts']) if maximum >= item['last_id'] else dict.fromkeys(self.topics, 0)
                    upper = min(maximum, previous + self.batch_rows)
                    for topic_id, count in db.execute(
                            'SELECT topic_id, count(*) FROM messages WHERE id > ? AND id <= ? GROUP BY topic_id',
                            (previous, upper)):
                        name = topic_names.get(topic_id)
                        if name in counts:
                            counts[name] += count
                finally:
                    db.close()
                item.update(signature=signature, last_id=upper, counts=counts,
                            checked=True, complete=upper == maximum)
            except (OSError, sqlite3.Error, ValueError) as exc:
                errors.append(path.name + ': ' + str(exc))
        known = any(item['checked'] for item in entries)
        counts = {topic: sum(item['counts'][topic] for item in entries) for topic in self.topics} if known else None
        return dict(counts=counts, complete=bool(paths) and not errors and
                    all(item['complete'] for item in entries), files=len(paths),
                    error='; '.join(errors)[:300] if errors else None)


def can_interface_status(session):
    """Reuse the existing read-only monitor; cached errors are not current BUS-OFF."""
    try:
        report = json.loads((Path(session) / 'logs/can_status.json').read_text())
        status = report.get('status')
        current = {'BUS_OFF', 'INTERFACE_DOWN', 'RECORDER_UNRESPONSIVE', 'NO_TRAFFIC',
                   'TRAFFIC_INTERRUPTED', 'DEGRADED', 'RECEIVING'}
        age = (time.time_ns() - int(report['updated_ns'])) / 1e9
        link = report.get('interface') or {}
        data = (link.get('linkinfo') or {}).get('info_data') or {}
        valid = status in current and 0 <= age <= 3.
        return dict(interface_state=data.get('state') if valid else None,
                    interface_age_s=age if valid else None, monitor_status=status)
    except (OSError, ValueError, TypeError, KeyError):
        return dict(interface_state=None, interface_age_s=None, monitor_status='UNKNOWN')


class SavedStatistics:
    """One low-rate worker in the recording-status process, with nonblocking ROS polling."""
    def __init__(self, session, interval=1.):
        self.session = Path(session)
        self.interval = interval
        self.sensors = SavedBagCounts(('/camera/image_raw', '/iv_points'))
        self.can = SavedBagCounts(('/can_rx',))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest = None
        self._thread = threading.Thread(target=self._run, name='bag_saved_counts', daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                value = dict(sensors=self.sensors.sample(self.session / 'rosbag2'),
                             can=self.can.sample(self.session / 'can_rosbag'),
                             sampled_monotonic=started)
            except Exception as exc:
                value = dict(error=str(exc), sampled_monotonic=started)
            with self._lock:
                self._latest = value
            self._stop.wait(self.interval)

    def poll(self):
        with self._lock:
            if self._latest is None:
                return {}
            return dict(self._latest, age_s=max(0., time.monotonic() - self._latest['sampled_monotonic']))

    def close(self):
        self._stop.set()
        self._thread.join(timeout=.2)
