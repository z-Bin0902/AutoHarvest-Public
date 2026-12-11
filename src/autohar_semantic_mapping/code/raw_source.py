"""Original CDR, checked against each allowlisted (split, ID, topic, storage time, header)."""
import hashlib
from pathlib import Path
import sqlite3
import struct

import numpy as np
from bag_index import TOPICS


def verified_payloads(bag, rows, kinds, finish, batch_size=768):
    connections = {}
    try:
        for offset in range(0, len(rows), batch_size):
            if finish.is_set():
                return
            batch = rows[offset:offset+batch_size]
            loaded = {}
            for number in np.unique(batch['file']):
                number = int(number)
                if number not in connections:
                    path = Path(bag)/f'rosbag2_{number}.db3'
                    db = sqlite3.connect(path.as_uri()+'?mode=ro&immutable=1', uri=True)
                    db.execute('PRAGMA query_only=ON')
                    db.execute('PRAGMA cache_size=-32768')
                    connections[number] = db, dict(db.execute('SELECT id,name FROM topics'))
                    if len(connections) > 2:
                        connections.pop(next(iter(connections)))[0].close()
                db, topics = connections[number]
                ids = list(map(int, batch['id'][batch['file'] == number]))
                query = 'SELECT id,topic_id,timestamp,data FROM messages WHERE id IN ('+','.join('?' for _ in ids)+')'
                for mid, tid, record, payload in db.execute(query, ids):
                    loaded[number, mid] = topics[tid], record, payload
            for row in batch:
                if finish.is_set():
                    return
                kind = kinds[int(row['kind'])]
                key = int(row['file']), int(row['id'])
                topic, recorded, payload = loaded.pop(key)
                if topic != TOPICS[kind] or recorded != int(row['storage_record']) or payload[:2] != b'\x00\x01':
                    raise ValueError(f'Raw identity mismatch for {kind}, split/ID {key}')
                sec, nsec = struct.unpack_from('<iI',payload,4)
                if sec*10**9+nsec != int(row['stamp']):
                    raise ValueError(f'CDR header mismatch for {kind}, split/ID {key}')
                yield row, payload, hashlib.sha256(payload).hexdigest()
    finally:
        for db, _ in connections.values():
            db.close()
