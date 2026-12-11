"""Compare two completed full-load replays at raw, perception and recorded-map boundaries."""
import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import yaml


def raw_streams(run):
    digests = defaultdict(hashlib.sha256)
    counts = Counter()
    with (run/'source_messages.csv').open() as f:
        for row in csv.DictReader(f):
            kind = row['kind']
            identity = [row[k] for k in ('file','id','stamp_ns','record_ns','cdr_sha256')]
            digests[kind].update((' '.join(identity)+'\n').encode())
            counts[kind] += 1
    return {k:(counts[k], v.hexdigest()) for k,v in digests.items()}


def observations(path, keys, accepted=False):
    result = Counter()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if not accepted or row['accepted']:
                result[tuple(row[k] for k in keys)] += 1
    return result


def overlap(a, b):
    return dict(left=a.total(), right=b.total(), matched=(a & b).total(),
                left_only=(a-b).total(), right_only=(b-a).total())


def saved_deltas(run):
    bag = run/'runtime_recording/rosbag2'
    metadata = bag/'metadata.yaml'
    if not metadata.is_file():
        return None
    info = yaml.safe_load(metadata.read_text())['rosbag2_bagfile_information']
    digest, count = hashlib.sha256(), 0
    for name in info['relative_file_paths']:
        file = (bag/name).resolve(strict=True)
        if file.parent != bag.resolve():
            raise ValueError('Unexpected split path in bag metadata')
        db = sqlite3.connect(file.as_uri()+'?mode=ro&immutable=1',uri=True)
        try:
            for (blob,) in db.execute('SELECT m.data FROM messages m JOIN topics t ON t.id=m.topic_id '
                                     'WHERE t.name=? ORDER BY m.id',('/semantic_mapping/delta',)):
                digest.update(len(blob).to_bytes(8,'big'))
                digest.update(blob)
                count += 1
        finally:
            db.close()
    return dict(count=count, sha256=digest.hexdigest()) if count else None


def compare(left, right):
    sources = [raw_streams(r) for r in (left,right)]
    frames = [observations(r/'segmentation.jsonl',('source_stamp_ns',)) for r in (left,right)]
    maps = [observations(r/'mapping.jsonl',('source_stamp_ns','lidar_stamp_ns','segmentation_branch'),True)
            for r in (left,right)]
    deltas = [saved_deltas(r) for r in (left,right)]
    same = bool(sources[0]) and sources[0] == sources[1]
    equal = bool(deltas[0]) and deltas[0] == deltas[1]
    return dict(same_raw_streams=same,raw_streams=sources,processed_images=overlap(*frames),
                accepted_map_observations=overlap(*maps),saved_semantic_deltas=deltas,
                same_recorded_map_sequence=equal,
                same_raw_and_perception_evidence=bool(same and equal and frames[0] and frames[0]==frames[1]
                                                      and maps[0] and maps[0]==maps[1]),
                scope='Recorded inputs, selected frames and saved semantic deltas. Planner request timing, vehicle response and field ownership require separate evidence.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    parser.add_argument('--require-same-observations',action='store_true')
    args=parser.parse_args()
    result=compare(args.left,args.right)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 2 if args.require_same_observations and not result['same_raw_and_perception_evidence'] else 0


if __name__=='__main__':
    raise SystemExit(main())
