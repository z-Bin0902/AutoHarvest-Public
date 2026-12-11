"""Select history from raw camera receipts, then audit the independent old export."""
import hashlib
import json
import re
import sqlite3
import struct
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml
from autohar_segformer.images import decode_rgb
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image

from study import (CAMERA, HERE, H, LOCK, RELEASE, ROLES, ROOT, SPEC, W, WORKING,
                   arr_hash, canvas, digest, read, rows, save_array, save_json,
                   select_previous, utc)

TOPIC = SPEC["camera_topic"]
UNREADABLE_TAIL = {}


def connect(path):
    return sqlite3.connect(path.as_uri() + "?immutable=1&mode=ro", uri=True)


@lru_cache(maxsize=32)
def shards(bag):
    metadata = bag / "metadata.yaml"
    paths = sorted(bag.glob("*.db3"), key=lambda p: int(p.stem.split("_")[-1]))
    assert paths, bag
    entries = {}
    if metadata.exists():
        data = yaml.safe_load(metadata.read_text())["rosbag2_bagfile_information"]
        for file in data.get("files", []):
            start = file["starting_time"]["nanoseconds_since_epoch"]
            entries[file["path"]] = (start, start + file["duration"]["nanoseconds"])
        assert set(entries).issubset({p.name for p in paths}), (bag, set(entries) - {p.name for p in paths})
    spans = []
    for path in paths:
        if path.name in entries:
            low, high = entries[path.name]
            # Recorder summaries may be rounded at file rotation. Query generously at edges.
            low -= 1_000_000_000
            high += 1_000_000_000
        else:
            try:
                with closing(connect(path)) as db:
                    low = db.execute("SELECT min(timestamp) FROM messages").fetchone()[0]
                    high = db.execute("SELECT max(timestamp) FROM messages").fetchone()[0]
            except sqlite3.DatabaseError as error:
                # A recording stopped in its last shard. Use its own recorder open/flush log
                # only to exclude windows far before that shard. An overlapping window fails.
                if path != paths[-1] or len(spans) < 3:
                    raise
                log = bag.parent / "logs" / "rosbag.log"
                lines = log.read_text().splitlines()
                matches = [i for i, s in enumerate(lines) if f"Opened database '{path}' for READ_WRITE" in s]
                assert len(matches) == 1 and "Writing remaining messages from cache" in lines[matches[0]-1]
                stamp = re.search(r"\[(\d+)\.(\d{9})\]", lines[matches[0]])
                opened = int(stamp[1])*10**9 + int(stamp[2])
                low = min(opened - 300*10**9, spans[-3][0])
                high = 2**63-1
                UNREADABLE_TAIL[str(path)] = dict(reason=str(error), opened_ns=opened, log=str(log),
                    log_sha256=digest(log), log_line=lines[matches[0]], preceding_three_spans=[list(s[:2]) for s in spans[-3:]],
                    conservative_lower_ns=low)
            if low is None:
                continue
        spans.append((low, high, path))
    return spans


def camera_message(path, mid):
    with closing(connect(path)) as db:
        entry = db.execute("SELECT t.name,t.type,m.timestamp,m.data FROM messages m "
                           "JOIN topics t ON t.id=m.topic_id WHERE m.id=?", (mid,)).fetchone()
    assert entry and entry[:2] == (TOPIC, "sensor_msgs/msg/Image"), (path, mid)
    _, _, received, data = entry
    msg = deserialize_message(data, Image)
    stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
    image = decode_rgb(msg)
    ref = dict(db=str(path), id=mid, stamp_ns=stamp, receipt_ns=received,
               cdr_sha256=hashlib.sha256(data).hexdigest(), frame_id=msg.header.frame_id,
               encoding=msg.encoding, rgb_sha256=arr_hash(image))
    return ref, image


def candidates(bag, current):
    lower = current["receipt_ns"] - SPEC["max_receipt_age_ms"] * 1_000_000
    upper = current["receipt_ns"]
    result = []
    for low, high, path in shards(bag):
        if high < lower or low > upper:
            continue
        if str(path) in UNREADABLE_TAIL:
            raise ValueError(("candidate window too near unreadable recorder tail", path, lower, upper))
        with closing(connect(path)) as db:
            query = ("SELECT m.id,m.timestamp,substr(m.data,1,12) FROM messages m "
                     "WHERE m.timestamp BETWEEN ? AND ? AND m.topic_id="
                     "(SELECT id FROM topics WHERE name=? AND type='sensor_msgs/msg/Image')")
            for mid, receipt, prefix in db.execute(query, (lower, upper, TOPIC)):
                assert prefix[:2] == b"\x00\x01"
                sec, ns = struct.unpack_from("<iI", prefix, 4)
                result.append(dict(db=str(path), id=mid, stamp_ns=sec*10**9+ns, receipt_ns=receipt))
    assert any(all(c[k] == current[k] for k in c) for c in result), current
    return result


def locate(record):
    src = record["source"]
    if "camera" in src:
        return Path(src["camera"]["db"]), src["camera"]["id"], src["camera"]
    return Path(src["source_bag"]) / src["camera_source_db"], src["camera_message_id"], {}


def old_reference(archived, bag):
    if archived is None:
        return None
    if "db" in archived:
        return {k: archived[k] for k in ("db", "id", "stamp_ns", "receipt_ns")}
    return dict(db=str(bag / archived["source_db"]), id=archived["message_id"],
                stamp_ns=archived["header_ns"], receipt_ns=archived["recorder_ns"])


def archive_image(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert bgr is not None and bgr.shape == (1240, 1624, 3), path
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def one(item):
    idx, row = item
    sid, session = row["sample_id"], row["session"]
    released = RELEASE / row["frame_dir"]
    record = read(released / "record.json")
    assert (record["sample_id"], record["session"]) == (sid, session)
    path, mid, expected = locate(record)
    bag = path.parent
    assert bag.parent.name == session
    cur, raw = camera_message(path, mid)
    assert cur["stamp_ns"] == row["camera_stamp_ns"] == record["camera_stamp_ns"]
    assert all(cur[k] == v for k, v in expected.items() if k in cur)
    nearby = candidates(bag, cur)
    chosen = select_previous(cur, nearby)
    current_rgb = archive_image(released / "image.png")
    current_canvas = canvas(current_rgb)
    with np.load(WORKING / row["cache_file"], allow_pickle=False) as cache:
        assert np.array_equal(cache["rgb"], current_canvas), sid
    old = old_reference(record.get("previous"), bag)
    assert (old["stamp_ns"] if old else None) == row["previous_camera_stamp_ns"]
    history_canvas = np.zeros_like(current_canvas)
    prior, archived_hash = None, None
    if chosen is not None:
        prior, earlier = camera_message(Path(chosen["db"]), chosen["id"])
        assert all(prior[k] == v for k, v in chosen.items()) and prior["frame_id"] == cur["frame_id"]
        history_canvas = canvas(earlier)
    if old:
        archived_hash = arr_hash(archive_image(released / "previous.png"))
    identical = (old is not None and prior is not None
                 and all(prior[k] == v for k, v in old.items())
                 and archived_hash == prior["rgb_sha256"])
    if prior is None:
        action = "missing_both" if old is None else "removed"
    elif identical:
        action = "reuse"
    else:
        action = "recovered" if old is None else "replaced"
    info = dict(sample_id=sid, session=session, family=row["family"], index=idx, current=cur,
                previous=prior, received_candidates=len(nearby), archived=old, action=action,
                archived_previous_rgb_sha256=archived_hash, released_current_rgb_sha256=arr_hash(current_rgb),
                current_raw_equals_release=np.array_equal(raw, current_rgb),
                rgb_canvas_sha256=arr_hash(current_canvas), previous_canvas_sha256=arr_hash(history_canvas))
    return idx, info, current_canvas, history_canvas


def main():
    cv2.setNumThreads(1)
    CAMERA.mkdir(exist_ok=True)
    summary, ownership = {}, {}
    for role in ROLES:
        rr = rows(role)
        audit = [None] * len(rr)
        columns = ["rgb", "previous"]
        arrays = [np.lib.format.open_memmap(CAMERA / f"{role}_{c}.part.npy", mode="w+", dtype="u1",
                                           shape=(len(rr), H, W, 3)) for c in columns]
        ordered = sorted(enumerate(rr), key=lambda it: (it[1]["session"], it[1]["camera_stamp_ns"]))
        with ThreadPoolExecutor(max_workers=3) as pool:
            for count, (i, item, rgb, prev) in enumerate(pool.map(one, ordered), 1):
                audit[i] = item
                arrays[0][i], arrays[1][i] = rgb, prev
                if count % 100 == 0 or count == len(rr):
                    save_json(HERE / "camera_progress.json", dict(role=role, processed=count, total=len(rr), utc=utc()))
                    print(role, count, len(rr), flush=True)
        for name, array in zip(columns, arrays):
            array.flush()
            (CAMERA / f"{role}_{name}.part.npy").replace(CAMERA / f"{role}_{name}.npy")
        has = np.array([a["previous"] is not None for a in audit], bool)
        save_array(CAMERA / f"{role}_available.npy", has)
        target = CAMERA / f"{role}.jsonl"
        tmp = target.with_suffix(".part")
        tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in audit))
        tmp.replace(target)
        ages, receipts = [], []
        for a in audit:
            for msg in (a["current"], a["previous"]):
                if msg is not None:
                    key = (a["session"], msg["stamp_ns"])
                    assert ownership.setdefault(key, role) == role
            if a["previous"]:
                ages.append(a["current"]["stamp_ns"] - a["previous"]["stamp_ns"])
                receipts.append(a["current"]["receipt_ns"] - a["previous"]["receipt_ns"])
        summary[role] = dict(frames=len(audit), available=int(has.sum()), actions=dict(Counter(a["action"] for a in audit)),
                             current_equal_raw=sum(bool(a["current_raw_equals_release"]) for a in audit),
                             header_age_range_ns=[min(ages), max(ages)], receipt_age_range_ns=[min(receipts), max(receipts)],
                             manifest_sha256=LOCK["manifest_sha256"][role + ".jsonl"],
                             files={p.name: digest(p) for p in [target] + [CAMERA / f"{role}_{n}.npy" for n in columns + ["available"]]})
    save_json(HERE / "camera_audit.json", dict(utc=utc(), splits=summary, shared_cross_split_messages=0,
              protocol=digest(HERE / "protocol.json"), selection_source=digest(HERE / "prepare_camera.py"),
              camera_decoder=digest(Path(sys.modules[decode_rgb.__module__].__file__)), unreadable_tails=UNREADABLE_TAIL))


if __name__ == "__main__":
    main()
