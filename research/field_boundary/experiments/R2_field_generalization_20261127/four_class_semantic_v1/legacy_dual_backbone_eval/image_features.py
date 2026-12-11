"""Frozen DINOv2-S/14 camera tokens and receipt-causal original five-frame clips."""
import hashlib
import json
import os
import sqlite3
import struct
import sys
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

if "--source-index" not in sys.argv:
    import numpy as np
    from PIL import Image

HERE = Path(__file__).resolve().parent
CACHE = HERE / "image_cache"
DATA = next(p for p in HERE.parents if (p / "field_boundary_fusion_R2_20261127").is_dir())
LEGACY = DATA / "multimodal_training_20261019_i6p36e30/comparisons_5frame_20261020"
WEIGHTS = LEGACY / "vit_temporal/pretrained"
MODEL_SHA = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
AUDIT = HERE.parent / "camera_history_current_lidar80"
TOPIC = "/camera/image_raw"


class IncompleteClip(ValueError):
    """This anchor lacks five distinct receipt-causal frames at the archived cadence."""


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    os.replace(tmp, path)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def checked_array(path, expected):
    s = path.stat()
    if _verify_token(path, s.st_size, s.st_mtime_ns) != expected:
        raise ValueError(f"Token digest changed: {path}")
    feature = np.load(path, allow_pickle=False)
    if feature.shape != (1369, 384) or feature.dtype != np.float32 or not np.isfinite(feature).all():
        raise ValueError(f"Invalid DINO tokens: {path}")
    return feature


@lru_cache(maxsize=8192)
def _verify_token(path, size, mtime_ns):
    return file_hash(path)


def load_sequence(sample_id, temporal=False):
    """Return original T x 1369 x 384 tokens and causal float32 seconds, T=1 or 5."""
    if Path(sample_id).name != sample_id:
        raise ValueError(f"Invalid sample ID: {sample_id}")
    row = read(CACHE / ("temporal" if temporal else "current") / f"{sample_id}.json")
    if row["sample_id"] != sample_id or row["model_sha256"] != MODEL_SHA:
        raise ValueError(f"Unexpected image cache identity: {sample_id}")
    if not row["complete"]:
        raise IncompleteClip(f"{sample_id}: {row['reason']}")
    f = row["frames"]
    stamps = np.array([v["stamp_ns"] for v in f], np.int64)
    if (len(f) != (5 if temporal else 1) or any(c["receipt_ns"] > f[-1]["receipt_ns"] for c in f)
            or not np.all((np.diff(stamps) > 0) & (np.diff(stamps) <= 150_000_000))):
        raise ValueError(f"Invalid temporal index: {sample_id}")
    features = np.stack([checked_array(CACHE / v["tokens"], v["token_sha256"]) for v in f])
    return features, ((stamps - stamps[-1]).astype(np.float64) / 1e9).astype(np.float32)


class Encoder:
    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, Dinov2Model
        if file_hash(WEIGHTS / "model.safetensors") != MODEL_SHA:
            raise ValueError("Original DINO checkpoint checksum mismatch")
        self.torch = torch
        self.model, info = Dinov2Model.from_pretrained(WEIGHTS, local_files_only=True, output_loading_info=True)
        if info["missing_keys"] or info["unexpected_keys"] or info["mismatched_keys"]:
            raise ValueError(info)
        self.model.eval().requires_grad_(False).cuda()
        self.processor = AutoImageProcessor.from_pretrained(WEIGHTS, local_files_only=True)

    def encode(self, rgb):
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (1240, 1624, 3):
            raise ValueError(f"Expected full-resolution RGB, got {rgb.shape}, {rgb.dtype}")
        height, width = rgb.shape[:2]
        ratio = min(518 / width, 518 / height)
        rw, rh = round(width * ratio), round(height * ratio)
        im = Image.new("RGB", (518, 518), (128, 128, 128))
        im.paste(Image.fromarray(rgb).resize((rw, rh), Image.Resampling.BILINEAR),
                 ((518 - rw) // 2, (518 - rh) // 2))
        values = self.processor(images=im, do_resize=False, do_center_crop=False,
                                return_tensors="pt")["pixel_values"].cuda()
        with self.torch.inference_mode():
            features = self.model(pixel_values=values).last_hidden_state[0, 1:].cpu().numpy()
        if features.shape != (1369, 384) or features.dtype != np.float32 or not np.isfinite(features).all():
            raise ValueError("DINO output violates original float32 contract")
        return features

    def old_fixture(self):
        old = LEGACY / "expanded_training_20261020"
        ck = read(old / "vit_cache.json")
        if not ck["passed"] or ck["backbone_sha256"] != MODEL_SHA:
            raise ValueError("Original cache manifest inconsistent")
        key, entry = next((k, v) for k, v in ck["index"].items() if k.endswith("|normal"))
        src = DATA / "multimodal_release_review_20261019_j9jklvmv/full_dataset" / key.split("|")[0]
        old_features = checked_array(old / entry["path"], entry["sha256"])
        with Image.open(src) as im:
            current = self.encode(np.asarray(im.convert("RGB")))
        delta = abs(current - old_features)
        if not np.allclose(current, old_features, atol=3e-4, rtol=1e-4):
            raise ValueError(f"Feature reproduction failed: max {delta.max()}, mean {delta.mean()}")
        return dict(image=str(src), source_sha256=file_hash(src), legacy_token_sha256=entry["sha256"],
                    max_abs=float(delta.max()), mean_abs=float(delta.mean()), exact=np.array_equal(current,old_features))


def save_tokens(encoder, rgb, ref):
    actual = hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()
    if ref.get("rgb_sha256", actual) != actual:
        raise ValueError(f"Decoded RGB hash mismatch: {ref}")
    dest = CACHE / "tokens" / (actual + ".npy")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        feature = encoder.encode(rgb)
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("wb") as f:
            np.save(f, feature, allow_pickle=False)
        os.replace(tmp, dest)
    return dict(ref, rgb_sha256=actual, tokens=str(dest.relative_to(CACHE)), token_sha256=file_hash(dest))


def audited_rows():
    all_rows = []
    lock = read(HERE.parent / "split_lock.json")
    report = read(AUDIT / "camera_audit.json")
    for role in ("validation", "test"):
        paper = HERE.parent / f"{role}.jsonl"
        camera = AUDIT / "camera" / paper.name
        if (file_hash(paper) != lock["manifest_sha256"][paper.name]
                or file_hash(camera) != report["splits"][role]["files"][paper.name]):
            raise ValueError(f"Frozen frame index changed: {role}")
        manifest = [json.loads(l) for l in paper.read_text().splitlines()]
        refs = [json.loads(l) for l in camera.read_text().splitlines()]
        if len(refs) != len(manifest):
            raise ValueError(f"Mismatched row count: {role}")
        for r, a in zip(manifest, refs):
            if (r["sample_id"] != a["sample_id"] or r["session"] != a["session"]
                    or r["camera_stamp_ns"] != a["current"]["stamp_ns"] or not a["current_raw_equals_release"]):
                raise ValueError(f"Current source mismatch: {r['sample_id']}")
            all_rows.append((role, r, a))
    return all_rows


def current_only(encoder, row, a):
    path = DATA / "field_boundary_fusion_R2_20261127" / row["frame_dir"] / "image.png"
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    return [save_tokens(encoder, rgb, a["current"])]


def clip_refs(current):
    """Candidate headers from camera messages only, anchored at both observed clock times."""
    from prepare_camera import connect, shards, UNREADABLE_TAIL
    db = Path(current["db"])
    upper = current["receipt_ns"]
    stamp = current["stamp_ns"]
    # A backlogged current message can arrive almost two seconds after capture.
    # Cover the header-time window as well as the receiver's clock window.
    lower = min(upper, stamp) - 2_000_000_000
    rows = []
    for low, high, path in shards(db.parent):
        if high < lower or low > upper:
            continue
        if str(path) in UNREADABLE_TAIL:
            raise RuntimeError(f"Unreadable candidate recorder shard: {path}")
        with closing(connect(path)) as con:
            sql = ("SELECT m.id, m.timestamp, substr(m.data,1,12) FROM messages m "
                   "WHERE m.timestamp BETWEEN ? AND ? AND m.topic_id="
                   "(SELECT id FROM topics WHERE name=? AND type='sensor_msgs/msg/Image')")
            for mid, received, head in con.execute(sql, (lower, upper, TOPIC)):
                if head[:2] != b'\x00\x01':
                    raise ValueError("Unexpected CDR endianness")
                seconds, ns = struct.unpack_from("<iI", head, 4)
                t = seconds * 10**9 + ns
                if stamp - 600_000_000 <= t <= stamp:
                    rows.append(dict(stamp_ns=t, receipt_ns=received, db=str(path), id=mid))
    rows.sort(key=lambda a: a["stamp_ns"])
    if not rows or any(rows[-1][k] != current[k] for k in rows[-1]):
        raise ValueError(f"Camera anchor missing or ambiguous: {current}")
    rows = rows[-5:]
    gaps = np.diff([r["stamp_ns"] for r in rows])
    if len(rows) != 5:
        return rows, "fewer_than_five_causal_frames"
    if not np.all((gaps > 0) & (gaps <= 150_000_000)):
        return rows, "cadence_or_duplicate_stamp"
    return rows, None


def main(refresh_clips=False):
    sys.path.insert(0, str(AUDIT))
    from prepare_camera import camera_message
    encoder = Encoder()
    CACHE.mkdir(exist_ok=True)
    fixture = encoder.old_fixture()
    atomic_json(CACHE / "original_feature_check.json", fixture)
    rows = audited_rows()
    status = dict(started=timestamp(), total=len(rows), roles=["validation","test"], fixture=fixture,
                  current_ready=0, temporal_processed=0, temporal_complete=0)
    for stage in ("current", "temporal"):
        for role, row, a in rows:
            sid = row["sample_id"]
            path = CACHE / stage / (sid + ".json")
            if path.is_file():
                index = read(path)
                if (index["model_sha256"] != MODEL_SHA or index["camera_cdr_sha256"] != a["current"]["cdr_sha256"]
                        or index["role"] != role or index["sample_id"] != sid):
                    raise ValueError(f"Stale index: {path}")
            refresh = refresh_clips and stage == "temporal"
            refs, reason = None, None
            if refresh and path.is_file():
                refs, reason = clip_refs(a["current"])
                identity = [(f["db"], f["id"]) for f in refs]
                archived = [(f["db"], f["id"]) for f in index["frames"]]
                refresh = identity != archived or index["reason"] != reason
                if refresh:
                    print("revised_camera_index", role, sid, index["reason"], reason, flush=True)
            if not path.is_file() or refresh:
                frames, reason = [], None
                if stage == "current":
                    frames = current_only(encoder, row, a)
                else:
                    refs, reason = clip_refs(a["current"])
                    if reason:
                        frames = refs
                    else:
                        for ref in refs[:-1]:
                            verified, rgb = camera_message(Path(ref["db"]),ref["id"])
                            if any(verified[k] != v for k,v in ref.items()) or verified["frame_id"] != a["current"]["frame_id"]:
                                raise ValueError(f"Camera receipt or optical frame mismatch: {ref}")
                            frames.append(save_tokens(encoder, rgb, verified))
                        frames.extend(read(CACHE / "current" / path.name)["frames"])
                index = dict(sample_id=sid, role=role, session=row["session"], complete=reason is None,
                             reason=reason, model_sha256=MODEL_SHA, camera_cdr_sha256=a["current"]["cdr_sha256"],
                             frames=frames)
                atomic_json(path, index)
            if stage == "current":
                status["current_ready"] += 1
            else:
                status["temporal_processed"] += 1
                status["temporal_complete"] += index["complete"]
            status.update(stage=stage, updated=timestamp(), last_sample=sid)
            atomic_json(CACHE / "status.json", status)
            if (status["current_ready"] if stage == "current" else status["temporal_processed"]) % 25 == 0:
                print(stage, role, status["current_ready"], status["temporal_processed"], status["temporal_complete"], flush=True)
    status.update(stage="done", finished=timestamp())
    atomic_json(CACHE / "status.json", status)


def verify_indexes():
    """Audit frozen frame identities, all unique token hashes and five-frame eligibility."""
    roles = {}
    proofs = {}
    seen_roles = {}
    old_clips = read(DATA / "multimodal_release_review_20261019_j9jklvmv/full_dataset/causal_clips.json")
    old_ids = {v["anchor_sample_id"] for v in old_clips["records"]}
    old_stamps = {f["header_ns"] for v in old_clips["records"] for f in v["frames"]}
    for role, row, a in audited_rows():
        sid = row["sample_id"]
        stats = roles.setdefault(role, Counter())
        current = read(CACHE / "current" / (sid + ".json"))
        temporal = read(CACHE / "temporal" / (sid + ".json"))
        for record in (current, temporal):
            if (record["sample_id"] != sid or record["role"] != role or record["session"] != row["session"]
                    or record["camera_cdr_sha256"] != a["current"]["cdr_sha256"] or record["model_sha256"] != MODEL_SHA):
                raise ValueError(f"Identity mismatch: {sid}")
        f0 = current["frames"]
        if len(f0) != 1 or not current["complete"] or any(f0[0][k] != v for k,v in a["current"].items()):
            raise ValueError(f"Unexpected current frame: {sid}")
        stats["current"] += 1
        stats["matches_old_sample_id"] += sid in old_ids
        stats["matches_old_camera_stamp"] += row["camera_stamp_ns"] in old_stamps
        available = temporal["complete"]
        if available:
            f = temporal["frames"]
            if (len(f) != 5 or f[-1] != f0[0]
                    or any(Path(r["db"]).parent.parent.name != row["session"] for r in f)
                    or any(r["receipt_ns"] > f[-1]["receipt_ns"] for r in f)
                    or any(not 0 < r2["stamp_ns"]-r1["stamp_ns"] <= 150_000_000 for r1,r2 in zip(f,f[1:]))):
                raise ValueError(f"Five-frame source or causal mismatch: {sid}")
            stats["complete_five"] += 1
            if a["previous"] and a["previous"]["cdr_sha256"] == f[-2]["cdr_sha256"]:
                stats["penultimate_matches_audited_previous"] += 1
        else:
            stats[temporal["reason"]] += 1
        for r in (temporal["frames"] if available else f0):
            if seen_roles.setdefault((row["session"],r["stamp_ns"]),role) != role:
                raise ValueError(f"Cross-split camera identity: {sid}")
            name = r["tokens"]
            if name != f"tokens/{r['rgb_sha256']}.npy":
                raise ValueError(f"Feature content address changed: {sid}")
            if name not in proofs:
                checked_array(CACHE / name,r["token_sha256"])
                proofs[name] = r["token_sha256"]
            elif proofs[name] != r["token_sha256"]:
                raise ValueError(f"Conflicting token hashes: {sid}")
    out = dict(verified_utc=timestamp(), original_model_sha256=MODEL_SHA,
               original_fixture=read(CACHE / "original_feature_check.json"),
               roles=roles, verified_unique_token_files=len(proofs), source_camera_labels_used=False,
               historical_original_clips=len(old_ids))
    atomic_json(CACHE / "verification.json",out)
    print(json.dumps(out,ensure_ascii=False),flush=True)


def _camera_shard(path):
    """Read only the metadata columns and the 12-byte ROS camera header from each image."""
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)) as conn:
        topic = conn.execute("SELECT id FROM topics WHERE name=? AND type='sensor_msgs/msg/Image'",
                             (TOPIC,)).fetchone()
        if topic is None:
            return []
        conn.execute("BEGIN")
        refs = []
        for mid, received in conn.execute("SELECT id, timestamp FROM messages WHERE topic_id=?", topic):
            with conn.blobopen("messages","data",mid,readonly=True) as blob:
                head = blob.read(12)
            if head[:2] != b'\x00\x01':
                raise ValueError(f"Unexpected image encoding: {path}, {mid}")
            sec, ns = struct.unpack_from("<iI",head,4)
            refs.append((sec*10**9+ns,received,str(path),mid))
        return refs


def source_index_audit():
    """Independently choose old-style eligible clips using complete per-session camera headers."""
    from bisect import bisect_left, bisect_right
    from concurrent.futures import ThreadPoolExecutor
    from collections import defaultdict
    by_session = defaultdict(list)
    for role, r, a in audited_rows():
        by_session[r["session"]].append((role,r,a))
    damaged = read(AUDIT / "camera_audit.json")["unreadable_tails"]
    out = dict(checked=0,mismatches=[],sessions={},source="SQLite /camera/image_raw CDR headers",
               rule="All same-session camera headers with header<=anchor and receipt<=anchor; final five must have positive consecutive gaps <=150ms")
    for session, rr in by_session.items():
        bag = Path(rr[0][2]["current"]["db"]).parent
        if bag.parent.name != session:
            raise ValueError(f"Incorrect rosbag path for {session}")
        files = sorted(bag.glob("*.db3"))
        latest = max(a["current"]["receipt_ns"] for _,_,a in rr)
        omit = {str(f):damaged[str(f)]["conservative_lower_ns"] for f in files if str(f) in damaged}
        if any(first <= latest for first in omit.values()):
            raise ValueError(f"Unreadable segment overlaps evaluated receive times: {session}")
        files = [f for f in files if str(f) not in omit]
        refs = []
        with ThreadPoolExecutor(3) as pool:
            for i,entries in enumerate(pool.map(_camera_shard,files)):
                refs.extend(entries)
                if i % 25 == 0:
                    print("source headers", session, i+1, "/", len(files), len(refs), flush=True)
        refs.sort()
        stamps = [r[0] for r in refs]
        delays = [r[1]-r[0] for r in refs]
        info = dict(scanned_shards=len(files), unreadable_shards_after_all_anchors=omit,
                    anchors=len(rr), camera_messages=len(stamps), minimum_clock_difference_ns=min(delays),
                    maximum_clock_difference_ns=max(delays), latest_anchor_receipt_ns=latest)
        for role, row, a in rr:
            current = a["current"]
            t, received = current["stamp_ns"], current["receipt_ns"]
            # Four intervals of at most 150 ms span at most 600 ms for five frames.
            # This header-only range is exact; eligibility has no lower limit on receipt.
            selected = [r for r in refs[bisect_left(stamps,t-600_000_000):bisect_right(stamps,t)]
                        if r[1] <= received][-5:]
            if selected[-1] != (t,received,current["db"],current["id"]):
                raise ValueError(f"Full camera stream does not identify {row['sample_id']}")
            gaps = [b[0]-a[0] for a,b in zip(selected,selected[1:])]
            complete = len(selected)==5 and all(0 < g <= 150_000_000 for g in gaps)
            sid = row["sample_id"]
            rec = read(CACHE / "temporal" / (sid+".json"))
            stored = [(x["stamp_ns"],x["receipt_ns"],x["db"],x["id"]) for x in rec["frames"]]
            if selected != stored or complete != rec["complete"]:
                out["mismatches"].append(dict(sample_id=sid,role=role,complete=complete,expected=selected,stored=stored))
            out["checked"] += 1
        out["sessions"][session]=info
        atomic_json(CACHE/"full_header_audit.json",out)
    out["verified_utc"]=timestamp()
    out["passed"] = len(out["mismatches"]) == 0 and out["checked"] == 530
    atomic_json(CACHE/"full_header_audit.json",out)
    if not out["passed"]:
        raise ValueError(f'Unexpected source mismatches: {len(out["mismatches"])}')


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--refresh-clips",action="store_true")
    parser.add_argument("--source-index",action="store_true")
    args = parser.parse_args()
    if args.source_index:
        source_index_audit()
    elif args.verify_only:
        verify_indexes()
    else:
        main(refresh_clips=args.refresh_clips)
