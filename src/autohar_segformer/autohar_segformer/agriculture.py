"""Small, explicit human-annotation workflow; no prediction-to-ground-truth conversion."""
import argparse
import base64
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import numpy as np
from PIL import Image, ImageDraw

TAXONOMY = "autohar_work_area_v1"
NAMES = ["unharvested_rice", "road", "harvested_area", "other"]
UNKNOWN = 65535


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def resolve(root, name):
    p = Path(name)
    return p if p.is_absolute() else root / p


def check_labels(a):
    if a.ndim != 2 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError("labels must be a 2D integer array")
    if not np.isin(a, [0, 1, 2, 3, UNKNOWN]).all():
        raise ValueError("only class IDs 0..3 and unknown 65535 are allowed")


def polygon_crossings(points):
    """Return proper nonadjacent edge crossings; an explicit closing vertex is allowed."""
    p = np.asarray(points, dtype=float)
    if np.array_equal(p[0], p[-1]):
        p = p[:-1]
    def orient(a, b, c):
        v, w = b-a, c-a
        return v[0]*w[1]-v[1]*w[0]
    crossings = []
    for i in range(len(p)):
        a, b = p[i], p[(i+1) % len(p)]
        for j in range(i+2, len(p)):
            if i == 0 and j == len(p)-1:
                continue
            c, d = p[j], p[(j+1) % len(p)]
            if orient(a,b,c)*orient(a,b,d) < 0 and orient(c,d,a)*orient(c,d,b) < 0:
                crossings.append((i, j))
    return crossings



def annotation_mask(annotation, sample):
    for key in ("sample_id", "image_sha256"):
        expected = sample["id"] if key == "sample_id" else sample[key]
        if annotation.get(key) != expected:
            raise ValueError("annotation identity mismatch: " + key)
    if (annotation.get("taxonomy_id") != TAXONOMY
            or annotation.get("source") != "human_polygons"
            or annotation.get("reviewed") is not True
            or not str(annotation.get("reviewer", "")).strip()):
        raise ValueError("explicit human review, reviewer and matching taxonomy required")
    w, h = sample["width"], sample["height"]
    canvas = Image.new("I", (w, h), UNKNOWN)
    draw = ImageDraw.Draw(canvas)
    polygons = annotation.get("polygons", [])
    if not isinstance(polygons, list):
        raise ValueError("polygons must be a list")
    for polygon in polygons:
        label = polygon["label"]
        if type(label) is not int or label not in (0, 1, 2, 3, UNKNOWN):
            raise ValueError("invalid polygon class")
        xy = np.asarray(polygon["points"], dtype=float)
        if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3
                or not np.isfinite(xy).all()
                or (xy < 0).any() or (xy[:, 0] >= w).any() or (xy[:, 1] >= h).any()):
            raise ValueError("polygon points must be finite and inside the source image")
        area = abs(np.dot(xy[:, 0], np.roll(xy[:, 1], 1))
                   - np.dot(xy[:, 1], np.roll(xy[:, 0], 1))) / 2
        if area < 1:
            raise ValueError("degenerate polygon")
        if polygon_crossings(xy):
            raise ValueError("self-intersecting polygon; revise the crossing boundary")
        draw.polygon([tuple(point) for point in xy], fill=label)
    mask = np.asarray(canvas, dtype=np.uint16)
    if not np.any(mask != UNKNOWN):
        raise ValueError("review contains no labelled pixels")
    return mask


def load_manifest(path):
    path = Path(path).resolve()
    data = read_json(path)
    if data.get("taxonomy_id") != TAXONOMY or data.get("unknown_id") != UNKNOWN:
        raise ValueError("dataset taxonomy/unknown mismatch")
    if not data.get("samples"):
        raise ValueError("empty sample manifest")
    ids, hashes, groups = set(), {}, {}
    intervals = []
    summary = {}
    for s in data["samples"]:
        if s["id"] in ids:
            raise ValueError("duplicate sample ID")
        ids.add(s["id"])
        split = s["split"]
        if split not in ("development", "train", "validation", "test"):
            raise ValueError("invalid split")
        if s.get("used_for_development") and split in ("validation", "test"):
            raise ValueError("previous diagnostic samples cannot become an independent holdout")
        image = resolve(path.parent, s["image"])
        if sha256(image) != s["image_sha256"]:
            raise ValueError("image hash mismatch: " + s["id"])
        with Image.open(image) as im:
            if im.size != (s["width"], s["height"]) or im.mode != "RGB":
                raise ValueError("expected source-sized RGB image")
        for mapping, key in ((hashes, s["image_sha256"]),
                             (groups, (s["session_id"], s["scene_group"]))):
            if key in mapping and mapping[key] != split:
                raise ValueError("duplicate image or scene group across splits")
            mapping[key] = split
        start, end = s["time_block_s"]
        if not (np.isfinite([start, end]).all() and 0 <= start < end):
            raise ValueError("invalid time block")
        for session, a, b, other_split in intervals:
            if (session == s["session_id"] and other_split != split
                    and start < b + 60 and a < end + 60):
                raise ValueError("time blocks across splits need at least 60 seconds separation")
        intervals.append((s["session_id"], start, end, split))
        counts = np.zeros(4, dtype=np.int64)
        reviewed = s.get("annotation_status") == "human_reviewed"
        if reviewed:
            annotation = resolve(path.parent, s["annotation"])
            if sha256(annotation) != s["annotation_sha256"]:
                raise ValueError("annotation hash mismatch")
            expected = annotation_mask(read_json(annotation), s)
            mask_path = resolve(path.parent, s["mask"])
            if sha256(mask_path) != s["mask_sha256"]:
                raise ValueError("mask hash mismatch")
            with Image.open(mask_path) as im:
                mask = np.array(im)
            check_labels(mask)
            if not np.array_equal(mask, expected):
                raise ValueError("mask differs from reviewed human polygons")
            counts = np.bincount(mask[mask != UNKNOWN], minlength=4)
        elif s.get("mask") or s.get("annotation"):
            raise ValueError("pending samples must not carry usable training labels")
        row = summary.setdefault(split, {"samples": 0, "reviewed": 0, "class_pixels": [0]*4})
        row["samples"] += 1
        row["reviewed"] += int(reviewed)
        row["class_pixels"] = (np.asarray(row["class_pixels"]) + counts).tolist()
    ready = all(summary.get(split, {}).get("reviewed", 0) > 0
                and summary[split]["reviewed"] == summary[split]["samples"]
                and all(summary[split]["class_pixels"]) for split in ("train", "validation"))
    return data, {"splits": summary, "format_ready_for_training": ready,
                  "accuracy_established": False,
                  "note": "Readiness is only a format/coverage gate, not sufficient sample size or field independence."}


def confusion(truth, prediction):
    check_labels(truth)
    check_labels(prediction)
    if truth.shape != prediction.shape:
        raise ValueError("prediction must retain source image dimensions")
    valid = truth != UNKNOWN
    p = np.where(prediction[valid] == UNKNOWN, 4, prediction[valid])
    return np.bincount(truth[valid].astype(np.int64)*5 + p,
                       minlength=20).reshape(4, 5)


def scores(matrix):
    matrix = np.asarray(matrix)
    total = int(matrix.sum())
    if total == 0:
        raise ValueError("no reviewed pixels; IoU cannot be computed")
    tp = np.diag(matrix[:, :4])
    support, predicted = matrix.sum(axis=1), matrix[:, :4].sum(axis=0)
    union = support + predicted - tp
    rows = []
    for i, name in enumerate(NAMES):
        rows.append({"class": name, "support_pixels": int(support[i]),
                     "iou": float(tp[i]/union[i]) if union[i] else None,
                     "recall": float(tp[i]/support[i]) if support[i] else None,
                     "precision": float(tp[i]/predicted[i]) if predicted[i] else None})
    present = [r["iou"] for r in rows if r["iou"] is not None]
    return {"confusion_rows_truth_columns_prediction_0_1_2_3_unknown": matrix.tolist(),
            "reviewed_pixels": total, "unknown_prediction_pixels": int(matrix[:, 4].sum()),
            "known_prediction_coverage": float(matrix[:, :4].sum()/total),
            "per_class": rows, "mean_iou_nonempty_union": sum(present)/len(present),
            "scope": "Only human-reviewed pixels; unknown predictions count as false negatives."}


def prepare(workspace, output):
    # Read existing snapshots and one exactly identified camera message, never replay the bag.
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image as RosImage, PointCloud2
    from autohar_segformer.images import decode_rgb
    import yaml

    workspace, output = Path(workspace).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("output directory already exists")
    analysis = workspace / "data/analysis"
    session = Path("/media/router/Store/Lidar_Camera_Data/20260905T054704Z_field_all_unlimited")
    if not (session / "INVALID").is_file():
        raise ValueError("expected diagnostic source identity/INVALID marker")
    contract = read_json(workspace / "data_o/models/segformer-b0-ade20k/config.json")
    taxonomy = yaml.safe_load((workspace / "src/autohar_semantic_regions/config/work_area_classes.yaml").read_text())
    if ([c["name"] for c in taxonomy["classes"]] != NAMES
            or taxonomy["unknown"]["runtime_label"] != UNKNOWN):
        raise ValueError("shared taxonomy changed; review dataset contract")
    paired = analysis / "semantic_regions_20260917/real_bag_bounded"
    target = read_json(paired / "paired_status.json")["image_stamp_ns"]
    bag = session / "rosbag2"
    metadata = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    def stamp(msg):
        return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
    first = None
    for f in metadata["files"]:
        begin = f["starting_time"]["nanoseconds_since_epoch"]
        end = begin + f["duration"]["nanoseconds"]
        if not begin - 10**9 <= target <= end + 10**9:
            continue
        with sqlite3.connect((bag / f["path"]).as_uri() + "?mode=ro", uri=True) as db:
            rows = db.execute(
                "SELECT m.id,m.timestamp,m.data FROM messages m JOIN topics t ON m.topic_id=t.id "
                "WHERE t.name=? AND m.timestamp BETWEEN ? AND ? ORDER BY m.timestamp",
                ("/camera/image_raw", target-10**9, target+10**9))
            for message_id, bag_ns, raw in rows:
                message = deserialize_message(raw, RosImage)
                if stamp(message) == target:
                    first = (raw, {"source_db": f["path"], "message_id": message_id,
                                   "bag_timestamp_ns": bag_ns})
                    break
        if first:
            break
    if first is None:
        raise ValueError("exact original camera message not found; no nearest-frame substitution")
    output.mkdir(parents=True)
    (output / "images").mkdir()
    (output / "source").mkdir()
    entries = []
    for offset in (1000, 2100, 2700, 3300):
        sample_id = "field_20260905_" + str(offset)
        folder = analysis / "semantic_regions_audit_20260918" / ("minute_" + str(offset//60))
        if offset == 1000:
            raw, provenance = first
            cloud_path = paired / "paired_source.cdr"
        else:
            raw = (folder / "camera.cdr").read_bytes()
            cloud_path = folder / "source.cdr"
            provenance = {"existing_camera_cdr": str(folder / "camera.cdr"),
                          "existing_report": read_json(folder / "report.json")}
        message = deserialize_message(raw, RosImage)
        rgb = decode_rgb(message)
        cloud = deserialize_message(cloud_path.read_bytes(), PointCloud2)
        image_path = output / "images" / (sample_id + ".png")
        Image.fromarray(rgb).save(image_path)
        cdr_path = output / "source" / (sample_id + "_camera.cdr")
        cdr_path.write_bytes(raw)
        copied_cloud = output / "source" / (sample_id + "_cloud.cdr")
        shutil.copyfile(cloud_path, copied_cloud)
        entries.append(dict(
            id=sample_id, session_id=session.name, source_session=str(session), source_state="INVALID",
            scene_group="diagnostic_" + str(offset), time_block_s=[offset-5, offset+5],
            split="development", used_for_development=True, annotation_status="pending",
            image=str(image_path.relative_to(output)), image_sha256=sha256(image_path),
            width=message.width, height=message.height, encoding="RGB_from_bayer_gbrg8",
            camera_stamp_ns=stamp(message), camera_frame_id=message.header.frame_id,
            camera_cdr=str(cdr_path.relative_to(output)), camera_cdr_sha256=sha256(cdr_path),
            cloud_cdr=str(copied_cloud.relative_to(output)), cloud_cdr_sha256=sha256(copied_cloud),
            cloud_stamp_ns=stamp(cloud), cloud_frame_id=cloud.header.frame_id,
            source_points=cloud.width*cloud.height,
            camera_minus_cloud_ns=stamp(message)-stamp(cloud),
            association="context_only_not_calibrated_projection_or_point_truth",
            provenance=provenance))
    manifest = dict(schema_version=1, taxonomy_id=TAXONOMY, unknown_id=UNKNOWN,
                    classes=taxonomy["classes"], samples=entries,
                    current_model_class_count=len(contract["id2label"]),
                    masks="uint16 PNG, IDs 0..3, ignore 65535; never reduce labels",
                    holdout="None. All four diagnostic scenes were previously inspected.",
                    point_annotations="None. Image masks must not become independent point truth.")
    write_json(output / "manifest.json", manifest)
    write_annotation_page(output / "manifest.json", output / "annotate.html")
    _, audit = load_manifest(output / "manifest.json")
    write_json(output / "audit.json", audit)
    return audit


def write_annotation_page(manifest_path, output_path):
    manifest_path = Path(manifest_path).resolve()
    bundle = copy.deepcopy(read_json(manifest_path))
    for sample in bundle["samples"]:
        # JavaScript numbers cannot exactly represent ROS nanosecond timestamps.
        for key in ("camera_stamp_ns", "cloud_stamp_ns", "bag_timestamp_ns"):
            if key in sample:
                sample[key] = str(sample[key])
        sample["data_url"] = "data:image/png;base64," + base64.b64encode(
            resolve(manifest_path.parent, sample["image"]).read_bytes()).decode("ascii")
    template = Path(__file__).with_name("annotation.html").read_text(encoding="utf-8")
    encoded = base64.b64encode(json.dumps(bundle, ensure_ascii=False).encode()).decode()
    Path(output_path).write_text(template.replace("__BUNDLE_BASE64__", encoded), encoding="utf-8")


def import_annotations(manifest_path, annotations, output):
    data, _ = load_manifest(manifest_path)
    root, output = Path(manifest_path).resolve().parent, Path(output).resolve()
    if output.exists():
        raise ValueError("output directory already exists")
    incoming = read_json(annotations)
    matches = [s for s in data["samples"] if s["id"] == incoming.get("sample_id")]
    if len(matches) != 1:
        raise ValueError("unknown sample identity")
    mask = annotation_mask(incoming, matches[0])
    for sample in data["samples"]:
        for key in ("image", "mask", "annotation", "camera_cdr", "cloud_cdr"):
            if sample.get(key):
                sample[key] = str(resolve(root, sample[key]))
    output.mkdir(parents=True)
    sample = matches[0]
    mask_path, annotation_path = output / (sample["id"] + ".png"), output / (sample["id"] + ".json")
    Image.fromarray(mask).save(mask_path)
    write_json(annotation_path, incoming)
    sample.update(mask=mask_path.name, mask_sha256=sha256(mask_path),
                  annotation=annotation_path.name, annotation_sha256=sha256(annotation_path),
                  annotation_status="human_reviewed")
    write_json(output / "manifest.json", data)
    _, report = load_manifest(output / "manifest.json")
    write_json(output / "audit.json", report)
    return report


def evaluate(manifest_path, prediction_path, split):
    data, audit = load_manifest(manifest_path)
    root = Path(manifest_path).resolve().parent
    prediction_path = Path(prediction_path).resolve()
    prediction = read_json(prediction_path)
    if prediction.get("taxonomy_id") != TAXONOMY or not prediction.get("model_version"):
        raise ValueError("prediction manifest needs explicit agricultural taxonomy and model version")
    selected = [s for s in data["samples"] if s["split"] == split]
    if not selected or any(s["annotation_status"] != "human_reviewed" for s in selected):
        raise ValueError("split must contain reviewed samples; pending samples cannot silently disappear")
    items = prediction["samples"]
    if len({p["id"] for p in items}) != len(items):
        raise ValueError("duplicate prediction identity")
    lookup = {p["id"]: p for p in items}
    if set(lookup) != {s["id"] for s in selected}:
        raise ValueError("prediction identities must exactly cover the selected split")
    matrix = np.zeros((4, 5), dtype=np.int64)
    for sample in selected:
        item = lookup[sample["id"]]
        if item["image_sha256"] != sample["image_sha256"]:
            raise ValueError("prediction image identity mismatch")
        truth = np.array(Image.open(resolve(root, sample["mask"])))
        pred = np.array(Image.open(resolve(prediction_path.parent, item["labels"])))
        matrix += confusion(truth, pred)
    result = scores(matrix)
    result.update(split=split, model_version=prediction["model_version"],
                  independent_holdout=split == "test", samples=len(selected), dataset_audit=audit,
                  note="Scene/time/hash checks do not prove geographic independence; confirm acquisition groups.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--workspace", default=".")
    p.add_argument("--output-dir", required=True)
    p = sub.add_parser("audit")
    p.add_argument("--manifest", required=True)
    p = sub.add_parser("import")
    p.add_argument("--manifest", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--output-dir", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--manifest", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--split", choices=["development", "validation", "test"], required=True)
    p.add_argument("--report", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.workspace, args.output_dir)
    elif args.command == "audit":
        result = load_manifest(args.manifest)[1]
    elif args.command == "import":
        result = import_annotations(args.manifest, args.annotations, args.output_dir)
    else:
        result = evaluate(args.manifest, args.predictions, args.split)
        with Path(args.report).open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
