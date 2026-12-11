"""Verify the October checkpoint's project-data exposure against the frozen R2 rows."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2


HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DATA = PAPER.parents[4]
RELEASE = DATA / "field_boundary_fusion_R2_20261127"
OLD = DATA / "multimodal_release_review_20261019_j9jklvmv/full_dataset"
EXPERIMENT = (DATA / "multimodal_training_20261019_i6p36e30"
              / "comparisons_5frame_20261020")
CAMERA = PAPER / "camera_history_current_lidar80"


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    cv2.setNumThreads(1)
    plan = load(EXPERIMENT / "fusion/training_20261022/plan.json")
    init_plan = load(EXPERIMENT / "expanded_training_20261020/plan.json")
    split = OLD / plan["split_directory"]
    lock = load(PAPER / "split_lock.json")
    camera_audit = load(CAMERA / "camera_audit.json")["splits"]
    source_hashes = {}

    def verify(path, expected=None):
        digest = sha(path.read_bytes())
        assert expected is None or digest == expected, str(path)
        source_hashes[str(path.relative_to(DATA))] = digest

    verify(split / "split_manifest.json", plan["split_manifest_sha256"])
    verify(split / "verification.json", plan["split_verification_sha256"])
    assert load(split / "verification.json")["passed"]
    verify(OLD / "manifest.json")
    manifest = load(OLD / "manifest.json")
    labels = load(PAPER / "training_protocol.json")["labels"]
    assert manifest["class_order"] == ["未收割", "道路", "已收割", "不可通行"]
    assert manifest["ignore_label"] == 255
    assert labels == {"0": "未收割作物", "1": "道路", "2": "已收区", "3": "不可通行区", "255": "忽略"}
    old_samples = {r["sample_id"]: r for r in manifest["records"]}
    verify(OLD / "annotations_manifest.json")
    old_annotations = defaultdict(set)
    for a in load(OLD / "annotations_manifest.json")["records"]:
        old_annotations[a["canonical_id"]].add(a["source_annotation_sha256"])
    verify(OLD / "source_associations.json")
    associations = {r["sample_id"]: r for r in load(OLD / "source_associations.json")["records"]}
    verify(split / "causal_clips.json")
    clips = {r["anchor_sample_id"]: r for r in load(split / "causal_clips.json")["records"]}

    old = {}
    old_summary = {}
    for part in ("train", "val"):
        rel = f"modalities_on_5frame_subset/fusion/{part}.jsonl"
        verify(split / rel, plan["manifests"][rel])
        samples = rows(split / rel)
        ids = [r["sample_id"] for r in samples]
        assert len(set(ids)) == len(ids) == plan["counts"][part]
        # Both task-specific initializations used the same underlying anchor samples.
        for modality in ("image_only", "point_only"):
            rel = f"modalities_on_5frame_subset/{modality}/{part}.jsonl"
            verify(split / rel, init_plan["manifests"][rel])
            assert ids == [r["sample_id"] for r in rows(split / rel)]
        group = defaultdict(set)
        sessions = Counter()
        for r in samples:
            sid = r["sample_id"]
            metadata = old_samples[sid]
            frames = clips[sid]["frames"]
            session = metadata["source_session"]
            assert r["family"] == metadata["family"] == clips[sid]["family"]
            assert r["split"] == part and r["ignore_label"] == 255
            assert [f["path"] for f in frames] == r["inputs"]["causal_images"] and len(frames) == 5
            assert frames[-1]["header_ns"] == metadata["camera_stamp_ns"]
            sessions[session] += 1
            group["sessions"].add(session)
            group["anchors"].add(sid)
            group["families"].add(r["family"])
            group["lidar_headers"].add(associations[sid]["lidar_stamp_ns"])
            group["anchor_camera_headers"].add(frames[-1]["header_ns"])
            group["anchor_camera_payloads"].add(frames[-1]["payload_sha256"])
            group["annotation_sha256"].update(old_annotations[sid])
            for f in frames:
                group["all_camera_headers"].add(f["header_ns"])
                group["all_camera_payloads"].add(f["payload_sha256"])
                group["all_camera_bgr_pixel_sha256"].add(f["decoded_pixel_sha256"])
        old[part] = group
        old_summary[part] = {"unique_counts": {k: len(v) for k, v in group.items()},
                             "frames_per_session": dict(sorted(sessions.items()))}

    ann_index = RELEASE / "annotations.jsonl"
    verify(ann_index, lock["source_files"]["all_annotation_versions"]["sha256"])
    annotations = defaultdict(set)
    for r in rows(ann_index):
        if r["type"] != "image_only":
            annotations[r["sample_id"]].add(r["sha256"])
    new_summary = {}
    comparisons = {}
    for part in ("train", "validation", "test"):
        name = f"{part}.jsonl"
        verify(PAPER / name, lock["manifest_sha256"][name])
        verify(CAMERA / "camera" / name, camera_audit[part]["files"][name])
        samples = rows(PAPER / name)
        camera = rows(CAMERA / "camera" / name)
        assert len(camera) == len(samples) == lock["splits"][part]["frames"]
        group = defaultdict(set)
        for i, (r, c) in enumerate(zip(samples, camera)):
            sid = r["sample_id"]
            assert (c["index"], c["sample_id"], c["session"], c["family"]) == (i, sid, r["session"], r["family"])
            assert r["camera_stamp_ns"] == c["current"]["stamp_ns"]
            assert c["current_raw_equals_release"] and annotations[sid]
            group["anchors"].add(sid)
            group["sessions"].add(r["session"])
            group["families"].add(r["family"])
            group["annotation_sha256"].update(annotations[sid])
            group["lidar_headers"].add(r["lidar_stamp_ns"])
            group["anchor_camera_headers"].add(c["current"]["stamp_ns"])
            group["anchor_camera_payloads"].add(c["current"]["cdr_sha256"])
            for f in (c["current"], c["previous"]):
                if f:
                    group["all_camera_headers"].add(f["stamp_ns"])
                    group["all_camera_payloads"].add(f["cdr_sha256"])
            if part in ("validation", "test"):
                # October stored OpenCV BGR pixel hashes. The R2 camera audit stored RGB hashes.
                bgr = cv2.imread(str(RELEASE / r["frame_dir"] / "image.png"), cv2.IMREAD_COLOR)
                assert bgr is not None and bgr.shape == (1240, 1624, 3), sid
                assert sha(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) == c["current"]["rgb_sha256"], sid
                group["all_camera_bgr_pixel_sha256"].add(sha(bgr))
        new_summary[part] = {"frames": len(samples),
                             "unique_counts": {k: len(v) for k, v in group.items()},
                             "frames_per_session": dict(sorted(Counter(r["session"] for r in samples).items()))}
        comparisons[part] = {}
        for source, legacy in old.items():
            counts = {k: len(v & legacy[k]) for k, v in group.items()}
            comparisons[part][source] = counts
            if part in ("validation", "test"):
                assert not any(counts.values()), (part, source, counts)
            else:
                assert counts["anchors"] == len(legacy["anchors"]), (source, counts)

    result = {
        "class_id_mapping_old_to_current": {str(i): i for i in (0, 1, 2, 3, 255)},
        "old_class_order": manifest["class_order"], "current_labels": labels,
        "legacy_sample_exposure": old_summary, "current_splits": new_summary,
        "shared_unique_keys_with_legacy": comparisons,
        "checkpoint_scope": "fusion_vit_single 与 fusion_vit_temporal，包括初始化两分支的项目样本。"
                            "十月训练和选模列表纳入审计，留出的十月测试样本不计为训练或选模曝光。",
        "comparison_scope": "all_camera 在十月涵盖锚点及四张因果历史；R2 时间和消息载荷涵盖当前与已核验可用前帧。"
                            "像素哈希对比仅在南北区逐帧解码当前原图，以 BGR 同十月全部相机输入比对。"
                            "标注散列包括同源增强和修订版本，点云时间为源雷达消息头时间。",
        "input_reuse": "十月基于样本缓存的特征、预测、对齐和五帧索引均不覆盖本次南北区；"
                       "需从本次相机和雷达按模型输入契约重算。类别索引可直接沿用。",
        "independence_scope": "南北区原始观测均独立于这两个十月权重的项目训练和选模输入。"
                              "论文北区已多轮评测，这是既有测试区上的迁移评测。",
        "source_sha256": source_hashes,
    }
    out = HERE / "split_audit.json"
    part_path = out.with_suffix(".tmp")
    part_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    part_path.replace(out)
    print(out, json.dumps(comparisons["test"], ensure_ascii=False))


if __name__ == "__main__":
    main()
