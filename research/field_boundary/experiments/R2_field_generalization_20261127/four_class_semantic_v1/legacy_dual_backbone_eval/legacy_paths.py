"""Frozen archive, paper manifests and transfer-evaluation output paths."""
from pathlib import Path
import hashlib
import json
import os
import sys

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DATA = next(p for p in HERE.parents if (p / "field_boundary_fusion_R2_20261127").is_dir())
OLD = DATA / "multimodal_training_20261019_i6p36e30/comparisons_5frame_20261020"
EXTRA = OLD / "expanded_training_20261020"
FUSION = OLD / "fusion/training_20261022"
sys.path[:0] = [str(FUSION), str(EXTRA)]
GRAPH_CACHE = Path(os.environ.get("AUTOHAR_LEGACY_GRAPHS", "/tmp/autohar_paper1_legacy_geometry_v1"))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(path)


def rows(role):
    assert role in ("validation", "test")
    lock = read(PAPER / "split_lock.json")
    path = PAPER / (role + ".jsonl")
    assert sha(path) == lock["manifest_sha256"][path.name]
    items = [json.loads(s) for s in path.read_text().splitlines()]
    assert len({r["sample_id"] for r in items}) == len(items) == lock["splits"][role]["frames"]
    return items


def checkpoint(variant):
    return FUSION / ("fusion_vit_" + variant) / "training" / "best.pt"
