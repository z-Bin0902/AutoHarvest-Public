"""Build reusable, label-independent exhaustive evaluation neighborhoods on local scratch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os

from legacy_paths import GRAPH_CACHE, HERE, read, rows, sha
import numpy as np


def prepare(row):
    from point_inputs import load_points, iter_graphs

    sid = row["sample_id"]
    target = GRAPH_CACHE / (sid + ".npz")
    version = sha(HERE / "point_inputs.py")
    if target.is_file():
        with np.load(target) as archive:
            if str(archive["adapter_sha"]) == version:
                return
    sample = load_points(row)
    n = len(sample["xyz"])
    packed = {}
    source_ids = []
    for indices, graph in iter_graphs(sample):
        source_ids.append(indices.astype(np.int32))
        for key, levels in graph.items():
            for level, arr in enumerate(levels):
                arr = np.asarray(arr)
                if arr.dtype.kind in "iu":
                    arr = arr.astype(np.int32)
                packed.setdefault(f"{key}_{level}", []).append(arr)
    assert np.all(np.bincount(np.concatenate(source_ids), minlength=n) > 0)
    output = {key: np.stack(values) for key, values in packed.items()}
    tmp = target.with_name(f".{sid}.{os.getpid()}.npz")
    np.savez(tmp, indices=np.stack(source_ids), n=n, adapter_sha=version, **output)
    tmp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    assert read(HERE / "权重锁定.json")["new_split_used_for_selection"] is False
    GRAPH_CACHE.mkdir(parents=True, exist_ok=True)
    records = rows("validation") + rows("test")
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for i, _ in enumerate(workers.map(prepare, records, chunksize=1), 1):
            if i == 1 or i % 25 == 0 or i == len(records):
                print(f"geometry {i}/{len(records)}", flush=True)
