"""Replay all eligible old rows from raw-verified RGB; reuse only bit-identical logits."""
import numpy as np
import torch

from study import (BASE, CAMERA, HERE, LOCK, OLD, POST, ROLES, ROOT, SEEDS,
                   arr_hash, camera_rows, digest, logits_file, read, rows, save_array, save_json, utc)
from paired_model import teacher_logits, teacher_model


def checked_teacher(seed):
    folder = BASE / "rgb" / f"seed_{seed}"
    meta = read(folder / "complete.json")
    checked = digest(folder / "final_weights.pt")
    assert checked == meta["final_sha256"] and meta["updates"] == 13360 and meta["epochs"] == 80
    for name, expected in meta["signature"]["code"].items():
        path = BASE / name
        if not path.exists():
            path = ROOT.parent / "code" / name
        assert digest(path) == expected, path
    assert digest(ROOT / "training_protocol.json") == meta["signature"]["protocol"]
    return teacher_model(seed), checked


def role_cache(seed, role, model, weight_hash, audit):
    rr = rows(role)
    cr = camera_rows(role)
    assert [x["sample_id"] for x in rr] == [x["sample_id"] for x in cr]
    path = logits_file(seed, role)
    old = OLD / "posterior" / path.name
    origin = read(old.with_suffix(".json"))
    assert (origin["seed"], origin["role"], origin["epoch"], origin["rows"]) == (seed, role, 80, len(rr))
    assert origin["teacher_sha256"] == weight_hash and origin["predictor_code"] == digest(OLD / "previous_semantics.py")
    assert origin["manifest_sha256"] == LOCK["manifest_sha256"][role + ".jsonl"]
    assert origin["sha256"] == digest(old)
    previous_file = CAMERA / f"{role}_previous.npy"
    assert digest(previous_file) == audit["files"][previous_file.name]
    pixels = np.load(previous_file, mmap_mode="r")
    archived = np.load(old, mmap_mode="r")
    shape = (len(rr), 4, 80, 104)
    assert archived.shape == shape and archived.dtype == np.float16
    out = np.zeros(shape, np.float16)
    decisions = ["no_history"] * len(rr)
    previous_ids = [i for i, r in enumerate(rr) if r["previous_camera_stamp_ns"] is not None]
    assert len(previous_ids) == origin["usable_previous"]
    recover = [i for i, r in enumerate(rr) if r["previous_camera_stamp_ns"] is None and cr[i]["previous"]]
    # Retain original batch shapes so numerical equality can be checked, even at the tail.
    for group in (previous_ids, recover):
        for start in range(0, len(group), 12):
            ids = group[start:start+12]
            fresh = teacher_logits(model, pixels[ids]).cpu().numpy()
            assert np.isfinite(fresh).all()
            for i, prediction in zip(ids, fresh):
                if cr[i]["previous"] is None:
                    continue
                if cr[i]["action"] == "reuse" and np.array_equal(prediction, archived[i]):
                    out[i] = archived[i]
                    decisions[i] = "verified_reuse"
                else:
                    out[i] = prediction
                    decisions[i] = "recalculated_" + cr[i]["action"]
    assert all((c["previous"] is None) == (decision == "no_history") for c, decision in zip(cr, decisions))
    save_array(path, out)
    entry = dict(seed=seed, role=role, teacher_sha256=weight_hash, epoch=80, old_file_sha256=origin["sha256"],
                 manifest_sha256=origin["manifest_sha256"], source_rgb_sha256=digest(previous_file),
                 sha256=digest(path), counts={x: decisions.count(x) for x in sorted(set(decisions))},
                 rows=[dict(id=c["sample_id"], decision=d, logits_sha256=arr_hash(x)) for c,d,x in zip(cr, decisions, out)])
    save_json(path.with_suffix(".json"), entry)
    print(seed, role, entry["counts"], flush=True)
    return dict(sha256=entry["sha256"], counts=entry["counts"], provenance=digest(path.with_suffix(".json")))


def main():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    POST.mkdir(exist_ok=True)
    audit = read(HERE / "camera_audit.json")
    summary = {}
    for seed in SEEDS:
        model, checked = checked_teacher(seed)
        summary[seed] = {role: role_cache(seed, role, model, checked, audit["splits"][role]) for role in ROLES}
    save_json(HERE / "posterior_audit.json", dict(seeds=summary, utc=utc(), camera_audit=digest(HERE / "camera_audit.json")))


if __name__ == "__main__":
    main()
