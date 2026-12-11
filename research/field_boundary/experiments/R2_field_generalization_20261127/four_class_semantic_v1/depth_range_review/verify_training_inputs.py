"""Replay archived training batches and trace the depth channels into the first convolution."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
DS = OUT.parent
sys.path.insert(0, str(DS / "history_depth_fusion80"))
import history_spec as hs
from history_model import HistoryFrames, HistoryNet
from pixel_model import PixelFrames, PixelNet
from south_depth_check import sampled_rows, local_depth
from train_semantic import epoch_draws


def count_inputs(frames, role, local_index, history_index):
    counts = []
    for start in range(0, frames.size, 8):
        stop = min(start + 8, frames.size)
        batch = frames.batch(np.arange(start, stop))
        measured = batch["geometry"][..., 0] > 0
        local = batch["estimate"] > 0
        history = batch["history_depth"] > 0
        valid = batch["sem"] < 4
        assert not ((measured & local) | ((measured | local) & history)).any()
        planes = (measured, local, history, valid, local & valid, history & valid)
        visible = torch.stack([m.sum((1, 2)) for m in planes], dim=1).cpu().numpy()
        assert not any(m[:, [0, -1]].any() for m in planes[:3])
        for row, numbers in zip(frames.rows[start:stop], visible):
            sid = row["sample_id"]
            orig, hist = local_index[sid], history_index[sid]
            assert role == orig["role"] == hist["role"]
            assert (numbers[:2] == [orig["measured"], orig["estimated"]]).all()
            assert (numbers[:3] == [hist["measured"], hist["local"], hist["kept"]]).all()
        counts.extend(visible)
    counts = np.array(counts)
    width, _ = hs.read(hs.prior.SPEC)["working_size"]
    first, last = hs.read(hs.prior.SPEC)["valid_image_rows"]
    pixels = frames.size * width * (last - first + 1)
    names = ("measured", "local", "history", "labeled", "local_labeled", "history_labeled")
    result = {"frames": frames.size, "content_pixels": pixels}
    for name, values in zip(names, counts.T):
        result[name] = {"frames_with_values": int((values > 0).sum()), "pixels": int(values.sum()),
                        "min_per_frame": int(values.min()), "max_per_frame": int(values.max()),
                        "fraction_of_content": float(values.sum() / pixels)}
    return result, counts


def verify_run(frames, counts, method, seed, protocol, signature, selection):
    local_only = method == "local_fill"
    path = hs.folder(method, seed)
    completed = hs.read(path / "complete.json")
    journal = hs.read(path / "history.json")
    best = path / "best_validation.pt"
    assert hs.digest(best) == completed["best_sha256"] == selection["weights_sha256"]
    saved = torch.load(best, map_location="cpu", weights_only=True)
    assert saved["method"] == method and saved["seed"] == seed
    assert saved["epoch"] == selection["epoch"] == completed["best_epoch"]
    assert saved["signature"] == journal["signature"] == completed["signature"] == signature
    t = protocol["training"]
    size, bs = frames.size, t["batch_size"]
    starts = np.arange(0, size, bs)
    assert len(journal["epochs"]) == t["epochs"] == completed["epochs"]
    supported = counts[:, 1 if local_only else 2] > 0
    batches_with_support = 0
    for epoch, entry in enumerate(journal["epochs"], 1):
        order, aug = epoch_draws(seed, epoch, size, protocol)
        assert entry["epoch"] == epoch and entry["train_frames"] == size
        assert hashlib.sha256(order.tobytes()).hexdigest() == entry["order_sha256"]
        assert hashlib.sha256(aug.tobytes()).hexdigest() == entry["augmentation_sha256"]
        batches_with_support += int(np.add.reduceat(supported[order].astype(int), starts).astype(bool).sum())
    n_steps = 0
    with (path / "steps.csv").open() as log:
        for n_steps, entry in enumerate(csv.DictReader(log), 1):
            epoch, b = divmod(n_steps - 1, len(starts))
            stop = min(size, int(starts[b]) + bs)
            assert [int(entry[k]) for k in ("update", "epoch", "batch", "frames_in_batch", "frames_this_epoch")] == [
                n_steps, epoch + 1, b + 1, stop - int(starts[b]), stop]
    assert n_steps == len(starts) * t["epochs"] == completed["updates"]

    model = (PixelNet if local_only else HistoryNet)(method, seed, protocol)
    proj = model.backbone.encoder.patch_embeddings[0].proj
    verify_planes = [(7, "estimate")] if local_only else [(7, "estimate"), (8, "history_depth")]
    assert all(torch.count_nonzero(proj.weight[:, i]).item() == 0 for i, _ in verify_planes)
    model.load_state_dict(saved["model"])
    learned = {name: float(proj.weight[:, i].norm()) for i, name in verify_planes}
    assert all(v > 0 for v in learned.values())
    model.cuda().eval()
    order, aug = epoch_draws(seed, 1, size, protocol)
    ids = order[:bs]
    batch = frames.batch(ids, aug)
    hook_counts = {}

    def inspect_first_layer(module, inputs):
        tensor, = inputs
        assert tensor.shape[1] == (8 if local_only else 9)
        for i, name in verify_planes:
            assert torch.equal(tensor[:, i], batch[name].float())
            hook_counts[name] = int(tensor[:, i].count_nonzero())
            ref = counts[ids, 1 if name == "estimate" else 2].sum()
            assert hook_counts[name] == ref

    hook = model.backbone.encoder.patch_embeddings[0].proj.register_forward_pre_hook(inspect_first_layer)
    with torch.no_grad():
        logits = model(batch)
    hook.remove()
    assert logits.shape == (bs, 4, 320, 416) and torch.isfinite(logits).all()
    assert set(learned) == set(hook_counts) and all(hook_counts.values())
    return {"method": method, "seed": seed, "selected_epoch": saved["epoch"], "weight_sha256": completed["best_sha256"],
            "epochs_verified": t["epochs"], "updates_verified": n_steps,
            "batches_with_supplement": batches_with_support, "trained_channel_weight_l2": learned,
            "epoch1_batch1_frames": [frames.rows[i]["sample_id"] for i in ids],
            "observed_nonzero_at_convolution": hook_counts}


def check_near_example():
    settings = hs.read(hs.prior.SPEC)
    ref = hs.read(OUT / "南区深度按距离复核.json")["results"]["local_only"]["by_depth"][0]
    y, x = np.indices((320, 416))
    most = {"error_m": -1}
    hidden_count = filled_count = over_one = 0
    for i, row in enumerate(sampled_rows()):
        raster = np.load(hs.prior.raster_path(row), allow_pickle=False)
        truth = raster[:, :, 0].astype(np.float32) * 50
        hide = (x // 4 + 2 * ((y - 1) // 4) + i) % 4 == 0
        near = hide & (truth > 0) & (truth < 10)
        hidden_count += int(near.sum())
        raster[hide] = 0
        estimate = local_depth(raster, settings).astype(np.float32) * 50
        ok = near & (estimate > 0)
        filled_count += int(ok.sum())
        errs = np.where(ok, abs(estimate - truth), -1)
        over_one += int((errs > 1).sum())
        r, c = np.unravel_index(np.argmax(errs), errs.shape)
        if errs[r, c] > most["error_m"]:
            most = {"sample_id": row["sample_id"], "working_xy": [int(c), int(r)],
                    "reference_m": float(truth[r, c]), "estimated_m": float(estimate[r, c]),
                    "error_m": float(errs[r, c])}
    assert (hidden_count, filled_count, over_one, most["error_m"]) == (
        ref["hidden"], ref["estimated"], ref["over_1m"], ref["max_m"])
    return {"hidden": hidden_count, "estimated": filled_count, "over_1m": over_one, "largest_error": most}


def main():
    protocol, lock = hs.contract()
    local_index = hs.read(hs.OLD / "cache_index.json")
    history_index = hs.read(hs.OUT / "cache_index.json")
    assert local_index.keys() == history_index.keys()
    assert hs.digest(hs.OLD / "cache_index.json") == hs.read(hs.OLD / "cache_complete.json")["aggregate_sha256"]
    signatures = {"local_fill": hs.prior.signature(hs.digest(hs.PROTOCOL)),
                  "history": hs.signature(hs.digest(hs.PROTOCOL))}
    selection = {(r["method"], r["seed"]): r for r in hs.read(hs.OUT / "评测权重锁定.json")["models"]}
    splits, runs = {}, []
    for role in ("train", "validation", "test"):
        frames = HistoryFrames(role, "history", protocol, lock)
        splits[role], counts = count_inputs(frames, role, local_index, history_index)
        print(role, "frames checked", frames.size, flush=True)
        if role == "train":
            for method in ("local_fill", "history"):
                actual = PixelFrames(role, method, protocol, lock) if method == "local_fill" else frames
                assert [r["sample_id"] for r in actual.rows] == [r["sample_id"] for r in frames.rows]
                for seed in hs.SEEDS:
                    runs.append(verify_run(actual, counts, method, seed, protocol, signatures[method], selection[method, seed]))
                    print(method, seed, "batch replay, journals and checkpoint checked", flush=True)
                del actual
        del frames
    result = {"scope": "复用冻结训练代码。三划分逐帧读取训练器张量。像素比例按416×318画面。"
                       "以每个种子的第一轮首批回放第一层输入，按全部80轮日志核对遍历顺序与成功更新。",
              "roles": splits, "runs": runs, "single_frame_near_holdout": check_near_example()}
    path = OUT / "深度进入训练的核验.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(path, flush=True)


if __name__ == "__main__":
    main()
