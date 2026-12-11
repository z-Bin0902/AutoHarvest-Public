"""Bounded supervised agricultural adaptation using immutable human-reviewed masks.

Train only the manifest's train split. Evaluation is separate and never selects a
checkpoint. The original rasterization interpreter audits labels before use.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

from .agriculture import (NAMES, UNKNOWN, TAXONOMY, check_labels, confusion,
                          resolve, scores, sha256, write_json)
from .images import RESAMPLING, letterbox

COLORS = np.array([[46, 160, 67], [55, 126, 184], [230, 174, 45],
                   [180, 70, 160], [90, 90, 90]], dtype=np.uint8)


def prepare_pair(rgb, mask, size, fill, rng=None, brightness_range=(.85, 1.15)):
    """Shared spatial transforms; label 0 survives and unknown/padding ignore loss."""
    check_labels(mask)
    if rgb.shape[:2] != mask.shape:
        raise ValueError("image/mask shape mismatch")
    source_rgb, source_mask = rgb, mask
    if rng is not None:
        if rng.random() < .5:
            scale = rng.uniform(.65, 1.0)
            h, w = mask.shape
            ch, cw = max(1, round(h*scale)), max(1, round(w*scale))
            y, x = rng.randrange(h-ch+1), rng.randrange(w-cw+1)
            if np.any(mask[y:y+ch, x:x+cw] != UNKNOWN):
                rgb, mask = rgb[y:y+ch, x:x+cw], mask[y:y+ch, x:x+cw]
        if rng.random() < .5:
            rgb, mask = rgb[:, ::-1], mask[:, ::-1]
        im = ImageEnhance.Brightness(Image.fromarray(rgb)).enhance(rng.uniform(*brightness_range))
        rgb = np.array(ImageEnhance.Contrast(im).enhance(rng.uniform(.85, 1.15)))
    canvas, g = letterbox(rgb, size, size, fill)
    small = np.array(Image.fromarray(mask.astype(np.uint16)).resize(
        (g.resized_w, g.resized_h), RESAMPLING.NEAREST), dtype=np.int64)
    target = np.full((size, size), 255, dtype=np.int64)
    target[g.top:g.top+g.resized_h, g.left:g.left+g.resized_w] = np.where(
        small == UNKNOWN, 255, small)
    if not np.any(target != 255):
        if rng is not None:
            return prepare_pair(source_rgb, source_mask, size, fill)
        raise ValueError("no labelled pixels after resizing")
    return canvas, target


def validate_selection(data, plan):
    samples = {s["id"]: s for s in data["samples"]}
    train, check = plan["train_ids"], plan["check_ids"]
    if not train or not check or len(set(train+check)) != len(train+check):
        raise ValueError("nonempty, distinct train and check IDs required")
    for ids, split in ((train, "train"), (check, "validation")):
        for sid in ids:
            s = samples[sid]
            if s["split"] != split or s.get("annotation_status") != "human_reviewed":
                raise ValueError("only original reviewed " + split + " samples allowed")
    return samples


def audit_plan(path, audit_python):
    plan = json.loads(Path(path).read_text())
    manifest = Path(plan["source_manifest"])
    if sha256(manifest) != plan["source_manifest_sha256"]:
        raise ValueError("source manifest changed")
    code = ("import json,sys,PIL,numpy;sys.path.insert(0,sys.argv[1]);"
            "from autohar_segformer.agriculture import load_manifest;"
            "d,a=load_manifest(sys.argv[2]);"
            "a['rasterizer']={'python':sys.executable,'pillow':PIL.__version__,"
            "'numpy':numpy.__version__};print(json.dumps([d,a]))")
    data, audit = json.loads(subprocess.check_output(
        [audit_python, "-c", code, str(Path(__file__).resolve().parents[1]),
         str(manifest)], text=True))
    if plan["taxonomy_id"] != TAXONOMY or plan["class_names"] != NAMES:
        raise ValueError("agricultural taxonomy mismatch")
    samples = validate_selection(data, plan)
    size = plan["input_size"]
    if not isinstance(size, int) or size < 32 or size > 1024 or size % 32:
        raise ValueError("input_size must be a multiple of 32 in [32,1024]")
    if not 0 < plan["confidence_threshold"] <= 1:
        raise ValueError("explicit positive confidence threshold required")
    return plan, manifest, samples, audit


def train(args):
    if args.output_dir.exists() or args.checkpoint_dir.exists():
        raise FileExistsError("choose unused output and checkpoint directories")
    plan, manifest, samples, audit = audit_plan(args.plan, args.audit_python)
    cfg = plan["training"]
    brightness_range = plan.get("augmentation", {}).get("brightness_factors", [.85, 1.15])
    if (not isinstance(brightness_range, (list, tuple)) or len(brightness_range) != 2
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in brightness_range)
            or not 0 < brightness_range[0] <= brightness_range[1] <= 2):
        raise ValueError("brightness_factors must be two ordered factors in (0,2]")
    if not 1 <= cfg["steps"] <= 10000 or not 1 <= cfg["batch_size"] <= 8:
        raise ValueError("bounded positive steps and batch size required")
    source = Path(plan["source_model"])
    if sha256(source/"model.safetensors") != plan["source_model_sha256"]:
        raise ValueError("source model changed")
    import torch
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
    if not torch.cuda.is_available():
        raise RuntimeError("existing Jetson CUDA environment required")
    torch.set_num_threads(2)
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    torch.backends.cudnn.benchmark = False
    rng = random.Random(cfg["seed"])
    model, info = SegformerForSemanticSegmentation.from_pretrained(
        str(source), local_files_only=True, use_safetensors=True, num_labels=4,
        id2label=dict(enumerate(NAMES)), label2id={n: i for i, n in enumerate(NAMES)},
        semantic_loss_ignore_index=255, ignore_mismatched_sizes=True,
        output_loading_info=True)
    expected = {"decode_head.classifier.weight", "decode_head.classifier.bias"}
    if (set(x[0] for x in info["mismatched_keys"]) != expected
            or info["missing_keys"] or info["unexpected_keys"] or info["error_msgs"]):
        raise ValueError("only the 150-to-4 classifier may be reinitialized")
    processor = SegformerImageProcessor.from_pretrained(
        str(source), local_files_only=True, do_reduce_labels=False)
    fill = tuple(round(float(v)*255) for v in processor.image_mean)
    records, counts = {}, np.zeros(4, dtype=np.int64)
    for sid in plan["train_ids"]:
        s = samples[sid]
        rgb = np.array(Image.open(resolve(manifest.parent, s["image"])).convert("RGB"))
        mask = np.array(Image.open(resolve(manifest.parent, s["mask"])), dtype=np.uint16)
        records[sid] = rgb, mask
        _, target = prepare_pair(rgb, mask, plan["input_size"], fill)
        counts += np.bincount(target[target != 255], minlength=4)
    if not (counts > 0).all():
        raise ValueError("all four classes must have human training support")
    weights = np.clip(np.sqrt(counts.sum()/(4*counts)), .5, 3)
    weights /= weights.mean()
    loss_weights = torch.tensor(weights, dtype=torch.float32, device="cuda")
    model.to("cuda").train()
    optimizer = torch.optim.AdamW([
        {"params": model.segformer.parameters(), "lr": cfg["encoder_lr"]},
        {"params": model.decode_head.parameters(), "lr": cfg["decoder_lr"]},
    ], weight_decay=cfg["weight_decay"])
    initial = {name: p.detach().cpu().clone() for name, p in [
        ("encoder", model.segformer.encoder.patch_embeddings[0].proj.weight),
        ("classifier", model.decode_head.classifier.weight)]}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir/"plan.json", plan)
    write_json(args.output_dir/"label_audit.json", audit)
    report = {"status": "RUNNING", "scope": "human-supervised small-data development",
              "plan_sha256": sha256(args.plan), "plan": plan,
              "training_class_pixels_at_input_size": counts.tolist(),
              "loss_class_weights": weights.tolist(), "classifier_reset": info["mismatched_keys"],
              "brightness_factors_effective": list(brightness_range),
              "torch_version": torch.__version__, "source_manifest_sha256": sha256(manifest),
              "unknown_loss_ignore": 255, "external_unknown_id": UNKNOWN,
              "do_reduce_labels": False, "validation_used_for_selection": False,
              "checkpoint_selection": "fixed final step; no validation selection"}
    write_json(args.output_dir/"training_report.json", report)
    queue, exposures, losses = [], Counter(), []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with (args.output_dir/"loss.jsonl").open("w") as log:
        for step in range(1, cfg["steps"]+1):
            while len(queue) < cfg["batch_size"]:
                order = list(records)
                rng.shuffle(order)
                queue.extend(order)
            ids, queue = queue[:cfg["batch_size"]], queue[cfg["batch_size"]:]
            images, targets = [], []
            for sid in ids:
                im, target = prepare_pair(*records[sid], plan["input_size"], fill, rng, brightness_range)
                images.append(im); targets.append(target); exposures[sid] += 1
            pixels = processor(images=images, do_resize=False, return_tensors="pt")[
                "pixel_values"].to("cuda")
            labels = torch.from_numpy(np.stack(targets)).to("cuda")
            warmup = cfg["warmup_steps"]
            if step <= warmup:
                factor = step/max(1, warmup)
            else:
                progress = (step-warmup)/max(1, cfg["steps"]-warmup)
                factor = .1 + .9*(1-progress)**.9
            for group, lr in zip(optimizer.param_groups, [cfg["encoder_lr"], cfg["decoder_lr"]]):
                group["lr"] = lr*factor
            optimizer.zero_grad(set_to_none=True)
            logits = model(pixel_values=pixels).logits
            up = torch.nn.functional.interpolate(
                logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
            if step == 1:
                up.retain_grad()
            loss = torch.nn.functional.cross_entropy(
                up, labels, weight=loss_weights, ignore_index=255)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            loss.backward()
            if step == 1:
                if torch.count_nonzero(up.grad.permute(0,2,3,1)[labels == 255]):
                    raise AssertionError("ignored pixels contributed loss gradients")
                report["ignored_output_gradient_zero"] = True
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"],
                                                  error_if_nonfinite=True)
            optimizer.step()
            value = float(loss.detach())
            losses.append(value)
            row = {"step": step, "loss": value, "gradient_norm_before_clip": float(norm),
                   "sample_ids": ids, "encoder_lr": optimizer.param_groups[0]["lr"]}
            log.write(json.dumps(row)+"\n")
            if step == 1 or step % 25 == 0 or step == cfg["steps"]:
                log.flush()
                print(json.dumps({"step": step, "steps": cfg["steps"],
                      "loss": value, "elapsed_s": round(time.perf_counter()-start, 1)}), flush=True)
    torch.cuda.synchronize()
    report.update({"status": "COMPLETE", "optimizer_steps": cfg["steps"],
                   "training_seconds": time.perf_counter()-start,
                   "loss_first_25_mean": float(np.mean(losses[:25])),
                   "loss_last_25_mean": float(np.mean(losses[-25:])),
                   "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated()/1024**3,
                   "training_sample_exposures": dict(exposures)})
    for name, p in [("encoder", model.segformer.encoder.patch_embeddings[0].proj.weight),
                    ("classifier", model.decode_head.classifier.weight)]:
        change = float((p.detach().cpu()-initial[name]).abs().max())
        if change <= 0:
            raise AssertionError(name+" not updated")
        report[name+"_max_abs_update"] = change
    if sha256(source/"model.safetensors") != plan["source_model_sha256"]:
        raise AssertionError("source model was modified")
    if sha256(manifest) != plan["source_manifest_sha256"]:
        raise AssertionError("source manifest was modified")
    args.checkpoint_dir.mkdir(parents=True, exist_ok=False)
    model.config.autohar_taxonomy_id = TAXONOMY
    model.config.autohar_palette_rgb = COLORS[:4].tolist()
    model.config.autohar_status = "development_finetune_not_field_validated"
    model.eval().save_pretrained(str(args.checkpoint_dir), safe_serialization=True)
    processor.save_pretrained(str(args.checkpoint_dir))
    report["checkpoint"] = str(args.checkpoint_dir.resolve())
    report["checkpoint_sha256"] = sha256(args.checkpoint_dir/"model.safetensors")
    report["source_model_unchanged"] = True
    write_json(args.checkpoint_dir/"training_manifest.json", report)
    write_json(args.output_dir/"training_report.json", report)
    print(json.dumps({"training_complete": True, "checkpoint": report["checkpoint"],
                      "seconds": report["training_seconds"]}), flush=True)


def comparison(rgb, truth, prediction, title, path):
    width, height = 480, round(rgb.shape[0]*480/rgb.shape[1])
    canvas = Image.new("RGB", (width*3, height+85), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 5), title, fill="black")
    draw.text((8, 23), "Rice=green | Road=blue | Harvested=yellow | Other=purple | Unknown=gray",
              fill="black")
    panels = [rgb]
    for mask in (truth, prediction):
        colored = COLORS[np.where(mask == UNKNOWN, 4, mask)]
        panels.append(np.rint(rgb*.45+colored*.55).astype(np.uint8))
    for i, (panel, label) in enumerate(zip(panels, ["Source RGB", "Human reviewed regions",
                                                   "SegFormer four-class prediction"])):
        draw.text((i*width+8, 47), label, fill="black")
        canvas.paste(Image.fromarray(panel).resize((width, height)), (i*width, 80))
    canvas.save(path)
    return canvas


def evaluate(args):
    if args.output_dir.exists():
        raise FileExistsError("choose an unused evaluation directory")
    plan, manifest, samples, audit = audit_plan(args.plan, args.audit_python)
    training = json.loads((args.checkpoint_dir/"training_manifest.json").read_text())
    if training["plan"] != plan or training["status"] != "COMPLETE":
        raise ValueError("checkpoint must match the completed fixed plan")
    if sha256(args.checkpoint_dir/"model.safetensors") != training["checkpoint_sha256"]:
        raise ValueError("checkpoint hash mismatch")
    from .engine import SegformerPredictor
    predictor = SegformerPredictor(str(args.checkpoint_dir), input_height=plan["input_size"],
                                   input_width=plan["input_size"], confidence_threshold=0)
    if [predictor.labels[i] for i in range(4)] != NAMES or len(predictor.labels) != 4:
        raise ValueError("checkpoint does not provide the exact four-class contract")
    if predictor.processor.do_reduce_labels:
        raise ValueError("class-zero reduction must remain disabled")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    groups = {split: {mode: np.zeros((4,5), np.int64) for mode in ("argmax", "thresholded")}
              for split in ("train", "validation")}
    rows, panels = [], {}
    for sid in plan["train_ids"]+plan["check_ids"]:
        sample = samples[sid]
        rgb = np.array(Image.open(resolve(manifest.parent, sample["image"])).convert("RGB"))
        truth = np.array(Image.open(resolve(manifest.parent, sample["mask"])), dtype=np.uint16)
        raw, confidence, elapsed = predictor.predict(rgb)
        pred = raw.copy()
        pred[confidence < plan["confidence_threshold"]] = UNKNOWN
        check_labels(pred)
        out = args.output_dir/sid
        out.mkdir()
        Image.fromarray(raw).save(out/"argmax_labels.png")
        Image.fromarray(pred).save(out/"labels.png")
        np.save(out/"confidence.npy", confidence, allow_pickle=False)
        matrices = {"argmax": confusion(truth, raw), "thresholded": confusion(truth, pred)}
        for mode, matrix in matrices.items():
            groups[sample["split"]][mode] += matrix
        scope = "TRAIN: fit only, not generalization" if sample["split"] == "train" else (
            "DEVELOPMENT CHECK: not used by optimizer; human-labelled pixels only")
        panels[sid] = comparison(rgb, truth, pred, sid+" | "+scope, out/"comparison.jpg")
        row = {"sample_id": sid, "split": sample["split"], "scope": scope,
               "image_sha256": sample["image_sha256"], "mask_sha256": sample["mask_sha256"],
               "prediction_sha256": sha256(out/"labels.png"),
               "shape_hw": list(pred.shape), "inference_ms": elapsed,
               "unknown_fraction_full_image": float(np.mean(pred == UNKNOWN)),
               **{mode: scores(matrix) for mode, matrix in matrices.items()}}
        rows.append(row)
        write_json(out/"result.json", row)
        print(json.dumps({"evaluated": sid, "inference_ms": round(elapsed, 2)}), flush=True)
    selected = [panels[sid] for sid in plan["preview_ids"]]
    overview = Image.new("RGB", (selected[0].width, sum(x.height for x in selected)), "white")
    y = 0
    for panel in selected:
        overview.paste(panel, (0,y)); y += panel.height
    overview.save(args.output_dir/"overview.jpg")
    report = {"model": str(args.checkpoint_dir.resolve()), "checkpoint_sha256": training["checkpoint_sha256"],
              "confidence_threshold": plan["confidence_threshold"], "confidence_calibrated": False,
              "prediction_source": "model_prediction_not_ground_truth",
              "full_four_class_independent_accuracy_established": False,
              "notes": ["train metrics are resubstitution fit, not held-out accuracy",
                        "validation contains one previous-session image with only harvested support",
                        "unlabelled truth ignored; unknown predictions count as false negatives",
                        "softmax threshold is not evidence of out-of-distribution detection"],
              "label_audit": audit, "samples": rows,
              "groups": {split: {mode: scores(matrix) for mode, matrix in modes.items()}
                         for split, modes in groups.items()}}
    write_json(args.output_dir/"report.json", report)
    print(json.dumps({"evaluation_complete": True, "output": str(args.output_dir.resolve())}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate"])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--audit-python", default="/usr/bin/python3")
    args = parser.parse_args()
    for name in ("plan", "output_dir", "checkpoint_dir"):
        setattr(args, name, getattr(args, name).resolve())
    (train if args.action == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
