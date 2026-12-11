"""Offline EfficientSAM3 development comparison; no human-label or ROS-default changes."""
import argparse
import json
from pathlib import Path
import sys
import subprocess
import time
import numpy as np
from PIL import Image, ImageDraw
from .agriculture import UNKNOWN, confusion, resolve, scores, sha256

WEIGHT_SHA256 = "086b04b2e7da7cc98aa4621b70c7291608aa9d187357b98d03bd4d6533ed5a17"
SOURCE_COMMIT = "bd0936c788fed8d51fa799437f05abd97b401b06"
COLORS = np.array([[40,190,65], [40,110,240], [245,210,40],
                   [180,65,210], [145,145,145]], dtype=np.uint8)

def merge_classes(class_masks):
    """Cross-class conflict and no evidence remain unknown."""
    masks = np.asarray(class_masks, dtype=bool)
    if masks.ndim != 3 or masks.shape[0] != 4:
        raise ValueError("expected four HxW class masks")
    count = masks.sum(axis=0)
    labels = np.full(count.shape, UNKNOWN, dtype=np.uint16)
    unique = count == 1
    labels[unique] = masks.argmax(axis=0)[unique]
    return labels, {"conflict_pixels": int((count > 1).sum()),
                    "unmatched_pixels": int((count == 0).sum())}

def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")

def comparison(image, truth, prediction, title, path):
    rgb = np.asarray(image)
    panels = [image]
    for mask in (truth, prediction):
        palette = COLORS[np.where(mask == UNKNOWN, 4, mask)]
        panels.append(Image.fromarray((rgb*.45 + palette*.55).astype(np.uint8)))
    width, height = 650, round(image.height*650/image.width)
    canvas = Image.new("RGB", (width*3, height+65), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10,7), title, fill="black")
    for i, (panel, name) in enumerate(zip(panels,
            ["Source RGB", "Human polygons", "EfficientSAM3 EV-M prediction"])):
        draw.text((i*width+10,27), name, fill="black")
        canvas.paste(panel.resize((width,height)), (i*width,60))
    canvas.save(path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "source", "checkpoint", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--first-only", action="store_true")
    parser.add_argument("--audit-python", default="/usr/bin/python3",
                        help="original human-mask rasterization environment")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("choose a new output directory: "+str(args.output))
    plan = json.loads(args.plan.read_text())
    manifest = Path(plan["source_manifest"])
    if sha256(manifest) != plan["source_manifest_sha256"]:
        raise ValueError("human reference manifest changed")
    # Audit with the original rasterizer; different wheels can move a boundary pixel.
    # The inference environment reads immutable masks, never re-rasterizes labels.
    audit_code = (
        "import json,sys,PIL,numpy;sys.path.insert(0,sys.argv[1]);"
        "from autohar_segformer.agriculture import load_manifest;"
        "data,audit=load_manifest(sys.argv[2]);"
        "audit['rasterizer']={'python':sys.executable,'pillow':PIL.__version__,"
        "'numpy':numpy.__version__};print(json.dumps([data,audit]))")
    audited = subprocess.run(
        [args.audit_python, "-c", audit_code, str(Path(__file__).resolve().parents[1]),
         str(manifest)], text=True, capture_output=True, check=True)
    data, audit = json.loads(audited.stdout)
    if sha256(args.checkpoint) != WEIGHT_SHA256:
        raise ValueError("unexpected EV-M checkpoint hash")
    if plan["mask_probability_threshold"] != .5 or plan["unknown_id"] != UNKNOWN:
        raise ValueError("runner requires probability .5 and unknown 65535")
    samples = {s["id"]: s for s in data["samples"]}
    order = [plan["first_sample_id"]]
    if not args.first_only:
        order += [i for i in plan["sample_order"] if i != order[0]]
    if any(samples[i]["annotation_status"] != "human_reviewed" for i in order):
        raise ValueError("human-reviewed references required")
    sys.path.insert(0, str(args.source.resolve()))
    import psutil
    import torch
    import torchvision
    from sam3.model_builder import build_efficientsam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    if not torch.cuda.is_available():
        raise RuntimeError("deployment check requires Jetson CUDA")
    load_start = time.perf_counter()
    model = build_efficientsam3_image_model(
        bpe_path=str(args.source/"sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        device="cpu", backbone_type="efficientvit", model_name="b1",
        text_encoder_type="MobileCLIP-S0", text_encoder_context_length=16,
        checkpoint_path=None, load_from_HF=False, enable_inst_interactivity=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    # Upstream's non-strict filter is intentionally not used.
    model.load_state_dict(checkpoint["model"], strict=True)
    loaded_tensors = len(checkpoint["model"])
    del checkpoint
    model.eval().to("cuda")
    torch.cuda.synchronize()
    load_seconds = time.perf_counter()-load_start
    processor = Sam3Processor(model, resolution=1008, device="cuda",
                              confidence_threshold=plan["score_threshold"])
    args.output.mkdir(parents=True)
    report = {
        "model": "EfficientSAM3 EV-M", "source_commit": SOURCE_COMMIT,
        "checkpoint_sha256": WEIGHT_SHA256, "strict_loaded_tensors": loaded_tensors,
        "parameters": sum(p.numel() for p in model.parameters()),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "device": torch.cuda.get_device_name(), "precision": "float32",
        "processor_resolution": 1008, "model_load_seconds": load_seconds,
        "plan": plan, "plan_sha256": sha256(args.plan), "reference_audit": audit,
        "runner_sha256": sha256(Path(__file__)),
        "prediction_origin": "model_prediction_not_ground_truth",
        "evaluation_scope": "development comparison only; no independent four-class holdout",
        "playback_rate": "not applicable: offline still images, no bag replay",
        "samples": []}
    matrices = {}
    with torch.inference_mode():
        for index, sample_id in enumerate(order):
            sample = samples[sample_id]
            dest = args.output/sample_id
            dest.mkdir()
            image = Image.open(resolve(manifest.parent,sample["image"])).convert("RGB")
            truth = np.array(Image.open(resolve(manifest.parent,sample["mask"])))
            classes = np.zeros((4,image.height,image.width), dtype=bool)
            prompt_masks, prompt_rows = [], []
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            state = processor.set_image(image)
            torch.cuda.synchronize()
            encoding_seconds = time.perf_counter()-start
            for prompt in plan["prompts"]:
                threshold = float(prompt.get("score_threshold", plan["score_threshold"]))
                if not 0 < threshold < 1:
                    raise ValueError("prompt score threshold must be between zero and one")
                processor.confidence_threshold = threshold
                processor.reset_all_prompts(state)
                torch.cuda.synchronize()
                prompt_start = time.perf_counter()
                state = processor.set_text_prompt(prompt["text"],state)
                torch.cuda.synchronize()
                infer_seconds = time.perf_counter()-prompt_start
                if not all(torch.isfinite(state[k]).all().item()
                           for k in ("masks_logits","scores","boxes")):
                    raise ValueError("non-finite model output")
                mask = state["masks"].any(dim=0).squeeze(0).cpu().numpy()
                if mask.shape != truth.shape:
                    raise ValueError("source image dimensions not preserved")
                classes[prompt["label"]] |= mask
                prompt_masks.append(mask)
                prompt_rows.append({**prompt,"score_threshold":threshold,"seconds":infer_seconds,
                    "instance_scores":state["scores"].cpu().tolist(),
                    "instance_boxes_xyxy":state["boxes"].cpu().tolist(),
                    "union_pixels":int(mask.sum())})
                print(sample_id,prompt["text"],int(mask.sum()),flush=True)
            torch.cuda.synchronize()
            model_seconds = time.perf_counter()-start
            merge_start = time.perf_counter()
            prediction, unknown = merge_classes(classes)
            merge_seconds = time.perf_counter()-merge_start
            matrix = confusion(truth,prediction)
            matrices.setdefault(sample["split"],np.zeros((4,5),dtype=np.int64))
            matrices[sample["split"]] += matrix
            save_start = time.perf_counter()
            Image.fromarray(prediction).save(dest/"prediction.png")
            np.savez_compressed(dest/"prompt_unions.npz",masks=np.stack(prompt_masks))
            comparison(image,truth,prediction,sample_id,dest/"comparison.jpg")
            save_seconds = time.perf_counter()-save_start
            row = {
                "id":sample_id,"split":sample["split"],"cold_first_image":index==0,
                "source_state":sample["source_state"],
                "image_sha256":sample["image_sha256"],"truth_sha256":sample["mask_sha256"],
                "source_camera_stamp_ns":sample["camera_stamp_ns"],
                "prediction_sha256":sha256(dest/"prediction.png"),
                "shape_hw":list(prediction.shape),"prompt_results":prompt_rows,
                "image_encoding_seconds":encoding_seconds,
                "prompts_seconds":sum(p["seconds"] for p in prompt_rows),
                "model_and_collect_seconds":model_seconds,
                "merge_seconds":merge_seconds,"save_seconds":save_seconds,
                "total_processing_seconds":model_seconds+merge_seconds+save_seconds,
                "cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated(),
                "cuda_peak_reserved_bytes":torch.cuda.max_memory_reserved(),
                "process_rss_bytes":psutil.Process().memory_info().rss,
                "class_pixels_all_image":[int((prediction==i).sum()) for i in range(4)],
                **unknown,"scores":scores(matrix)}
            report["samples"].append(row)
            write_json(dest/"result.json",row)
            report["scores_by_original_split"]={k:scores(v) for k,v in matrices.items()}
            write_json(args.output/"report.json",report)
            del state
            print("SAVED",sample_id,row["total_processing_seconds"],flush=True)
    report["complete"]=True
    write_json(args.output/"report.json",report)

if __name__ == "__main__":
    main()
