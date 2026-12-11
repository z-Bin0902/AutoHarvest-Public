"""Local safetensors-only SegFormer-B0 inference."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from .images import letterbox, restore_maps, palette, UNKNOWN_ID, restore_probabilities


class SegformerPredictor:
    def __init__(self, model_path, device="cuda", input_height=512,
                 input_width=512, confidence_threshold=0.0, precision="float32"):
        path = Path(model_path).expanduser().resolve()
        required = ("config.json", "preprocessor_config.json", "model.safetensors")
        if not all((path / name).is_file() for name in required):
            raise ValueError("model_path must contain local config, processor and model.safetensors")
        if (input_height < 32 or input_width < 32 or input_height % 32
                or input_width % 32 or max(input_height, input_width) > 2048):
            raise ValueError("input dimensions must be multiples of 32 in [32, 2048]")
        if not np.isfinite(confidence_threshold) or not 0 <= confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be in [0, 1]")
        if device not in ("cpu", "cuda") or precision not in ("float32", "float16"):
            raise ValueError("device=cpu/cuda and precision=float32/float16 are supported")
        if device == "cpu" and precision != "float32":
            raise ValueError("CPU requires float32")
        config = json.loads((path / "config.json").read_text())
        if (config.get("model_type") != "segformer"
                or config.get("hidden_sizes") != [32, 64, 160, 256]
                or config.get("depths") != [2, 2, 2, 2]):
            raise ValueError("only SegFormer-B0 checkpoints are supported")
        import torch
        from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; select the verified Jetson runtime")
        self.torch, self.device, self.precision = torch, device, precision
        torch.set_num_threads(2)
        self.processor = SegformerImageProcessor.from_pretrained(
            str(path), local_files_only=True)
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            str(path), local_files_only=True, use_safetensors=True).to(device).eval()
        self.height, self.width = input_height, input_width
        self.threshold = confidence_threshold
        self.labels = {int(k): str(v) for k, v in self.model.config.id2label.items()}
        if sorted(self.labels) != list(range(self.model.config.num_labels)):
            raise ValueError("checkpoint id2label must cover contiguous class IDs")
        self.colors = palette(len(self.labels))
        manifest = path / "download_manifest.json"
        self.info = {
            "model_path": str(path), "architecture": "SegFormer-B0",
            "class_names": self.labels, "palette_rgb": self.colors.tolist(),
            "unknown_id": UNKNOWN_ID, "confidence": "uncalibrated max softmax",
            "input_height": input_height, "input_width": input_width,
            "resize": "aspect-preserving letterbox; unpad; nearest label/score restoration",
            "device": device, "precision": precision, "threshold": confidence_threshold,
            "agricultural_validation": "not established by this deployment",
        }
        if manifest.is_file():
            self.info["checkpoint_provenance"] = json.loads(manifest.read_text())

    def predict(self, rgb, *, return_probabilities=False):
        torch = self.torch
        start = perf_counter()
        fill = tuple(round(float(x) * 255) for x in self.processor.image_mean)
        canvas, geometry = letterbox(rgb, self.height, self.width, fill)
        inputs = self.processor(images=canvas, do_resize=False, return_tensors="pt")
        pixels = inputs["pixel_values"].to(self.device)
        with torch.inference_mode(), torch.autocast(
                device_type=self.device, enabled=self.precision == "float16",
                dtype=torch.float16):
            logits = self.model(pixel_values=pixels).logits
        with torch.inference_mode():
            logits = torch.nn.functional.interpolate(
                logits.float(), size=(self.height, self.width),
                mode="bilinear", align_corners=False)
            probabilities = logits.softmax(dim=1)
            scores, ids = probabilities.max(dim=1)
            labels, confidence = restore_maps(
                ids[0].cpu().numpy(), scores[0].cpu().numpy(), geometry, self.threshold)
        if return_probabilities:
            full = restore_probabilities(probabilities[0].permute(1, 2, 0).cpu().numpy(), geometry)
            confidence = full.max(axis=-1)
            labels = full.argmax(axis=-1).astype(np.uint16)
            labels[confidence < self.threshold] = UNKNOWN_ID
            return labels, confidence, (perf_counter() - start) * 1000, full
        return labels, confidence, (perf_counter() - start) * 1000
