"""One image, explicit local checkpoint, non-overwriting diagnostic outputs."""
import argparse
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image
from .engine import SegformerPredictor
from .images import render


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("float32", "float16"), default="float32")
    parser.add_argument("--input-height", type=int, default=512)
    parser.add_argument("--input-width", type=int, default=512)
    parser.add_argument("--confidence-threshold", type=float, default=0.0)
    args = parser.parse_args()
    output = Path(args.output_dir).expanduser()
    if output.exists():
        parser.error("output-dir already exists; choose a new directory")
    predictor = SegformerPredictor(
        args.model_path, args.device, args.input_height, args.input_width,
        args.confidence_threshold, args.precision)
    source = Path(args.input).expanduser().resolve()
    rgb = np.asarray(Image.open(source).convert("RGB"))
    labels, confidence, latency_ms = predictor.predict(rgb)
    colored, overlay = render(rgb, labels, predictor.colors, 0.5)
    output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(labels).save(output / "labels.png")
    np.save(output / "confidence.npy", confidence, allow_pickle=False)
    Image.fromarray(colored).save(output / "colors.png")
    Image.fromarray(overlay).save(output / "overlay.png")
    ids, counts = np.unique(labels, return_counts=True)
    report = {
        "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "original_size_hw": list(rgb.shape[:2]), "inference_ms": latency_ms,
        "class_pixel_counts": {str(k): int(v) for k, v in zip(ids, counts)},
        "model": predictor.info,
    }
    (output / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(output.resolve()), "inference_ms": latency_ms}))


if __name__ == "__main__":
    main()
