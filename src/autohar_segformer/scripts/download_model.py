#!/usr/bin/env python3
"""Download the pinned public preview checkpoint. Does not load executable models."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

MODEL_ID = "nvidia/segformer-b0-finetuned-ade-512-512"
REVISION = "489d5cd81a0b59fab9b7ea758d3548ebe99677da"
FILES = ("config.json", "preprocessor_config.json", "model.safetensors", "README.md")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    target = Path(args.output_dir).expanduser()
    manifest_path = target / "download_manifest.json"
    if target.exists():
        if not manifest_path.is_file():
            parser.error("output directory exists without a complete manifest; choose a new directory")
        manifest = json.loads(manifest_path.read_text())
        if manifest["revision"] != REVISION or manifest["model_id"] != MODEL_ID:
            parser.error("existing checkpoint identity differs")
        for name in FILES:
            digest = hashlib.sha256((target / name).read_bytes()).hexdigest()
            if digest != manifest["sha256"][name]:
                parser.error("checksum mismatch: " + name)
        print("Existing checkpoint verified: " + str(target))
        return
    target.mkdir(parents=True, exist_ok=False)
    manifest = {"model_id": MODEL_ID, "revision": REVISION, "sha256": {}}
    for name in FILES:
        url = "https://huggingface.co/" + MODEL_ID + "/resolve/" + REVISION + "/" + name
        request = urllib.request.Request(url, headers={"User-Agent": "AutoHar-SegFormer/0.1"})
        temporary = target / (name + ".part")
        digest = hashlib.sha256()
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                output.write(block)
                digest.update(block)
        temporary.rename(target / name)
        manifest["sha256"][name] = digest.hexdigest()
        print("Downloaded " + name, flush=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Checkpoint ready: " + str(target))


if __name__ == "__main__":
    main()
