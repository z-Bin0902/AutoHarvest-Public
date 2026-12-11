#!/usr/bin/env python3
"""Fetch the pinned official checkpoint; verify bytes before any torch load."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def main():
    p=argparse.ArgumentParser();p.add_argument("--output-dir",required=True);a=p.parse_args()
    source=Path(__file__).resolve().parent.parent/"config"
    manifest=json.loads((source/"download_manifest.json").read_text())
    target=Path(a.output_dir).expanduser()
    if target.exists():
        local=target/"download_manifest.json"
        if not local.is_file() or json.loads(local.read_text())!=manifest:
            p.error("existing directory is not this pinned model; choose a new directory")
        for name,digest in manifest["deployed_files"].items():
            if hashlib.sha256((target/name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError("checksum mismatch: "+name)
        print("Existing model verified:",target);return
    target.mkdir(parents=True)
    entries={"model.pth":manifest["files"]["model.pth"],
             "upstream_config.yml":manifest["files"]["randlanet_semantickitti.yml"]}
    for name,entry in entries.items():
        with urllib.request.urlopen(entry["url"],timeout=60) as response:data=response.read()
        if hashlib.sha256(data).hexdigest()!=manifest["deployed_files"][name]:
            raise RuntimeError("download SHA256 mismatch: "+name)
        (target/name).write_bytes(data)
    data=(source/"model_config.json").read_bytes()
    if hashlib.sha256(data).hexdigest()!=manifest["deployed_files"]["config.json"]:
        raise RuntimeError("packaged config hash mismatch")
    (target/"config.json").write_bytes(data)
    (target/"download_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Model ready:",target)


if __name__=="__main__":main()
