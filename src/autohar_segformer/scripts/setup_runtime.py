#!/usr/bin/env python3
"""Create an isolated venv inheriting the user's verified GPU torch installation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def run(command):
    subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-python", required=True)
    parser.add_argument("--runtime-dir", required=True)
    parser.add_argument("--wheelhouse", help="offline ARM64 Python 3.10 wheel directory")
    args = parser.parse_args()
    base = Path(args.base_python).expanduser().absolute()
    target = Path(args.runtime_dir).expanduser().absolute()
    requirements = Path(__file__).resolve().parent.parent / "requirements_runtime.txt"
    if not base.is_file():
        parser.error("base-python does not exist")
    probe = subprocess.check_output([str(base), "-c",
        "import torch,json; print(json.dumps({'torch':torch.__version__,"
        "'cuda':torch.cuda.is_available()}))"], text=True)
    if not json.loads(probe)["cuda"]:
        parser.error("base Python must have working CUDA torch")
    marker = target / "autohar_runtime.json"
    if target.exists():
        if not marker.is_file() or json.loads(marker.read_text())["base_python"] != str(base):
            parser.error("runtime exists and is not owned by this setup; choose a new directory")
    else:
        run([str(base), "-m", "venv", "--system-site-packages", str(target)])
        marker.write_text(json.dumps({"base_python": str(base)}, indent=2) + "\n")
    # Keep dependency test fixtures out of workspace package discovery.
    (target / "COLCON_IGNORE").touch()
    python = target / "bin/python"
    command = [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
    if args.wheelhouse:
        command += ["--no-index", "--find-links", str(Path(args.wheelhouse).expanduser())]
    command += ["-r", str(requirements)]
    run(command)
    run([str(python), "-c",
         "import torch,transformers,yaml,cv2; from transformers import SegformerForSemanticSegmentation;"
         "assert torch.cuda.is_available(); print('Runtime ready:',torch.__version__,transformers.__version__)"])
    print("python_executable:=" + str(python))


if __name__ == "__main__":
    main()
