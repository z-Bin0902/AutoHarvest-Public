"""Deployment paths shared by launch files and the operator asset check."""
import os
from pathlib import Path


def default_paths(workspace, environ=None):
    """Keep explicit operator overrides; never silently select another model."""
    env = os.environ if environ is None else environ
    root = Path(workspace)
    model = Path(env.get(
        "AUTOHAR_SEGFORMER_MODEL",
        str(root / "data/analysis/all_labels_training_20261008/checkpoint")))
    python = Path(env.get(
        "AUTOHAR_SEGFORMER_PYTHON",
        str(root / "data_o/runtime/segformer/bin/python")))
    return model.expanduser(), python.expanduser()


def check_assets(workspace):
    model, python = default_paths(workspace)
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        if not (model / name).is_file():
            raise RuntimeError("missing local model file: " + str(model / name))
    if not python.is_file() or not os.access(python, os.X_OK):
        raise RuntimeError("SegFormer interpreter is not executable: " + str(python))
    print("[PASS] SegFormer model: %s; interpreter: %s" % (model, python))
