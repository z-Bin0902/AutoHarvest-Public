"""Prespecified sensor fusion placement comparison and its shared experiment paths."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PREV = ROOT / "camera_history_current_lidar80"
BASE = ROOT / "training80"
sys.path.insert(0, str(PREV))
from study import P, LOCK, SEEDS, H, W, CAMERA, arr_hash, camera_rows, digest, logits_file, read, rows, save_json, utc, write_csv

ARMS = ("F", "M")
NAMES = {"F":"像素前融合","M":"编码器中融合"}
SPEC = read(HERE / "protocol.json")

def run_dir(arm, seed):
    assert arm in ARMS and seed in SEEDS
    return HERE / "runs" / arm / f"seed_{seed}"

def signature(arm, seed):
    assert arm in ARMS and seed in SEEDS
    source = {n:digest(HERE/n) for n in ("protocol.json","config.py","fit.py","models.py","input_data.py","audit_inputs.py","model_checks.py")}
    source.update({str(p.relative_to(ROOT)):digest(p) for p in [
        PREV/"paired_model.py",PREV/"study.py",BASE/"files.py",BASE/"semantic_model.py",BASE/"train_semantic.py"]})
    return dict(arm=arm,seed=seed,code=source,shared_model=digest(ROOT.parent/"code"/"paper_model.py"),
                split=digest(ROOT/"split_lock.json"),training=digest(ROOT/"training_protocol.json"),
                inputs=digest(HERE/"input_proof.json"),model_checks=digest(HERE/"输入核验.json"))
