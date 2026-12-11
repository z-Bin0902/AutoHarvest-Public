"""Files for the paired encoder replacement. The previous experiment is read-only."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "scan_vehicle_relabel80"
sys.path.insert(0, str(BASE))
from paths import H, W, SEEDS, CLASSES, digest, read, save

EDGE_NAMES = ("dx_m", "dy_m", "dz_m", "reflectivity_change", "slant_change_m",
              "detrended_dz_m", "same_scan", "valid_measured_neighbor")
REGION_NAMES = ("lowest_minus_center_m", "highest_minus_center_m", "height_p90_p10_m",
                "height_sd_m", "plane_inclination_x", "plane_inclination_y", "region_valid")
K = 8

def run_dir(method, seed):
    assert method == "M" and seed in SEEDS
    return HERE / "runs" / f"seed_{seed}"
