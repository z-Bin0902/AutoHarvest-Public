#!/usr/bin/env bash
set -eo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
source /opt/ros/humble/setup.bash
source /home/router/Data/ws_AutoHar_v2.0/install/setup.bash
destination="$root/reproductions/$(date -u +%Y%m%dT%H%M%SZ)"
/usr/bin/python3 -B - "$root" "$destination" <<'PY'
import shutil,sys
from pathlib import Path
source,destination=map(Path,sys.argv[1:])
destination.mkdir(parents=True,exist_ok=False)
for name in ['code','config']:
    shutil.copytree(source/name,destination/name,ignore=shutil.ignore_patterns('._*','__pycache__'))
for name in ['results','evidence']:(destination/name).mkdir()
for name in ['runtime','models','tools']:(destination/name).symlink_to(source/name,target_is_directory=True)
for name in ['data_inventory.json','navigation_candidates.json','day5_candidate_windows.json','candidate_overrides.json','engine_manifest.json','engine_validation.json','protected_before.json']:
    shutil.copy2(source/'evidence'/name,destination/'evidence'/name)
PY
nice -n 10 "$destination/runtime/bin/python" -B "$destination/code/resource_guard.py"
nice -n 10 "$destination/runtime/bin/python" -B "$destination/code/prepare_multibatch.py"
nice -n 10 "$destination/runtime/bin/python" -B "$destination/code/run_highlights.py"
nice -n 10 "$destination/runtime/bin/python" -B "$destination/code/verify_gallery.py"
nice -n 10 "$destination/runtime/bin/python" -B "$destination/code/audit_multibatch.py"
nice -n 10 "$destination/runtime/bin/python" -B "$destination/code/package_delivery.py"
printf '%s\n' "$destination/results/downloads/index.html"
