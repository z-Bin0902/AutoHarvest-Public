#!/usr/bin/env bash
set -eo pipefail
root=/home/router/Data/semantic_mapping_live_20261027T013453Z
tag=$(date -u +%Y%m%dT%H%M%SZ)
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export MPLCONFIGDIR="$root/evidence/matplotlib_cache"
source /opt/ros/humble/setup.bash
source /home/router/Data/ws_lidar_driver/seyond_ros_driver/install/setup.bash
source /home/router/Data/ws_AutoHar_v2.0/install/setup.bash
python3 -B "$root/code/resource_guard.py"
python3 -B "$root/code/benchmark.py" --prefix "$tag"
python3 -B "$root/code/summarize.py"
CUDA_VISIBLE_DEVICES="" /home/router/Data/ws_AutoHar_v2.0/data_o/runtime/segformer/bin/python -B "$root/code/render_report.py" --output "$root/results/${tag}_delivery"
python3 -B "$root/code/verify_delivery.py" --output "$root/results/${tag}_delivery/acceptance.json"
echo "$root/results/${tag}_delivery/report.html"
