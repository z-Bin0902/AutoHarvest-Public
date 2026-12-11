#!/usr/bin/env bash
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source /opt/ros/humble/setup.bash
source /home/router/Data/ws_AutoHar_v2.0/install/setup.bash
root=/home/router/Data/semantic_mapping_video_20261027T124205Z
exec nice -n 10 "$root/runtime/bin/python" -B "$root/code/offline_video.py" "$@"
