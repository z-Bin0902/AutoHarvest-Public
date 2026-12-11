#!/usr/bin/env bash
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
source /opt/ros/humble/setup.bash
source /home/router/Data/ws_lidar_driver/seyond_ros_driver/install/setup.bash
source /home/router/Data/ws_AutoHar_v2.0/install/setup.bash
exec /usr/bin/python3 -B "$(dirname -- "${BASH_SOURCE[0]}")/start_live.py" "$@"
