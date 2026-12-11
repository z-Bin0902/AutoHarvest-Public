#!/usr/bin/env bash
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
source /opt/ros/humble/setup.bash
source /home/router/Data/ws_lidar_driver/seyond_ros_driver/install/setup.bash
source /home/router/Data/ws_AutoHar_v2.0/install/setup.bash
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
exec /usr/bin/python3 -B /home/router/Data/semantic_mapping_live_20261027T013453Z/code/watch_live.py "$@"
