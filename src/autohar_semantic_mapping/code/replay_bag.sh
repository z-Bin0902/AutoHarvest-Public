#!/usr/bin/env bash
set -eo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
ws="${AUTOHAR_WS:-/home/router/Data/ws_AutoHar_v2.0}"
mapping_root="${AUTOHAR_SEMANTIC_ROOT:-$ws/data/semantic_mapping}"
source /opt/ros/humble/setup.bash
source /home/router/Data/ws_lidar_driver/seyond_ros_driver/install/setup.bash
source "$ws/install/setup.bash"
export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$mapping_root/config/fastdds_local.xml"
export FASTDDS_DEFAULT_PROFILES_FILE="$FASTRTPS_DEFAULT_PROFILES_FILE"
export RMW_FASTRTPS_USE_QOS_FROM_XML=0
exec /usr/bin/python3 -B "$mapping_root/code/replay_bag.py" "$@"
