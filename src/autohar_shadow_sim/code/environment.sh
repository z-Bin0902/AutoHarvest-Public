#!/usr/bin/env bash
# Shadow-simulation environment: ROS Humble + LiDAR driver overlay + this workspace's install, the perception
# runtime of autohar_semantic_mapping (TensorRT/CUDA) and the deployment roots under <ws>/data. Installs nothing.
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# resolve through the deployment-root symlink (data/shadow_sim/code -> src/autohar_shadow_sim/code)
AUTOHAR_WS="$(cd -- "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)"
export AUTOHAR_WS
source /opt/ros/humble/setup.bash
source /home/router/Data/ws_lidar_driver/seyond_ros_driver/install/setup.bash
source "$AUTOHAR_WS/install/setup.bash"
export AUTOHAR_SHADOW_ROOT="${AUTOHAR_SHADOW_ROOT:-$AUTOHAR_WS/data/shadow_sim}"
export AUTOHAR_SEMANTIC_ROOT="${AUTOHAR_SEMANTIC_ROOT:-$AUTOHAR_WS/data/semantic_mapping}"
SIM_ROOT="$AUTOHAR_SHADOW_ROOT"
SIM_PY="$AUTOHAR_SEMANTIC_ROOT/runtime/bin/python"
