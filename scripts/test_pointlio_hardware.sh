#!/bin/bash
# Point-LIO 真实硬件快速测试脚本
# 使用 Seyond LiDAR

echo "=========================================="
echo "Point-LIO 真实硬件测试"
echo "=========================================="
echo ""

GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'

# 检查工作区
if [ ! -d "~/Data/ws_AutoHar_v2.0" ]; then
    echo -e "${RED}工作区不存在${NC}"
    exit 1
fi

cd ~/Data/ws_AutoHar_v2.0
source /opt/ros/humble/setup.bash

# 检查 Point-LIO 是否已编译
if [ ! -d "install/point_lio" ]; then
    echo -e "${YELLOW}Point-LIO 未编译，开始编译...${NC}"
    colcon build --packages-select point_lio --cmake-args -DCMAKE_BUILD_TYPE=Release
    if [ $? -ne 0 ]; then
        echo -e "${RED}编译失败${NC}"
        exit 1
    fi
    echo -e "${GREEN}编译完成${NC}"
fi

source install/setup.bash

echo -e "${GREEN}启动 Point-LIO...${NC}"
echo ""
echo "注意："
echo "1. 确保 Seyond LiDAR 驱动正在运行"
echo "2. 确保 IMU 驱动正在运行（如果有）"
echo "3. 按 Ctrl+C 停止"
echo ""

# 启动 Point-LIO
ros2 launch point_lio hardware_seyond.launch.py rviz:=true