#!/bin/bash
# Seyond LiDAR 驱动验证脚本（在 Jetson 上执行）
# 用途：一键检查网络、驱动状态、启动 LiDAR

set -e  # 遇到错误立即退出

echo "=========================================="
echo "Seyond LiDAR 驱动验证脚本"
echo "=========================================="
echo ""

# 颜色定义
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# ============================================
# 步骤 1: 网络检查
# ============================================
echo -e "${YELLOW}[步骤 1/5] 网络连接检查${NC}"
echo "LiDAR IP: 172.168.1.10"
echo ""

# 检查网卡配置
echo "当前网卡 IP 配置："
ip addr show | grep "inet.*172.168"
echo ""

# Ping 测试
echo "测试 LiDAR 连通性..."
if ping -c 3 172.168.1.10 > /dev/null 2>&1; then
    echo -e "${GREEN}✓ LiDAR 连接正常${NC}"
else
    echo -e "${RED}✗ 无法连接到 LiDAR (172.168.1.10)${NC}"
    echo ""
    echo "请检查："
    echo "1. LiDAR 是否上电？"
    echo "2. 网线是否连接？"
    echo "3. Jetson 网卡是否配置了 172.168.1.x IP？"
    echo ""
    echo "配置 IP 命令示例："
    echo "  sudo ip addr add 172.168.1.100/24 dev eth0"
    exit 1
fi
echo ""

# ============================================
# 步骤 2: 防火墙检查
# ============================================
echo -e "${YELLOW}[步骤 2/5] 防火墙检查${NC}"
if command -v ufw &> /dev/null; then
    if sudo ufw status | grep -q "8010.*ALLOW"; then
        echo -e "${GREEN}✓ 端口 8010 已开放${NC}"
    else
        echo -e "${YELLOW}! 端口 8010 未开放，正在配置...${NC}"
        sudo ufw allow 8010/tcp
        sudo ufw allow 8010/udp
        echo -e "${GREEN}✓ 端口 8010 已开放${NC}"
    fi
else
    echo -e "${YELLOW}! ufw 未安装，跳过防火墙检查${NC}"
fi
echo ""

# ============================================
# 步骤 3: 驱动工作区检查
# ============================================
echo -e "${YELLOW}[步骤 3/5] Seyond 驱动工作区检查${NC}"

LIDAR_WS=~/Data/ws_lidar_driver/seyond_ros_driver

if [ -d "$LIDAR_WS" ]; then
    echo -e "${GREEN}✓ 驱动工作区存在: $LIDAR_WS${NC}"
    
    # 检查是否已编译
    if [ -d "$LIDAR_WS/install" ]; then
        echo -e "${GREEN}✓ 驱动已编译${NC}"
    else
        echo -e "${RED}✗ 驱动未编译${NC}"
        echo "请先编译驱动："
        echo "  cd $LIDAR_WS"
        echo "  source /opt/ros/humble/setup.bash"
        echo "  ./build.bash"
        exit 1
    fi
else
    echo -e "${RED}✗ 驱动工作区不存在: $LIDAR_WS${NC}"
    echo "请先安装驱动："
    echo "  mkdir -p ~/Data/ws_lidar_driver"
    echo "  cd ~/Data/ws_lidar_driver"
    echo "  git clone --recursive https://github.com/Seyond-Inc/seyond_ros_driver.git"
    echo "  cd seyond_ros_driver"
    echo "  source /opt/ros/humble/setup.bash"
    echo "  ./build.bash"
    exit 1
fi
echo ""

# ============================================
# 步骤 4: 启动驱动
# ============================================
echo -e "${YELLOW}[步骤 4/5] 启动 Seyond LiDAR 驱动${NC}"
echo "驱动将在此终端启动"
echo "按 Ctrl+C 可以停止驱动"
echo ""
echo "启动后，请在另一个终端运行验证脚本："
echo "  ~/Data/ws_AutoHar_v2.0/tools/seyond/verify_seyond.sh"
echo ""

cd $LIDAR_WS
source install/setup.bash

echo "执行命令："
echo "  ros2 launch seyond start.py lidar_ip:=172.168.1.10 udp_port:=8010"
echo ""

# 启动驱动
ros2 launch seyond start.py lidar_ip:=172.168.1.10 udp_port:=8010