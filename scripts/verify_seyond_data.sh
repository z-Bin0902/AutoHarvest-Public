#!/bin/bash
# Seyond LiDAR 数据验证脚本
# 用途：验证点云数据格式是否满足 Point-LIO 要求

echo "=========================================="
echo "Seyond LiDAR 数据验证"
echo "=========================================="
echo ""

GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'

# 自动检测点云 topic
echo "正在检测点云 topic..."
TOPIC=$(ros2 topic list | grep -E "(iv_points|points|cloud)" | head -1)

if [ -z "$TOPIC" ]; then
    echo -e "${RED}✗ 未找到点云 topic${NC}"
    echo "请确认 Seyond 驱动已启动"
    echo "运行 'ros2 topic list' 查看所有 topic"
    exit 1
fi

echo -e "${GREEN}✓ 找到点云 topic: $TOPIC${NC}"
echo ""

# 检查 1: Topic 类型
echo "[检查 1/5] 验证消息类型..."
TYPE=$(ros2 topic type $TOPIC)
if [ "$TYPE" = "sensor_msgs/msg/PointCloud2" ]; then
    echo -e "${GREEN}✓ 消息类型正确: $TYPE${NC}"
else
    echo -e "${RED}✗ 消息类型错误: $TYPE${NC}"
    echo "期望: sensor_msgs/msg/PointCloud2"
    exit 1
fi
echo ""

# 检查 2: 发布频率
echo "[检查 2/5] 测量发布频率（10秒采样）..."
RATE=$(ros2 topic hz $TOPIC --window 10 2>&1 | grep "average rate" | awk '{print $3}')
if [ -z "$RATE" ]; then
    echo -e "${RED}✗ 无法获取频率${NC}"
    exit 1
fi

RATE_INT=$(echo $RATE | cut -d. -f1)
if [ "$RATE_INT" -ge 8 ]; then
    echo -e "${GREEN}✓ 频率正常: ${RATE} Hz${NC}"
else
    echo -e "${YELLOW}! 频率偏低: ${RATE} Hz (期望 ~10 Hz)${NC}"
fi
echo ""

# 检查 3: 点云字段
echo "[检查 3/5] 检查点云字段..."
FIELDS=$(ros2 topic echo $TOPIC --once | grep -A 30 "fields:" | grep "name:")

echo "检测到的字段："
echo "$FIELDS" | sed 's/^/  /'
echo ""

# 必需字段检查
HAS_TIMESTAMP=false
HAS_SCAN_ID=false
HAS_XYZ=false
HAS_INTENSITY=false

if echo "$FIELDS" | grep -q "timestamp"; then
    HAS_TIMESTAMP=true
fi

if echo "$FIELDS" | grep -q "scan_id\|ring"; then
    HAS_SCAN_ID=true
fi

if echo "$FIELDS" | grep -q "name: \"x\"" && \
   echo "$FIELDS" | grep -q "name: \"y\"" && \
   echo "$FIELDS" | grep -q "name: \"z\""; then
    HAS_XYZ=true
fi

if echo "$FIELDS" | grep -q "intensity"; then
    HAS_INTENSITY=true
fi

echo "字段验证："
if [ "$HAS_XYZ" = true ]; then
    echo -e "  ${GREEN}✓ x, y, z (坐标)${NC}"
else
    echo -e "  ${RED}✗ x, y, z (坐标) - 缺失${NC}"
fi

if [ "$HAS_INTENSITY" = true ]; then
    echo -e "  ${GREEN}✓ intensity (强度)${NC}"
else
    echo -e "  ${YELLOW}! intensity (强度) - 缺失 (可选)${NC}"
fi

if [ "$HAS_TIMESTAMP" = true ]; then
    echo -e "  ${GREEN}✓ timestamp (每点时间戳) - Point-LIO 必需${NC}"
else
    echo -e "  ${RED}✗ timestamp (每点时间戳) - 缺失 - Point-LIO 必需！${NC}"
    echo ""
    echo "Point-LIO 需要 per-point timestamp 字段进行运动补偿"
    echo "请确认 Seyond 驱动配置正确（默认 PointXYZIT 格式）"
fi

if [ "$HAS_SCAN_ID" = true ]; then
    echo -e "  ${GREEN}✓ scan_id/ring (扫描线索引) - Point-LIO 推荐${NC}"
else
    echo -e "  ${YELLOW}! scan_id/ring (扫描线索引) - 缺失 (Point-LIO 可选)${NC}"
fi
echo ""

# 检查 4: Frame ID
echo "[检查 4/5] 检查 frame_id..."
FRAME_ID=$(ros2 topic echo $TOPIC --once | grep "frame_id:" | head -1 | awk '{print $2}' | tr -d "'\"")
echo "  frame_id: $FRAME_ID"

if [ -z "$FRAME_ID" ]; then
    echo -e "  ${RED}✗ frame_id 为空${NC}"
else
    echo -e "  ${GREEN}✓ frame_id 已设置${NC}"
fi
echo ""

# 检查 5: 点数统计
echo "[检查 5/5] 点云统计..."
WIDTH=$(ros2 topic echo $TOPIC --once | grep "^width:" | awk '{print $2}')
HEIGHT=$(ros2 topic echo $TOPIC --once | grep "^height:" | awk '{print $2}')
TOTAL_POINTS=$((WIDTH * HEIGHT))

echo "  width: $WIDTH"
echo "  height: $HEIGHT"
echo "  总点数: $TOTAL_POINTS"

if [ "$TOTAL_POINTS" -gt 1000 ]; then
    echo -e "  ${GREEN}✓ 点数正常${NC}"
else
    echo -e "  ${YELLOW}! 点数偏少: $TOTAL_POINTS${NC}"
fi
echo ""

# 总结
echo "=========================================="
echo "验证总结"
echo "=========================================="

PASS=true
if [ "$HAS_XYZ" = false ]; then PASS=false; fi
if [ "$HAS_TIMESTAMP" = false ]; then PASS=false; fi

if [ "$PASS" = true ]; then
    echo -e "${GREEN}✓ Seyond LiDAR 数据格式满足 Point-LIO 基本要求${NC}"
    echo ""
    echo "下一步："
    echo "1. 记录以下信息："
    echo "   - Topic 名称: $TOPIC"
    echo "   - Frame ID: $FRAME_ID"
    echo "   - 发布频率: ${RATE} Hz"
    echo "   - 扫描线数: $(echo "$FIELDS" | grep -c "scan_id" || echo "未知")"
    echo ""
    echo "2. 准备 Point-LIO 配置文件"
    echo "3. 验证 IMU 驱动"
else
    echo -e "${RED}✗ Seyond LiDAR 数据格式不满足 Point-LIO 要求${NC}"
    echo ""
    echo "问题："
    if [ "$HAS_TIMESTAMP" = false ]; then
        echo "  - 缺少 timestamp 字段（Point-LIO 运动补偿必需）"
    fi
    if [ "$HAS_XYZ" = false ]; then
        echo "  - 缺少 x/y/z 坐标字段"
    fi
fi
echo ""