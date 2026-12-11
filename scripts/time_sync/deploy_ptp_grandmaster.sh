#!/bin/bash
# 一键部署：一致性检查 -> Chrony(GNSS) -> PTP Grandmaster
#
# 2026-07-29 修订：
#   - 先跑 cleanup_conflicts.sh，避免与 2026-07-17 遗留的
#     ptp4l-eth0/phc2sys-eth0 服务争抢同一 PHC
#   - PPS 不在主流程里：J501 当前没有已验证的 PPS 输入接法。
#     setup_pps_jetson.sh 只做只读诊断，不改设备树或 /etc/modules。
#     当前用 NMEA 驯服系统钟；绝对 UTC 精度不得按 PPS 指标表述。
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GNSS_DEV="${GNSS_DEV:-/dev/gnss_com2}"
IFACE="${IFACE:-eth0}"

echo "=========================================="
echo "Jetson 时间同步一键部署"
echo "=========================================="
echo ""
echo "将依次执行："
echo "  1. 服务一致性检查与清理（消除重复 ptp4l/phc2sys）"
echo "  2. Chrony + gpsd（GNSS NMEA -> 系统钟）  设备: $GNSS_DEV"
echo "  3. PTP Grandmaster（系统钟 -> $IFACE -> 雷达）"
echo ""
echo "前置确认："
echo "  - GNSS_COM2 经 USB-RS232 接入，能读到 \$GNRMC（状态 A、日期正确）"
echo "  - Robin W1G 网线直连 $IFACE（不过交换机），$IFACE 已配 172.168.1.100/24"
echo "  - $IFACE 必须 ipv4.never-default yes，否则会抢默认路由导致 SSH 断开"
echo ""
echo "PPS 不在本流程内（当前无已验证输入；setup_pps_jetson.sh 仅做只读诊断）"
echo ""
read -p "按 Enter 继续，Ctrl+C 取消..."

echo ""
echo "=========================================="
echo "步骤 1/3：服务一致性检查"
echo "=========================================="
bash "$SCRIPT_DIR/cleanup_conflicts.sh" --fix

echo ""
echo "=========================================="
echo "步骤 2/3：Chrony + gpsd"
echo "=========================================="
GNSS_DEV="$GNSS_DEV" bash "$SCRIPT_DIR/setup_chrony_gnss.sh"

echo ""
echo "=========================================="
echo "步骤 3/3：PTP Grandmaster"
echo "=========================================="
IFACE="$IFACE" bash "$SCRIPT_DIR/setup_ptp_master.sh"

cat << EOF

==========================================
部署完成
==========================================

链路：
  GNSS(UTC) --NMEA--> gpsd -> chrony -> 系统钟
                                          |
                                   phc2sys -> $IFACE PHC
                                          |
                                   ptp4l (Grandmaster)
                                          |
                                   Robin W1G (PTP 从钟)

验证：
  1. chronyc sources -v          # NMEA 前缀 #* ，reach 377
  2. chronyc tracking            # System time 收敛到 ms 内
  3. pgrep -c -x ptp4l           # 必须为 1
     pgrep -c -x phc2sys         # 必须为 1
  4. sudo journalctl -u phc2sys -n 3   # offset 几十 ns
  5. sudo journalctl -u ptp4l -n 8     # grand master role
  6. sudo tcpdump -i $IFACE -n -c 20 'udp port 319 or udp port 320'
     # 只有一套 Announce（gm clock class : 6）+ 雷达 delay req
  7. 雷达点云：
     ros2 launch seyond start.py lidar_ip:=172.168.1.10 udp_port:=8010
     ros2 topic delay /iv_points  # ~0.11s 且稳定（这是帧积累延迟，不是时钟误差）
     驱动日志里 lose_ptp_sync=0 是雷达固件报告的失锁次数，最权威

日志：
  sudo journalctl -u ptp4l -f
  sudo journalctl -u phc2sys -f
  sudo journalctl -u chrony -f
EOF
