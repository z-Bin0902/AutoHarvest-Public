#!/bin/bash
# Jetson 作为 PTP Grandmaster，向 Robin W1G LiDAR 授时
#
# 2026-07-29 修订（实机验证后）：
#   1. network_transport 改 UDPv4 —— tcpdump 实测雷达用 UDPv4（端口 319/320，
#      组播 224.0.1.129）发 Delay_Req。原配置的 L2 与雷达对不上，两边说不上话。
#   2. phc2sys 去掉 -w —— 主时钟模式下没有外部主钟可等，-w 会一直阻塞。
#   3. phc2sys 加 -S 0.01 —— PHC 上电从 0 起算，与系统时间差几十年，
#      默认不做步进只靠调频永远追不上（实测偏移在 ±1e8 ns 之间发散、
#      频率修正冲到 1.4 亿 ppb）。加步进阈值后收敛到几十 ns。
#   4. 启动前清理重复实例 —— 2026-07-17 遗留的 ptp4l-eth0/phc2sys-eth0 会与
#      本脚本创建的服务争抢同一 PHC。详见 cleanup_conflicts.sh。
#   5. priority1=10 + eth0 masterOnly —— 实机雷达也会参加 BMCA，且实测
#      priority1=128；必须让 Jetson 的数据集明确胜出并禁止 Jetson 进入从钟状态。
set -e

IFACE="${IFACE:-eth0}"

echo "=========================================="
echo "PTP Grandmaster 配置  (网卡: $IFACE)"
echo "=========================================="

echo "[1/6] 安装 linuxptp..."
sudo apt update
sudo apt install -y linuxptp ethtool

echo "[2/6] 验证硬件时间戳..."
ethtool -T "$IFACE" | grep -E "hardware-transmit|hardware-receive|PTP Hardware Clock" || true
if ! ethtool -T "$IFACE" | grep -q "hardware-transmit"; then
    echo "  [X] 不支持硬件时间戳"; exit 1
fi
echo "  [OK] 支持硬件时间戳"

if ! chronyc tracking 2>/dev/null | grep -qE 'Leap status[[:space:]]*:[[:space:]]*Normal'; then
    echo "  [X] Chrony 尚未同步（Leap status 不是 Normal），拒绝发布 clockClass 6"
    echo "      先检查 gpsd、GNRMC 与 chronyc sources -v"
    exit 1
fi
echo "  [OK] Chrony 已同步；当前绝对 UTC 精度由 NMEA 决定，不是 PPS 级"

echo "[3/6] 检查重复实例..."
STRAY="ptp4l-eth0.service phc2sys-eth0.service linuxptp.service"
for u in $STRAY; do
    if systemctl is-active --quiet "$u" 2>/dev/null; then
        echo "  [!] $u 正在运行 —— 会与本服务争抢 PHC"
        echo "      先执行： bash $(dirname "$0")/cleanup_conflicts.sh --fix"
        exit 1
    fi
done
echo "  [OK] 无冲突服务"

echo "[4/6] 写入 ptp4l 配置..."
sudo mkdir -p /etc/linuxptp
cat << EEOF | sudo tee /etc/linuxptp/ptp4l.conf >/dev/null
# PTP Grandmaster - Jetson Orin -> Robin W1G LiDAR

[global]
# 仅在 Chrony Leap status=Normal 时发布
clockClass 6
# NMEA-only：精度标为 unknown，不能伪报 PPS 100ns
clockAccuracy 0xFE
# 2026 年 TAI-UTC
utc_offset 37

# 低于实测雷达的 128，确保雷达选择 Jetson
priority1 10
priority2 128

# 传输方式：实测雷达使用 UDPv4（319/320，组播 224.0.1.129）
# 若换用只支持 L2 的设备，改为 L2；只支持 gPTP 的用 /usr/share/doc/linuxptp/examples/gPTP.cfg
network_transport UDPv4
delay_mechanism E2E
time_stamping hardware

# Orin nvethernet 必需：默认 tx 时戳等待过短会报 timeout / 巨大 offset
tx_timestamp_timeout 100

logging_level 6
# 1s
logSyncInterval 0
logMinDelayReqInterval 0
# 2s
logAnnounceInterval 1
domainNumber 0
slaveOnly 0
kernel_leap 1
step_threshold 0.00002

[$IFACE]
# Jetson 固定为主钟并忽略雷达 Announce
masterOnly 1
EEOF
echo "  [OK] /etc/linuxptp/ptp4l.conf"

echo "[5/6] 写入 systemd 服务..."
cat << EEOF | sudo tee /etc/systemd/system/ptp4l.service >/dev/null
[Unit]
Description=PTP daemon (Grandmaster)
Documentation=man:ptp4l(8)
After=network.target chrony.service
Requires=network.target
# 与 2026-07-17 遗留服务互斥，防止两个实例争抢同一 PHC
Conflicts=ptp4l-eth0.service linuxptp.service

[Service]
Type=simple
ExecStart=/usr/sbin/ptp4l -f /etc/linuxptp/ptp4l.conf -i $IFACE -m
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EEOF

cat << EEOF | sudo tee /etc/systemd/system/phc2sys.service >/dev/null
[Unit]
Description=Synchronize PTP Hardware Clock to system clock
Documentation=man:phc2sys(8)
After=ptp4l.service
Requires=ptp4l.service
Conflicts=phc2sys-eth0.service

[Service]
Type=simple
# -s CLOCK_REALTIME : 源 = 系统钟（由 chrony+GNSS 驯服）
# -c \$IFACE         : 目标 = 网卡 PHC
# -S 0.01           : 偏移 >10ms 直接步进（PHC 上电从 0 起，不步进则永远追不上）
# 注意：主时钟模式不能加 -w（无外部主钟可等，会一直阻塞）
ExecStart=/usr/sbin/phc2sys -s CLOCK_REALTIME -c $IFACE -m -O 0 -S 0.01
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EEOF

sudo systemctl daemon-reload
echo "  [OK] 服务已写入"

echo "[6/6] 启动..."
sudo systemctl enable ptp4l phc2sys
sudo systemctl restart ptp4l phc2sys
sleep 12

echo ""
echo "=== ptp4l ==="; sudo journalctl -u ptp4l -n 8 --no-pager
echo ""
echo "=== phc2sys ==="; sudo journalctl -u phc2sys -n 4 --no-pager
echo ""
echo "=== 实例数（各应为 1）==="
echo "  ptp4l   = $(pgrep -c -x ptp4l || echo 0)"
echo "  phc2sys = $(pgrep -c -x phc2sys || echo 0)"
echo ""
echo "=========================================="
echo "验收标准："
echo "  ptp4l 日志出现 'assuming the grand master role'"
echo "  phc2sys offset 收敛到几十至数百 ns（仅代表 system clock 与 PHC）"
echo "  各只有 1 个实例"
echo ""
echo "雷达侧：由 Jetson masterOnly 强制为 PTP 从钟。验证："
echo "  sudo tcpdump -i $IFACE -n -c 20 'udp port 319 or udp port 320'"
echo "  应只看到一套 Announce（gm clock class : 6）+ 雷达的 delay req"
echo "=========================================="
