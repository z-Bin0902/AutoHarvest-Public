#!/bin/bash
# Jetson Chrony + gpsd 时间同步配置（当前仅 GNSS NMEA；PPS 暂缓）
#
# 2026-07-29 修订（实机验证后）：
#   1. NMEA 源去掉 noselect —— 原配置让 NMEA 只作参考不参与同步，
#      在 PPS 未接入时导致系统钟完全不同步。实测去掉后 NMEA 单独可达
#      亚毫秒（reach 377，offset +99us）。
#   2. 删除公网 NTP 池（cn.pool.ntp.org / ntp.aliyun.com）—— 调试期它们
#      会掩盖 GNSS 故障（看着同步了其实来自互联网），整车上路也无外网。
#   3. gpsd DEVICES 去掉 /dev/pps0 且 USBAUTO=false。当前没有已验证的
#      J501 PPS 输入，Chrony 保持 NMEA-only；不要沿用旧 J7/J30 接法。
#   4. 设备名改用 udev 固定符号链接，避免 ttyUSB 编号随插拔漂移。
#   5. gpsd 加 -s 指定波特率 —— 2026-07-30 实测自动探测失败，卡在 9600 且
#      不识别驱动（DEVICES 无 driver 字段），chrony reach 归零。
#   6. 已知坑：FTDI 掉线重连后 ttyUSB 编号会变（实测 ttyUSB1 -> ttyUSB0），
#      udev 符号链接会自动跟随，但 gpsd 持有旧 fd 不会自愈，必须 restart gpsd。
#   7. FTDI 转换器 latency_timer 默认 16ms，会给 NMEA 到达时刻带来同等
#      抖动；无 PPS 时这直接决定精度，故设为 1ms。
set -e

GNSS_DEV="${GNSS_DEV:-/dev/gnss_com2}"   # 可用环境变量覆盖，如 GNSS_DEV=/dev/ttyUSB0
GNSS_BAUD="${GNSS_BAUD:-115200}"      # 钉死波特率：gpsd 自动探测不可靠

echo "=========================================="
echo "Chrony + gpsd 配置  (设备: $GNSS_DEV)"
echo "=========================================="

echo "[1/5] 安装软件包..."
sudo apt update
sudo apt install -y gpsd gpsd-clients chrony pps-tools

echo "[2/5] 检查 GNSS 设备..."
if [ ! -e "$GNSS_DEV" ]; then
    echo "  [X] $GNSS_DEV 不存在。"
    echo "      可用串口："; ls -l /dev/ttyUSB* /dev/ttyACM* 2>/dev/null || echo "      （无）"
    echo "      用 GNSS_DEV=/dev/ttyUSBx bash $0 指定，或先做 udev 规则。"
    exit 1
fi
echo "  [OK] $GNSS_DEV 存在"

# FTDI 降低 latency_timer（非 FTDI 会静默跳过）
REAL=$(readlink -f "$GNSS_DEV"); BASE=$(basename "$REAL")
LT="/sys/bus/usb-serial/devices/$BASE/latency_timer"
if [ -w "$LT" ]; then
    echo 1 | sudo tee "$LT" >/dev/null && echo "  [OK] $BASE latency_timer=1ms（原默认16ms）"
fi

echo "[3/5] 配置 gpsd..."
sudo systemctl stop gpsd gpsd.socket 2>/dev/null || true
cat << EEOF | sudo tee /etc/default/gpsd >/dev/null
# GNSS 授时源（NMEA-only）。当前不配置 PPS。
START_DAEMON="true"
GPSD_OPTIONS="-n -s $GNSS_BAUD"
DEVICES="$GNSS_DEV"
USBAUTO="false"
GPSD_SOCKET="/var/run/gpsd.sock"
EEOF
sudo systemctl enable gpsd
sudo systemctl restart gpsd
sleep 3
echo "  [OK] gpsd 已启动"
timeout 10 gpspipe -r -n 5 || echo "  [!] gpsd 无数据 —— 检查 GNSS 接线/波特率/定位状态"

echo "[4/5] 配置 chrony..."
[ -f /etc/chrony/chrony.conf.bak ] || sudo cp /etc/chrony/chrony.conf /etc/chrony/chrony.conf.bak
cat << 'EEOF' | sudo tee /etc/chrony/chrony.conf >/dev/null
# GNSS 时间同步（备份：/etc/chrony/chrony.conf.bak）

# --- NMEA（经 gpsd 共享内存）---
# 不加 noselect：PPS 未接入时 NMEA 需能独立驯服系统钟（实测可达亚毫秒）
refclock SHM 0 refid NMEA precision 1e-1 offset 0.0 delay 0.2

# PPS 当前明确不配置：J501 尚无已验证输入接法。
# 不要依据旧文档添加 refclock PPS；见 setup_pps_jetson.sh 的只读状态说明。

# 不配公网 NTP：调试期会掩盖 GNSS 故障，整车上路也无外网
makestep 1.0 3
driftfile /var/lib/chrony/drift
maxupdateskew 100.0
rtcsync
logdir /var/log/chrony
log measurements statistics tracking
EEOF
sudo systemctl restart chrony
echo "  [OK] chrony 已重启，等待收敛（25s）..."
sleep 25

echo "[5/5] 验证"
echo ""; echo "=== chronyc sources ==="; chronyc sources -v
echo ""; echo "=== chronyc tracking ==="; chronyc tracking
echo ""
echo "=========================================="
echo "验收标准："
echo "  NMEA 行前缀为 #* （已选中，reach 应涨到 377）"
echo "  System time 收敛到 ms 以内"
echo "  当前为 NMEA-only；PPS 接入未验证，不添加 PPS refclock"
echo "=========================================="
