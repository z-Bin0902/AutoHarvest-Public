#!/bin/bash
# J501 PPS 状态检查（只读，不自动配置）
#
# 当前结论（2026-08-04）：
#   - Jetson 侧没有已经验证的 PPS 输入接法；
#   - 旧 40-pin Pin7、J30 pin5、J7 DI、J25 DO 接法均不得直接沿用；
#   - 普通 DC-DC 升压模块不能作为 PPS 边沿电平转换器；
#   - 当前系统使用 GNSS NMEA -> gpsd -> Chrony，PPS 接入暂缓。
#
# 本脚本不会 modprobe、不会修改 /etc/modules、不会写设备树。
#
# 用法：
#   bash setup_pps_jetson.sh
#   bash setup_pps_jetson.sh --watch gpiochipN LINE
set -u

if [ "${1:-}" = "--watch" ]; then
    CHIP="${2:?用法: $0 --watch gpiochipN LINE}"
    LINE="${3:?用法: $0 --watch gpiochipN LINE}"

    echo "只读监听 $CHIP line $LINE，等待 5 个边沿。"
    echo "前提：该线路已由硬件工程确认电压、极性和 Jetson 允许输入范围。"
    echo "按 Ctrl+C 可提前退出。"
    sudo gpiomon --num-events=5 "$CHIP" "$LINE"
    exit $?
fi

echo "=========================================="
echo "J501 PPS 当前状态（只读）"
echo "=========================================="
echo ""

echo "[1/4] GNSS 串口与 gpsd"
ls -l /dev/gnss_com2 2>/dev/null || echo "  [!] /dev/gnss_com2 不存在"
systemctl is-active gpsd 2>/dev/null || true
echo ""

echo "[2/4] Chrony"
chronyc sources -v 2>/dev/null || echo "  [!] chronyc 不可用"
echo ""

echo "[3/4] 现有 PPS 设备"
if compgen -G "/dev/pps*" >/dev/null; then
    ls -l /dev/pps*
    echo "  [注意] 设备存在不等于输入接线已验证，仍需 ppstest 和硬件边沿核验。"
else
    echo "  （无 /dev/pps*，符合当前 NMEA-only 基线）"
fi
echo ""

echo "[4/4] GPIO 控制器（仅列出，不猜测 PPS 引脚）"
gpiodetect 2>/dev/null || echo "  [!] gpiod 不可用"
echo ""

cat << 'EOF'
当前操作结论：
  1. 不修改设备树和 /etc/modules。
  2. 不把 24 V、普通升压模块输出或 RS232 直接接入 Jetson GPIO。
  3. Chrony 保持 NMEA-only，不添加 refclock PPS。
  4. 将来只有在确认具体输入引脚、电平转换器、极性，并用示波器或
     gpiomon 捕获稳定 1 Hz 边沿后，才新增 pps-gpio 和 Chrony PPS 配置。

继续当前项目请执行：
  - LiDAR/PTP：bash scripts/time_sync/cleanup_conflicts.sh --fix
  - 相机触发：按 docs/guides/HARDWARE_WIRING_GUIDE.md 的 eth1 + J25 DO3 流程
EOF
