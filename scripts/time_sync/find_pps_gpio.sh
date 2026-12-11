#!/bin/bash
# 兼容入口：旧版会扫描 GPIO 并提示已经作废的 J7 PPS 接线。
# 2026-08-04 起统一转发到只读状态检查，不再自动猜测 GPIO 行。
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[提示] find_pps_gpio.sh 已并入 setup_pps_jetson.sh。"
echo "当前没有已验证的 J501 PPS 输入；本命令不会修改系统或建议具体接线。"

exec bash "$SCRIPT_DIR/setup_pps_jetson.sh" "$@"