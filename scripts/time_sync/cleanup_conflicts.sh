#!/bin/bash
# 时间同步服务一致性检查与清理
#
# 背景（2026-07-29 实测）：
#   2026-07-17 冒烟测试时手工建了 ptp4l-eth0.service / phc2sys-eth0.service
#   （只存在于 Jetson，仓库无记录）；setup_ptp_master.sh 又建了
#   ptp4l.service / phc2sys.service。两套并存的后果：
#     - 同一个 PHC 被两个进程争抢 → phc2sys 偏移从 ~50ns 劣化到 ~3000ns
#     - 雷达收到两份 clockClass 矛盾的 Announce（248 vs 6），时钟源不确定
#   本脚本只保留仓库管理的一套：ptp4l.service + phc2sys.service
#
# 用法：bash cleanup_conflicts.sh          # 只检查，不改动
#       bash cleanup_conflicts.sh --fix    # 实际清理
set -u

FIX=0
[ "${1:-}" = "--fix" ] && FIX=1

KEEP="ptp4l.service phc2sys.service"                              # 仓库管理，保留
STRAY="ptp4l-eth0.service phc2sys-eth0.service linuxptp.service"  # 遗留，清除
STAMP=$(date +%Y%m%d)

echo "=========================================="
echo "时间同步服务一致性检查"
echo "=========================================="
echo ""

echo "[1/4] 所有 PTP 相关 systemd 单元"
systemctl list-units --all --no-pager --no-legend 2>/dev/null \
    | grep -iE 'ptp|linuxptp|phc2sys' || echo "  （无）"
echo ""

echo "[2/4] 运行中的进程"
ps aux | grep -E '[p]tp4l|[p]hc2sys' || echo "  （无）"
N_PTP=$(pgrep -c -x ptp4l 2>/dev/null || true); N_PTP=${N_PTP:-0}
N_PHC=$(pgrep -c -x phc2sys 2>/dev/null || true); N_PHC=${N_PHC:-0}
echo ""
echo "  ptp4l 实例数   = $N_PTP （应为 1）"
echo "  phc2sys 实例数 = $N_PHC （应为 1）"
if [ "$N_PTP" -gt 1 ] || [ "$N_PHC" -gt 1 ]; then
    echo "  [X] 存在重复实例：争抢同一 PHC，偏移劣化 + Announce 冲突"
else
    echo "  [OK] 无重复"
fi
echo ""

echo "[3/4] 处理遗留服务"
FOUND=0
for u in $STRAY; do
    if systemctl list-unit-files --no-pager --no-legend 2>/dev/null | grep -q "^$u"; then
        FOUND=1
        if [ "$FIX" -eq 1 ]; then
            echo "  -> 清除 $u"
            sudo systemctl stop "$u" 2>/dev/null || true
            sudo systemctl disable "$u" 2>/dev/null || true
            # 直接 mask 会因同名文件存在而失败，先移走再 mask
            if [ -f "/etc/systemd/system/$u" ]; then
                sudo mv "/etc/systemd/system/$u" "/etc/systemd/system/$u.disabled-$STAMP"
                echo "     已备份为 $u.disabled-$STAMP"
            fi
            sudo systemctl mask "$u" 2>/dev/null && echo "     已 mask（防止被再次拉起）"
        else
            echo "  [!] 发现遗留服务 $u"
        fi
    fi
done
[ "$FOUND" -eq 0 ] && echo "  [OK] 未发现遗留服务"
[ "$FIX" -eq 1 ] && sudo systemctl daemon-reload
echo ""

echo "[4/4] 保留服务状态"
if [ "$FIX" -eq 1 ]; then
    for u in $KEEP; do
        sudo systemctl restart "$u" 2>/dev/null && echo "  [OK] 已重启 $u"
    done
    echo "  等待 phc2sys 收敛（12s）..."
    sleep 12
    echo ""
    echo "=== 清理后进程 ==="
    ps aux | grep -E '[p]tp4l|[p]hc2sys'
    echo ""
    echo "=== phc2sys 偏移（应为几十 ns，不是几千）==="
    sudo journalctl -u phc2sys -n 3 --no-pager | grep -oE 'offset +[-0-9]+' || true
else
    for u in $KEEP; do
        if systemctl is-active --quiet "$u"; then echo "  [OK] $u 运行中"
        else echo "  [!] $u 未运行"; fi
    done
fi

echo ""
echo "=========================================="
[ "$FIX" -eq 0 ] && echo "以上仅为检查。执行清理： bash $0 --fix"
echo "=========================================="
