#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HI14R2-URT-100集成USB配置工具：HI91@115200 → HI83@500Hz@921600。

当前项目没有IMU PPS；本工具只配置主USB串口数据格式和频率，不配置或证明同步。

用法（IMU 上电、驱动节点先停掉）：
    ros2 run hipnuc_hi14_driver hi14_config
    ros2 run hipnuc_hi14_driver hi14_config --port /dev/imu_hi14 --from-baud 115200 \\
        --to-baud 921600 --ontime 0.002 [--dry-run] [--verify-only]

流程：停流 → LOG VERSION / LOG COMCONFIG 留底 → LOG HI83 MAP+ONTIME
     → SERIALCONFIG（立即生效，自动重连新波特率）→ SAVECONFIG → REBOOT
     → 重连嗅探 4s，统计帧率与 tag 分布并判定达标。
幂等：若之前配到一半（IMU 已在 921600），加 --from-baud 921600 重跑即可。
"""
import argparse
import time

try:
    import serial
except ImportError as e:
    raise ImportError("需要 pyserial：sudo apt install python3-serial") from e


def send(ser, cmd, wait=0.35):
    ser.reset_input_buffer()
    ser.write((cmd + "\r\n").encode("ascii"))
    ser.flush()
    time.sleep(wait)
    raw = ser.read(ser.in_waiting or 0)
    txt = raw.decode("latin-1", "replace")
    printable = "".join(c for c in txt if c.isprintable() or c in "\r\n").strip()
    print(f">>> {cmd}")
    if printable:
        for line in printable.splitlines():
            if line.strip():
                print(f"    {line.strip()}")
    else:
        print("    (无文本回显)")
    return printable


def sniff(port, baud, seconds=4.0):
    """粗扫 0x5A A5 帧，统计帧率与 tag 分布（不校验 CRC，仅验证用）"""
    ser = serial.Serial(port, baud, timeout=0.2)
    buf = bytearray()
    tags = {}
    t0 = time.time()
    while time.time() - t0 < seconds:
        buf += ser.read(4096)
        i = 0
        while True:
            j = buf.find(b"\x5a\xa5", i)
            if j < 0 or j + 6 > len(buf):
                break
            length = buf[j + 2] | (buf[j + 3] << 8)
            if 0 < length and j + 6 + length <= len(buf):
                tags[buf[j + 6]] = tags.get(buf[j + 6], 0) + 1
                i = j + 6 + length
            else:
                break
        buf = buf[i:] if i else buf[-8192:]
    ser.close()
    return sum(tags.values()) / seconds, tags


def verify(a):
    print(f"== 验证：@{a.to_baud} 嗅探 4s ==")
    rate, tags = sniff(a.port, a.to_baud, 4.0)
    tag_str = ", ".join(f"0x{t:02X}×{n}" for t, n in sorted(tags.items())) or "无帧"
    print(f"帧率≈{rate:.1f} Hz | tag 分布: {tag_str}")
    target = 1.0 / float(a.ontime)
    n83 = tags.get(0x83, 0)
    total = sum(tags.values()) or 1
    if n83 and abs(rate - target) < target * 0.15 and n83 >= 0.95 * total:
        print(f"✅ 达标：0x83 @ ~{target:.0f}Hz。启动驱动：ros2 launch hipnuc_hi14_driver hi14_driver.launch.py")
    elif n83:
        print("⚠ 有 0x83 但帧率/纯度不达标——把本输出贴回排查（可能 ONTIME 未生效或混有其他包）")
    else:
        print("❌ 未见 0x83——配置未生效。加 --from-baud 921600 重跑；仍失败贴回全部输出")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/imu_hi14")
    ap.add_argument("--from-baud", type=int, default=115200)
    ap.add_argument("--to-baud", type=int, default=921600)
    ap.add_argument("--ontime", default="0.002", help="HI83 周期秒：0.002=500Hz（实测本固件把 0.0025 也按 2ms=500Hz 执行）")
    ap.add_argument("--map", dest="map_", default="0x000000FF", help="HI83 字段掩码")
    ap.add_argument("--dry-run", action="store_true", help="只打印将发送的指令")
    ap.add_argument("--verify-only", action="store_true", help="只按 --to-baud 嗅探验证")
    a = ap.parse_args()

    if a.verify_only:
        verify(a)
        return

    cmds = ["LOG HI91 ONTIME 0", "LOG VERSION", "LOG COMCONFIG",
            f"LOG HI83 MAP {a.map_}", f"LOG HI83 ONTIME {a.ontime}"]
    if a.dry_run:
        print(f"将按顺序发送（@{a.from_baud}）：")
        for c in cmds:
            print("  " + c)
        print(f"  SERIALCONFIG {a.to_baud}   # 立即生效，随后重连新波特率")
        print("  SAVECONFIG / REBOOT（新波特率下）")
        return

    print(f"== 第 1 步：@{a.from_baud} 停流 + 留底 + 配置 HI83 ==")
    ser = serial.Serial(a.port, a.from_baud, timeout=0.2)
    for c in cmds:
        send(ser, c)

    print(f"== 第 2 步：SERIALCONFIG {a.to_baud}（立即生效，重连）==")
    send(ser, f"SERIALCONFIG {a.to_baud}", wait=0.2)
    ser.close()
    time.sleep(0.3)

    print(f"== 第 3 步：@{a.to_baud} SAVECONFIG + REBOOT ==")
    ser = serial.Serial(a.port, a.to_baud, timeout=0.2)
    send(ser, "SAVECONFIG", wait=0.6)
    send(ser, "REBOOT", wait=0.2)
    ser.close()
    print("等待重启（3s）...")
    time.sleep(3.0)
    verify(a)


if __name__ == "__main__":
    main()
