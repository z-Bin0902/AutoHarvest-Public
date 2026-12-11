# -*- coding: utf-8 -*-
"""0x83 数据包载荷解码。

布局已于 2026-07-18 用真机 4 帧 hexdump 反推核对（MAP=0x000000FF，payload=92B）：

  off  size  内容                              锚点依据
  0    1     tag = 0x83
  1    2     main_status (u16 LE)              实测 0x1800：bit11=1(未同步)与无GPS现状一致 ⚠见下
  3    1     保留（实测恒 0x01）
  4    4     MAP 回显 (u32 LE)                 实测 ff 00 00 00 = 0x000000FF ✓
  8    12    acc 3×f32 (m/s²)                  静止 z≈9.77 ✓
  20   12    gyr 3×f32 (rad/s)                 静止 ~1e-4 ✓
  32   12    mag 3×f32（R2 无磁力计，恒 0）     实测全零 ✓
  44   12    rpy 3×f32 (deg)                   roll 0.89° 与 acc_x=-0.15 相符 ✓
  56   16    quat w,x,y,z 4×f32                模长 0.99998 ✓
  72   4     system_time u32（微秒！）          每帧 +2000µs=500Hz；510.85s=开机8.5min ✓
  76   4     气压 f32?（本机未装，实测全零）
  80   7     UTC：year-2000(u8) month(u8) day(u8) hour(u8) minute(u8) + 分内毫秒(u16 LE)
             未同步默认走 2000-01-01，实测 00:08:30.916 与 system_time 510.85s 互证 ✓
  87   5     保留（实测全零）

⚠ 历史残留不确定点：main_status也可能在[2..3]（LE=0x0118）。当前取[1..2]
  （0x1800），因bit11=1与无GPS输入的历史实测一致。当前项目不接PPS/GPRMC，
  `stamp_source=system_time`不依赖该位；不得为核对此字段临时增加同步接线。

已确认不变：acc=m/s²、gyr=rad/s（比例 1）；main_status bit11=UTC_SYNCED（1=未同步）。
帧框架（0x5AA5/CRC）不依赖本表，见 hipnuc_frame.py。
"""
import struct
from dataclasses import dataclass
from typing import Optional, Tuple

TAG = 0x83
EXPECTED_MAP = 0x000000FF
PAYLOAD_LEN = 92
STATUS_OFF = 1          # ⚠ 备选 2，判别法见文件头
UTC_SYNCED_BIT = 11     # 1 = 未同步（已确认语义）

# 兼容旧引用（driver_node 的长度告警用）
FULL_LEN = PAYLOAD_LEN


class DecodeError(ValueError):
    pass


@dataclass
class Hi83Sample:
    main_status: int = 0
    field_map: int = 0
    acc: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyr: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    mag: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_wxyz: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    system_time_us: int = 0
    utc: Optional[tuple] = None   # (year, month, day, hour, minute, sec, ms)
    baro_pa: float = 0.0

    @property
    def utc_synced(self) -> bool:
        """bit11=1 表示未同步（已确认语义），返回 True 表示已对齐 UTC。"""
        return not ((self.main_status >> UTC_SYNCED_BIT) & 1)

    def utc_valid(self) -> bool:
        """防御性合理性检查。未同步时 year=2000 会被拒掉，与 bit11 双保险。"""
        if self.utc is None:
            return False
        y, mo, d, h, mi, s, ms = self.utc
        return (2020 <= y <= 2099 and 1 <= mo <= 12 and 1 <= d <= 31
                and h < 24 and mi < 60 and s <= 60 and ms < 1000)


def decode(payload: bytes) -> Hi83Sample:
    """解析一条 0x83 载荷（按 2026-07-18 实测布局，固定偏移）。"""
    if not payload or payload[0] != TAG:
        raise DecodeError("not a 0x83 packet (tag=0x%02x)" % (payload[0] if payload else 0))
    if len(payload) != PAYLOAD_LEN:
        raise DecodeError(
            "0x83 载荷 %dB ≠ 已核对布局 %dB —— MAP 被改过？用 debug_dump_frames 重新核对"
            % (len(payload), PAYLOAD_LEN))
    fmap = struct.unpack_from("<I", payload, 4)[0]
    if fmap != EXPECTED_MAP:
        raise DecodeError(
            "MAP 回显 0x%08X ≠ 0x%08X —— 布局仅按 MAP=0xFF 核对过" % (fmap, EXPECTED_MAP))
    s = Hi83Sample(
        main_status=struct.unpack_from("<H", payload, STATUS_OFF)[0],
        field_map=fmap,
        acc=struct.unpack_from("<3f", payload, 8),
        gyr=struct.unpack_from("<3f", payload, 20),
        mag=struct.unpack_from("<3f", payload, 32),
        rpy=struct.unpack_from("<3f", payload, 44),
        quat_wxyz=struct.unpack_from("<4f", payload, 56),
        system_time_us=struct.unpack_from("<I", payload, 72)[0],
        baro_pa=struct.unpack_from("<f", payload, 76)[0],
    )
    y2, mo, d, h, mi = struct.unpack_from("<5B", payload, 80)
    ms_of_min = struct.unpack_from("<H", payload, 85)[0]
    s.utc = (2000 + y2, mo, d, h, mi, ms_of_min // 1000, ms_of_min % 1000)
    return s


def hexdump(payload: bytes, width: int = 16) -> str:
    """核对 offset 用：带偏移标尺的十六进制转储。"""
    lines = []
    for i in range(0, len(payload), width):
        chunk = payload[i:i + width]
        lines.append("%04d: %s" % (i, " ".join("%02x" % b for b in chunk)))
    return "\n".join(lines)
