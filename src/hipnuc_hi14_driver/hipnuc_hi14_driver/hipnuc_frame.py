# -*- coding: utf-8 -*-
"""HiPNUC 串口帧流解析（协议框架层）。

帧结构（官方公开协议，HiPNUC 全系模组一致）：
  [0x5A][0xA5][LEN_L][LEN_H][CRC_L][CRC_H][payload ...]
  LEN = payload 字节数（小端 uint16）
  CRC = CRC16-CCITT（poly 0x1021，init 0），计算范围 = 帧头前 4 字节 + payload，
        跳过 CRC 自身两个字节。

本模块与 0x83/0x91 等具体数据包内容无关；载荷解码见 hi83_decoder.py。
"""

from binascii import crc_hqx

SYNC = b"\x5a\xa5"
MAX_PAYLOAD = 1024  # 防御性上限：超过即认为同步错位


def crc16_ccitt(data: bytes, crc: int = 0) -> int:
    """与官方 hipnuc 示例 crc16_update 等价（poly 0x1021，MSB first，init 0）。"""
    return crc_hqx(data, crc) if data else crc


class FrameParser:
    """字节流 → 完整载荷。feed() 返回本次新解出的载荷 bytes 列表。

    统计量 frames_ok / crc_errors / resyncs 供上层诊断输出。
    """

    def __init__(self):
        self._buf = bytearray()
        self.frames_ok = 0
        self.crc_errors = 0
        self.resyncs = 0

    def feed(self, data: bytes):
        self._buf.extend(data)
        buf = self._buf
        out = []
        while True:
            i = buf.find(SYNC)
            if i < 0:
                # 留最后 1 字节，防止 0x5A 恰好被本批截断
                if len(buf) > 1:
                    del buf[:-1]
                break
            if i > 0:
                self.resyncs += 1
                del buf[:i]
            if len(buf) < 6:
                break
            length = buf[2] | (buf[3] << 8)
            if length > MAX_PAYLOAD:
                self.resyncs += 1
                del buf[:1]
                continue
            if len(buf) < 6 + length:
                break
            frame_crc = buf[4] | (buf[5] << 8)
            crc = crc16_ccitt(bytes(buf[0:4]))
            crc = crc16_ccitt(bytes(buf[6:6 + length]), crc)
            if crc == frame_crc:
                out.append(bytes(buf[6:6 + length]))
                self.frames_ok += 1
                del buf[:6 + length]
            else:
                self.crc_errors += 1
                del buf[:1]  # 逐字节重同步
        return out
