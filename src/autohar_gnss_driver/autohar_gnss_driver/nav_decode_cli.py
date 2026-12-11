#!/usr/bin/env python3
"""Decode captured MS-6111/MS-6T11 0x0075 NAV frames offline."""

from __future__ import annotations

import argparse
from pathlib import Path

from .gnss_protocol import FRAME_SIZE, NavStreamParser, decode_nav


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path, help='binary capture file')
    parser.add_argument('--count', type=int, default=1,
                        help='number of decoded frames to print')
    args = parser.parse_args()

    stream = NavStreamParser()
    data = args.capture.read_bytes()
    frames = stream.feed(data)
    print('bytes=%d complete_frames=%d frame_size=%d discarded_bytes=%d' % (
        len(data), len(frames), FRAME_SIZE, stream.discarded_bytes))
    if not frames:
        print('no complete AA 44 BD 6C 75 00 frame found')
        return 1

    for index, frame in enumerate(frames[:max(args.count, 0)], 1):
        print('\nframe=%d' % index)
        for key, value in decode_nav(frame).items():
            print('%s=%s' % (key, value))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
