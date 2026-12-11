#!/usr/bin/env bash
set -eo pipefail
root=/home/router/Data/semantic_mapping_video_20261027T124205Z
/usr/bin/python3 -B - "$root" <<'PY'
from pathlib import Path
import sys
target=sys.argv[1]+'/code/offline_video.py'
for p in Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:args=(p/'cmdline').read_bytes().split(b'\0')
    except OSError:continue
    if target.encode() in args:
        raise SystemExit('本版本已有制片任务运行；未启动重复任务，也未停止现有任务。')
PY
result="$root/results/replay_$(date -u +%Y%m%dT%H%M%SZ)"
bash "$root/code/make_full_video.sh" --output "$result"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
source /opt/ros/humble/setup.bash
source /home/router/Data/ws_AutoHar_v2.0/install/setup.bash
"$root/runtime/bin/python" -B "$root/code/verify_video_delivery.py" --input "$result"
"$root/runtime/bin/python" -B "$root/code/build_video_report.py" --input "$result" --output "$result/player"
printf '%s\n' "$result/player/report.html"
