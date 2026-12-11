#!/usr/bin/env bash
# verify_seyond.sh -- post-launch sanity check for the Seyond LiDAR driver.
# Run AFTER `ros2 launch seyond start.py ...` is up in another terminal, with both
# /opt/ros/humble/setup.bash AND the driver's install/setup.bash sourced.
#
# Usage: ./verify_seyond.sh [topic] [expected_frame]
#   No args -> auto-detects the sensor_msgs/msg/PointCloud2 topic
#   (start.py advertises 'iv_points', which usually resolves to /iv_points).
set -u
EXP_FRAME="${2:-seyond}"
pass=0; fail=0
ok(){ printf "  \033[1;32mOK\033[0m   %s\n" "$1"; pass=$((pass+1)); }
no(){ printf "  \033[1;31mFAIL\033[0m %s\n" "$1"; fail=$((fail+1)); }

command -v ros2 >/dev/null || { echo "ros2 not on PATH -- source /opt/ros/humble/setup.bash and the driver install/setup.bash first"; exit 2; }

TOPIC="${1:-}"
if [ -z "$TOPIC" ]; then
  TOPIC=$(ros2 topic list -t 2>/dev/null | grep 'sensor_msgs/msg/PointCloud2' | grep -v fusion | awk '{print $1}' | head -n1)
  if [ -n "$TOPIC" ]; then echo "auto-detected PointCloud2 topic: $TOPIC"; else
    echo "no PointCloud2 topic found -- is the driver running? (pass a topic explicitly as arg 1)"; exit 2; fi
fi

echo "== Seyond driver verification =="
echo "topic=$TOPIC   expected frame_id=$EXP_FRAME"
echo

echo "[1] topic type"
TYPE=$(ros2 topic type "$TOPIC" 2>/dev/null)
[ "$TYPE" = "sensor_msgs/msg/PointCloud2" ] && ok "type = $TYPE" || no "type = '${TYPE:-<none>}' (expected sensor_msgs/msg/PointCloud2)"

echo "[2] publish rate (~5 s sample)"
HZ=$(timeout 6 ros2 topic hz "$TOPIC" 2>/dev/null | grep -m1 'average rate' | awk '{print $3}')
[ -n "${HZ:-}" ] && ok "average rate = ${HZ} Hz (Seyond frames ~10 Hz)" || no "no messages -- check power / IP / cable / firewall (UDP+TCP 8010)"

echo "[3] header.frame_id"
FR=$(timeout 6 ros2 topic echo "$TOPIC" --field header.frame_id --once 2>/dev/null | tr -d '"[:space:]')
[ "$FR" = "$EXP_FRAME" ] && ok "frame_id = $FR" || no "frame_id = '${FR:-<none>}' (expected $EXP_FRAME)"

echo "[4] point count"
W=$(timeout 6 ros2 topic echo "$TOPIC" --field width  --once 2>/dev/null | tr -dc '0-9')
H=$(timeout 6 ros2 topic echo "$TOPIC" --field height --once 2>/dev/null | tr -dc '0-9')
if [ -n "${W:-}" ] && [ -n "${H:-}" ]; then
  N=$((W*H)); [ "$N" -gt 0 ] && ok "points/frame = $N (w=$W h=$H)" || no "0 points (w=$W h=$H) -- lens blocked? min_range?"
else no "could not read width/height"; fi

echo "[5] PointField names (need x y z intensity timestamp scan_id)"
FIELDS=$(timeout 6 ros2 topic echo "$TOPIC" --field fields --once 2>/dev/null | grep -oE 'name:[[:space:]]*[A-Za-z_]+' | awk '{print $2}' | paste -sd, -)
echo "    fields: ${FIELDS:-<none>}"
for f in x y z intensity timestamp scan_id; do
  case ",$FIELDS," in *",$f,"*) ok "has '$f'";; *) no "missing '$f' (ring is named 'scan_id'; needs the default ENABLE_XYZIT build)";; esac
done

echo
echo "== summary: $pass passed, $fail failed =="
[ "$fail" -eq 0 ] && { echo "RESULT: PASS"; exit 0; } || { echo "RESULT: see failures above"; exit 1; }