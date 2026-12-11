#!/usr/bin/env bash
# J501 native CAN0 for the C8 bus: classic CAN at 250000 bit/s, the one setting shared by the CAN capture
# (start_board_can0) and the C8 ros2_control hardware. An interface that is already UP with exactly these
# settings is left untouched: a down/up here would cut a running C8 controller or CAN recorder.
set -euo pipefail

BITRATE=250000
SYSFS="${AUTOHAR_CAN0_SYSFS:-/sys/class/net/can0}"   # overridable for tests only

usage() {
  cat <<'EOF'
Usage: ros2 run pkg_can_transceiver_cpp configure_board_can0 [--check] [--non-interactive] [--diagnostics]

Bring J501 native CAN0 up as classic CAN at 250000 bit/s (fd/loopback/listen-only off). Does nothing when
can0 is already configured that way. Only the interface configuration uses sudo (asks for the password
in an interactive terminal; --non-interactive uses sudo -n). --check only reports: exit 0 ready, 1 not.
--diagnostics also requires error reporting. Automatic restart must be disabled.
All reconfiguration refuses reset while any CAN0/all-interface receiver exists.
No GPIO or termination resistor is changed.
EOF
}

check_only=0
require_diagnostics=0
sudo_args=()
for arg in "$@"; do
  case "$arg" in
    --check) check_only=1 ;;
    --diagnostics) require_diagnostics=1 ;;
    --non-interactive) sudo_args=(-n) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
  esac
done

if [[ ! -e "$SYSFS/device" ]]; then
  echo "Native CAN0 was not found at $SYSFS." >&2
  exit 1
fi
device_path="$(readlink -f "$SYSFS/device")"
driver_path="$(readlink -f "$SYSFS/device/driver")"
if [[ "${device_path##*/}" != "c310000.mttcan" || "${driver_path##*/}" != "mttcan" ]]; then
  echo "Refusing to configure can0: expected native c310000.mttcan with mttcan driver." >&2
  echo "Found device=$device_path driver=$driver_path" >&2
  exit 1
fi

ready() {
  # same rule as scripts/sync_capture/optional_can_capture.py interface_ready()
  ip -details -json link show dev can0 2>/dev/null | python3 -c '
import json, sys
try:
    links = json.load(sys.stdin)
except ValueError:
    sys.exit(1)
if len(links) != 1:
    sys.exit(1)
link = links[0]
info = link.get("linkinfo", {})
data = info.get("info_data", {})
modes = str(data.get("ctrlmode", [])).lower()
ok = (link.get("ifname") == "can0" and "UP" in link.get("flags", []) and link.get("mtu") == 16
      and info.get("info_kind") == "can" and data.get("bittiming", {}).get("bitrate") == int(sys.argv[1])
      and data.get("state") in {"ERROR-ACTIVE", "ERROR-WARNING", "ERROR-PASSIVE"}
      and data.get("restart_ms", 0) == 0
      and not any(m in modes for m in ("loopback", "listen-only", "fd", "one-shot", "presume-ack"))
      and (sys.argv[2] != "1" or "berr-reporting" in modes))
sys.exit(0 if ok else 1)
' "$BITRATE" "$require_diagnostics"
}

if ready; then
  echo "CAN0 ready: classic CAN, ${BITRATE} bit/s, UP (left unchanged)."
  exit 0
fi
if [[ "$check_only" -eq 1 ]]; then
  echo "CAN0 is not up as classic CAN at ${BITRATE} bit/s." >&2
  exit 1
fi

python3 - "${AUTOHAR_CAN0_PROC:-/proc/net/can}" <<'PY'
import sys
from pathlib import Path
for path in Path(sys.argv[1]).glob("rcvlist_*"):
    if any(line.split() and line.split()[0] in {"can0", "any"}
           for line in path.read_text().splitlines()):
        raise SystemExit("CAN0 has an active receiver/control process; stop it before CAN reconfiguration.")
PY

run=(sudo "${sudo_args[@]}")
[[ "$EUID" -eq 0 ]] && run=()
echo "Configuring native CAN0: classic CAN, ${BITRATE} bit/s; termination unchanged."
"${run[@]}" ip link set dev can0 down
"${run[@]}" ip link set dev can0 type can bitrate "$BITRATE" fd off loopback off listen-only off one-shot off presume-ack off berr-reporting on restart-ms 0
"${run[@]}" ip link set dev can0 up
if ! ready; then
  echo "CAN0 did not come up as classic CAN at ${BITRATE} bit/s." >&2
  ip -details link show dev can0 >&2 || true
  exit 1
fi
echo "CAN0 ready: classic CAN, ${BITRATE} bit/s, UP."
