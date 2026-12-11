#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: ros2 run pkg_can_transceiver_cpp start_board_can0 [--non-interactive]

Configure J501 native CAN0 for classic CAN at 250000 bit/s, then start
can_transceiver_node through its existing ROS 2 launch file.
Only can0 is configured. No GPIO or termination resistor is changed.
The terminal may request your sudo password for the network configuration.
Source the ROS 2 Humble and workspace setup files before running.
--non-interactive uses sudo -n for the capture supervisor.
EOF
}

sudo_args=()
if [[ $# -gt 0 ]]; then
  if [[ $# -eq 1 && ( "$1" == "--help" || "$1" == "-h" ) ]]; then
    usage
    exit 0
  elif [[ $# -eq 1 && "$1" == "--non-interactive" ]]; then
    sudo_args=(-n)
  else
    usage >&2
    exit 2
  fi
fi

if [[ "$EUID" -eq 0 ]]; then
  echo "Run this entry as a normal user; only interface configuration uses sudo." >&2
  exit 1
fi

for tool in ip ros2 readlink sudo; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Required command is unavailable: $tool" >&2
    exit 1
  fi
done
if ! ros2 pkg prefix pkg_can_transceiver_cpp >/dev/null; then
  echo "Source the workspace install/setup.bash before starting CAN0." >&2
  exit 1
fi

# one CAN0 setting for the capture and the C8 controller; already configured -> left unchanged
here="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
configure="$here/configure_board_can0"
[[ -x "$configure" ]] || configure="$here/configure_board_can0.sh"
"$configure" "$@"
ip -details link show dev can0

exec ros2 launch pkg_can_transceiver_cpp can_transceiver.launch.py interface:=can0
