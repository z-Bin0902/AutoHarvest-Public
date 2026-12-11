#!/usr/bin/env bash
# Full shadow-mode simulation from the original recording; read-only inputs, no ROS/vehicle outputs.
# Output: --output <dir> (default convention: $AUTOHAR_SHADOW_ROOT/results/full_<UTC>).
set -eo pipefail
source "$(dirname -- "$(readlink -f "${BASH_SOURCE[0]}")")/environment.sh"
cd "$SIM_ROOT"
exec nice -n 10 "$SIM_PY" -B code/run_full.py "$@"
