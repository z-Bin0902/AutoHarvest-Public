#!/usr/bin/env bash
# Short entry point for the full LiDAR + CT020 capture supervisor.
set -Eeuo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
exec bash "${SCRIPT_DIR}/sync_capture/sync_capture.sh" "$@"
