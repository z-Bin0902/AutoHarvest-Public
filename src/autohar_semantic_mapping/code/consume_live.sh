#!/usr/bin/env bash
set -eo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$TASK_ROOT/code/environment.sh"
exec "$TASK_ROOT/runtime/bin/python" -B "$TASK_ROOT/code/start_live.py" "$@"
