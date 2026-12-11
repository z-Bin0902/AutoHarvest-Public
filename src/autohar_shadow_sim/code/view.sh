#!/usr/bin/env bash
# Start the shadow-sim viewer (Mac or Jetson). Read-only; needs only python3. Stop with Ctrl+C.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$here/serve_viewer.py" "$@"
