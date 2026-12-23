#!/usr/bin/env bash
# Kept for compatibility (older menu entries and habits): ./start.sh is the way to start the app.
# All options are passed on, e.g.  ./run.sh --no-browser
set -Eeuo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/start.sh" "$@"
