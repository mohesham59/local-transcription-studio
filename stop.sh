#!/usr/bin/env bash
# Stop Local Transcription Studio safely.
#
#   ./stop.sh            ask the running app to quit (a running recording is saved first)
#   ./stop.sh --wait 60  wait up to 60 seconds (default 30) for it to finish
#
# Only the app's own process is signalled, found through its lock file; nothing is
# killed by name, and no recording, transcript or database is ever deleted.
set -Eeuo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"
WAIT_S=30
trap 'printf "stop.sh: line %s failed: %s\n" "$LINENO" "$BASH_COMMAND" >&2' ERR

while [ $# -gt 0 ]; do
    case "$1" in
        --wait) WAIT_S="${2:-}"; shift 2 ;;
        --wait=*) WAIT_S="${1#--wait=}"; shift ;;
        -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $1 (see ./stop.sh --help)" >&2; exit 2 ;;
    esac
done
[[ "$WAIT_S" =~ ^[0-9]+$ ]] || { echo "--wait needs a number of seconds" >&2; exit 2; }
[ -x "$VENV/bin/python" ] || { echo "The app is not installed in $HERE (no .venv), so it cannot be running from here."; exit 0; }

# The lock file names the running app's process. Check that it really is "lts gui" (or
# "python -m local_transcription_studio gui") before signalling it.
LOCKED="$("$VENV/bin/python" - <<'PY'
import os
from local_transcription_studio.instance import read_lock_info
info = read_lock_info()
if info is None:
    print("none")
else:
    pid = int(info.get("pid", 0) or 0)
    try:
        argv = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="replace").split("\0")
    except OSError:
        argv = []
    names = [os.path.basename(a) for a in argv]
    is_app = "gui" in argv and ("lts" in names or "local_transcription_studio" in argv)
    print(f"{'app' if is_app else 'other'} {pid}")
PY
)"
case "$LOCKED" in
    none) echo "Local Transcription Studio is not running."; exit 0 ;;
    "other "*) echo "The lock names process ${LOCKED#other }, but that is not Local Transcription Studio; nothing was stopped." >&2
               exit 1 ;;
esac
PID="${LOCKED#app }"
gone() { ! kill -0 "$PID" 2>/dev/null || [ "$(ps -o stat= -p "$PID" 2>/dev/null | cut -c1)" = "Z" ]; }

echo "Stopping Local Transcription Studio (process $PID); a running recording is saved first…"
kill -TERM "$PID"
for _ in $(seq 1 $((WAIT_S * 4))); do
    gone && { echo "Stopped."; exit 0; }
    sleep 0.25
done
echo "The app is still finishing (for example saving a long recording) after ${WAIT_S}s." >&2
echo "It keeps working on its own; run ./stop.sh again later to check, or ./stop.sh --wait 120." >&2
exit 1
