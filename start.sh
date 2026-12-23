#!/usr/bin/env bash
# Start Local Transcription Studio: one command that checks everything and starts the app.
#
#   ./start.sh                 check, install what is missing (first time), start, open the browser
#   ./start.sh --no-browser    start without opening a browser tab
#   ./start.sh --port 7870     use another local port (or set LTS_PORT in .env)
#   ./start.sh --check         only run the checks, do not start the app
#
# The first start installs the Python libraries into .venv (about 650 MB, needs internet);
# later starts reuse them and work offline. Speech models are never downloaded without asking.
# Stop the app with Ctrl+C here, the Quit button in the app, or ./stop.sh.
# A running recording is saved first in every case.
set -Eeuo pipefail

APP_NAME="Local Transcription Studio"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}/local-transcription-studio"
LOG="$DATA/logs/start.log"
LAUNCHER=0      # started from the applications menu: no terminal to print to
NO_BROWSER=""
PORT_ARG=""
CHECK_ONLY=0

# ------------------------------------------------------------------ output and logging
if [ -t 1 ]; then B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; N=$'\e[0m'; else B=""; G=""; Y=""; R=""; N=""; fi
log() { mkdir -p "$(dirname "$LOG")" 2>/dev/null && printf '%s %s\n' "$(date '+%F %T')" "$*" >>"$LOG" 2>/dev/null || true; }
step() { printf '%s==>%s %s\n' "$B" "$N" "$*"; log "$*"; }
ok()   { printf '  %s✓%s %s\n' "$G" "$N" "$*"; log "ok: $*"; }
warn() { printf '  %s!%s %s\n' "$Y" "$N" "$*"; log "warning: $*"; }
fail() {  # $1 = what is wrong and how to fix it
    printf '\n  %s✗ %s%s\n\n' "$R" "$1" "$N" >&2
    log "error: $1"
    if [ "$LAUNCHER" = "1" ]; then
        if command -v zenity >/dev/null 2>&1; then
            zenity --error --no-wrap --title="$APP_NAME" --text="$1" 2>/dev/null || true
        elif command -v notify-send >/dev/null 2>&1; then
            notify-send -a "$APP_NAME" "$APP_NAME cannot start" "$1" || true
        fi
    fi
    printf '  (details are logged in %s)\n' "$LOG" >&2
    exit 1
}
# An unexpected failing command is never ignored: say where, log it, stop.
on_err() {
    local rc=$? line=$1 cmd=$2
    log "error: line $line: \"$cmd\" failed with exit code $rc"
    printf '\n  %s✗ start.sh stopped: line %s failed (%s), exit code %s. See %s%s\n' "$R" "$line" "$cmd" "$rc" "$LOG" "$N" >&2
}
trap 'on_err "$LINENO" "$BASH_COMMAND"' ERR
# Run a command whose failure is expected and handled here: output in $OUT, status in $RC.
capture() {
    trap - ERR
    set +e
    OUT="$("$@" 2>&1)"
    RC=$?
    set -e
    trap 'on_err "$LINENO" "$BASH_COMMAND"' ERR
}

while [ $# -gt 0 ]; do
    case "$1" in
        --launcher) LAUNCHER=1; shift ;;
        --no-browser) NO_BROWSER=1; shift ;;
        --port) [ $# -ge 2 ] || fail "--port needs a number, e.g. --port 7870"; PORT_ARG="$2"; shift 2 ;;
        --port=*) PORT_ARG="${1#--port=}"; shift ;;
        --check) CHECK_ONLY=1; shift ;;
        -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) fail "Unknown option: $1 (see ./start.sh --help)" ;;
    esac
done

if [ "$LAUNCHER" = "1" ]; then  # no terminal: keep all output in the log, show problems as a desktop message
    mkdir -p "$DATA/logs"
    exec >>"$DATA/logs/run.log" 2>&1
    printf '\n--- %s: started from the applications menu\n' "$(date '+%F %T')"
fi
log "start.sh $* (folder $HERE)"

# ------------------------------------------------------------------ 1. environment
step "Checking the environment"
[ "$(uname -s)" = "Linux" ] || fail "This app runs on Linux only (found $(uname -s))."
[ "$(id -u)" != "0" ] || fail "Please run ./start.sh as your normal user, without sudo: the app and its data live in your home folder."
[ -f "$HERE/pyproject.toml" ] && [ -d "$HERE/src/local_transcription_studio" ] && [ -f "$HERE/requirements.txt" ] \
    || fail "$HERE does not look like the Local Transcription Studio folder (pyproject.toml, requirements.txt or src/ is missing)."
if [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091
    OS_NAME="$(. /etc/os-release && printf '%s' "${PRETTY_NAME:-Linux}")"
    OS_ID="$(. /etc/os-release && printf '%s %s' "${ID:-}" "${VERSION_ID:-}")"
    if [ "$OS_ID" = "ubuntu 24.04" ]; then ok "$OS_NAME"; else warn "$OS_NAME: not the tested Ubuntu 24.04; continuing"; fi
fi
command -v python3 >/dev/null 2>&1 || fail "Python 3 is not installed. Install it with:  sudo apt install python3 python3-venv"
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
    || fail "Python $(python3 -c 'import platform; print(platform.python_version())') is too old: 3.11 or newer is needed (Ubuntu 24.04 has 3.12)."
ok "Python $(python3 -c 'import platform; print(platform.python_version())')"
if command -v pw-record >/dev/null 2>&1; then
    ok "audio recording tool: pw-record (PipeWire)"
elif command -v parec >/dev/null 2>&1; then
    ok "audio recording tool: parec (PulseAudio)"
else
    warn "no audio recording tool (pw-record or parec). Recording needs:  sudo apt install pipewire-bin"
fi

# ------------------------------------------------------------------ 2. Python environment
# Installed = .venv has the app, and the libraries match requirements.txt + pyproject.toml.
want_stamp="$(cat "$HERE/requirements.txt" "$HERE/pyproject.toml" | sha256sum | cut -d' ' -f1)"
have_stamp="$(cat "$VENV/.lts-installed" 2>/dev/null || true)"
needs_install=""
if [ ! -x "$VENV/bin/python" ] || [ ! -x "$VENV/bin/lts" ]; then
    needs_install="the Python environment (.venv) is not set up yet"
elif ! "$VENV/bin/python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
    needs_install="the Python environment (.venv) is broken or too old"
elif [ "$want_stamp" != "$have_stamp" ]; then
    needs_install="the required libraries changed since the last installation"
elif ! "$VENV/bin/python" -c 'import local_transcription_studio, faster_whisper, ctranslate2, av, gradio' 2>/dev/null; then
    needs_install="some libraries are missing from .venv"
fi
if [ -n "$needs_install" ]; then
    step "Installing: $needs_install"
    [ "$LAUNCHER" = "1" ] && fail "The app must be installed first. Open a terminal in $HERE and run:  ./start.sh"
    printf '  This runs ./install.sh once (about 650 MB the first time, needs internet).\n'
    printf '  Nothing is installed outside this folder without asking; no speech model is downloaded without asking.\n\n'
    log "running install.sh: $needs_install"
    if ! "$HERE/install.sh" --model none; then
        fail "The installation did not finish (see the messages above). Fix the problem shown and run ./start.sh again."
    fi
    step "Installation done; starting"
else
    ok "Python environment: $VENV (libraries up to date)"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"   # only for this script and the app it starts; nothing is installed globally

# Settings from .env: only the app's own LTS_* variables are read, nothing is executed
if [ -f "$HERE/.env" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%$'\r'}"
        [[ "$line" =~ ^[[:space:]]*(LTS_PORT|LTS_OPEN_BROWSER|LTS_MODELS_DIR|LTS_AUDIO_BACKEND)[[:space:]]*=[[:space:]]*(.*)$ ]] || continue
        key="${BASH_REMATCH[1]}"; value="${BASH_REMATCH[2]}"
        value="${value%%[[:space:]]#*}"                       # drop a trailing comment
        value="${value%"${value##*[![:space:]]}"}"            # and trailing spaces
        value="${value#\"}"; value="${value%\"}"; value="${value#\'}"; value="${value%\'}"
        [ -n "${!key:-}" ] || export "$key=$value"            # a variable set in the shell wins
    done < "$HERE/.env"
fi
[ -n "$PORT_ARG" ] && export LTS_PORT="$PORT_ARG"
PORT="${LTS_PORT:-7860}"
[[ "$PORT" =~ ^[0-9]+$ ]] && [ "$PORT" -ge 1024 ] && [ "$PORT" -le 65535 ] \
    || fail "The port '$PORT' is not valid: use a number from 1024 to 65535 (--port or LTS_PORT in .env)."
[ "${LTS_OPEN_BROWSER:-1}" = "0" ] && NO_BROWSER=1
URL="http://127.0.0.1:$PORT"

# ------------------------------------------------------------------ 3. already running?
RUNNING_URL="$(python - <<'EOF'
from local_transcription_studio.instance import read_lock_info
info = read_lock_info()
print("" if info is None else (info.get("url") or "unknown address") + " (process " + str(info.get("pid", "?")) + ")")
EOF
)"
if [ -n "$RUNNING_URL" ]; then
    ok "$APP_NAME is already running at $RUNNING_URL: not starting a second copy"
    if [ "$CHECK_ONLY" = "0" ] && [ -z "$NO_BROWSER" ]; then
        xdg-open "${RUNNING_URL%% *}" >/dev/null 2>&1 || true
    fi
    printf '  Stop it with:  ./stop.sh\n'
    exit 0
fi

# ------------------------------------------------------------------ 4. folders and database
step "Preparing folders and the database"
capture lts setup
SETUP_OUTPUT="$OUT"
[ "$RC" -eq 0 ] || fail "Could not create the app's folders or database: $SETUP_OUTPUT"
if [ -n "$SETUP_OUTPUT" ]; then
    while IFS= read -r line; do ok "${line#"${line%%[![:space:]]*}"}"; done <<<"$SETUP_OUTPUT"
else
    ok "folders, settings and database are in place (nothing changed)"
fi

# ------------------------------------------------------------------ 5. audio, models, Ollama, disk, port
step "Checking audio, speech models, local AI, disk space and the port"
capture lts check --port "$PORT"
CHECK_OUTPUT="$OUT"
CHECK_RC="$RC"
log "lts check (exit $CHECK_RC):"$'\n'"$CHECK_OUTPUT"
critical=0
audio_problem=0
while IFS= read -r line; do
    case "$line" in
        "[  OK  ] "*) ok "${line#\[  OK  \] }" ;;
        "[ WARN ] "*) warn "${line#\[ WARN \] }" ;;
        "[ FAIL ] Audio server:"*|"[ FAIL ] System audio:"*)
            # Without audio the app still opens, edits and exports transcripts: say so, start anyway.
            audio_problem=1
            warn "${line#\[ FAIL \] }"
            warn "Recording is not possible until this is fixed (see README → Troubleshooting). The app still starts: you can open, edit and export transcripts."
            ;;
        "[ FAIL ] "*) printf '  %s✗%s %s\n' "$R" "$N" "${line#\[ FAIL \] }"; critical=$((critical + 1)) ;;
    esac
done <<<"$CHECK_OUTPUT"
if [ "$CHECK_RC" -ne 0 ] && [ "$critical" -eq 0 ] && [ "$audio_problem" -eq 0 ]; then
    fail "The health check itself failed: $CHECK_OUTPUT"
fi
[ "$critical" -eq 0 ] || fail "$critical problem(s) above must be fixed before the app can start."

if [ "$CHECK_ONLY" = "1" ]; then
    printf '\n%sAll required checks passed.%s Start the app with:  ./start.sh\n' "$G" "$N"
    exit 0
fi

# ------------------------------------------------------------------ 6. start
printf '\n  %s%s%s\n' "$B" "$APP_NAME" "$N"
printf '  Open in your browser:  %s%s%s\n' "$B" "$URL" "$N"
printf '  (only this computer can open this address)\n'
printf '  Stop: Ctrl+C here, the Quit button in the app, or ./stop.sh from another terminal.\n\n'
log "starting the app at $URL"
trap - ERR
# exec: the app itself receives Ctrl+C, SIGTERM and logout (SIGHUP). It saves a running recording,
# stops its recorder processes and releases its lock before it exits; no shell is left behind.
exec lts gui --port "$PORT" ${NO_BROWSER:+--no-browser}
