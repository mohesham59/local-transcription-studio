#!/usr/bin/env bash
# Local Transcription Studio installer for Ubuntu 24.04.
#
# Everything is installed inside this folder (.venv) and in your home folder.
# No sudo, no system Python packages, no Docker. Run it again at any time:
# it repairs and updates what is there and never deletes your recordings.
#
#   ./install.sh                  install (asks before downloading a speech model)
#   ./install.sh --model small    also download this speech model (tiny, base, small, medium, large-v3-turbo, large-v3)
#   ./install.sh --model none     do not download a model
#   ./install.sh --no-desktop     do not add the app to the applications menu
set -Eeuo pipefail
trap 'printf "\n  install.sh: line %s failed: %s\n" "$LINENO" "$BASH_COMMAND" >&2' ERR

APP_NAME="Local Transcription Studio"
APP_ID="local-transcription-studio"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"
PYTHON="${PYTHON:-python3}"
MIN_PY_MINOR=11          # Python 3.11 or newer
NEED_INSTALL_MB=1500     # libraries (~650 MB) plus room for pip while installing
NEED_DATA_MB=600         # one 'small' model (~485 MB) plus the first recordings
MODEL=""
DESKTOP=1

if [ -t 1 ]; then B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; N=$'\e[0m'; else B=""; G=""; Y=""; R=""; N=""; fi
step()  { printf '\n%s==> %s%s\n' "$B" "$*" "$N"; }
ok()    { printf '  %s✓%s %s\n' "$G" "$N" "$*"; }
warn()  { printf '  %s!%s %s\n' "$Y" "$N" "$*"; }
fail()  { printf '\n  %s✗ %s%s\n' "$R" "$*" "$N" >&2; exit 1; }
free_mb() { local p="$1"; while [ ! -e "$p" ]; do p="$(dirname "$p")"; done; df -Pm "$p" | awk 'NR==2 {print $4}'; }
# Missing Ubuntu packages: show the command; in a terminal, offer to run it (it asks for your password).
offer_apt() {  # $1 = why, rest = packages
    local why="$1"; shift
    local cmd="sudo apt-get install -y $*"
    if [ -t 0 ] && [ -t 1 ] && command -v apt-get >/dev/null 2>&1; then
        printf '  %s needs the Ubuntu package(s): %s\n' "$why" "$*"
        read -r -p "  Install them now with \"$cmd\"? [y/N] " answer
        case "${answer:-n}" in
            [Yy]*) $cmd && return 0 ;;
        esac
    fi
    fail "$why needs: $*. Install it once with:  $cmd   then run this again."
}

while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL="${2:-}"; [ -n "$MODEL" ] || fail "--model needs a name, e.g. --model small"; shift 2 ;;
        --model=*) MODEL="${1#--model=}"; shift ;;
        --no-desktop) DESKTOP=0; shift ;;
        -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) fail "Unknown option: $1 (see ./install.sh --help)" ;;
    esac
done

if [ "$(id -u)" = "0" ]; then
    fail "Please run the installer as your normal user, without sudo. The app is installed in your home folder."
fi

printf '%s%s installer%s\n' "$B" "$APP_NAME" "$N"
printf 'Folder: %s\n' "$HERE"

# 1. Ubuntu --------------------------------------------------------------------
step "1/10 Checking the operating system"
if [ -r /etc/os-release ]; then
    . /etc/os-release
    if [ "${ID:-}" = "ubuntu" ] && [ "${VERSION_ID:-}" = "24.04" ]; then
        ok "Ubuntu 24.04 ($PRETTY_NAME)"
    elif [ "${ID:-}" = "ubuntu" ] || [[ "${ID_LIKE:-}" == *ubuntu* ]] || [[ "${ID_LIKE:-}" == *debian* ]] || [ "${ID:-}" = "debian" ]; then
        warn "${PRETTY_NAME:-this system} is not Ubuntu 24.04, the tested version. Continuing; it will probably work."
    else
        warn "${PRETTY_NAME:-this system} was not tested. The app needs Linux with PipeWire or PulseAudio. Continuing."
    fi
else
    warn "Could not read /etc/os-release. Continuing."
fi
[ "$(uname -s)" = "Linux" ] || fail "This app runs on Linux only."

# 2. Python --------------------------------------------------------------------
step "2/10 Checking Python"
command -v "$PYTHON" >/dev/null 2>&1 || fail "Python 3 was not found. Install it with:  sudo apt install python3 python3-venv"
PY_VER="$("$PYTHON" -c 'import sys; print("%d.%d.%d" % sys.version_info[:3])')"
"$PYTHON" -c "import sys; sys.exit(0 if sys.version_info >= (3, $MIN_PY_MINOR) else 1)" \
    || fail "Python $PY_VER is too old: 3.$MIN_PY_MINOR or newer is needed (Ubuntu 24.04 has 3.12)."
ok "Python $PY_VER ($(command -v "$PYTHON"))"
if [ ! -x "$VENV/bin/python" ]; then
    "$PYTHON" -c "import venv, ensurepip" 2>/dev/null || offer_apt "Creating the Python environment" python3-venv
    "$PYTHON" -c "import venv, ensurepip" 2>/dev/null || fail "Python's 'venv' module is still missing."
    ok "venv module available"
fi

# 3. Disk space ----------------------------------------------------------------
step "3/10 Checking free disk space"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
FREE_HERE="$(free_mb "$HERE")"
FREE_DATA="$(free_mb "$DATA_HOME")"
if [ -d "$VENV/lib" ]; then NEED_HERE=300; else NEED_HERE=$NEED_INSTALL_MB; fi
[ "$FREE_HERE" -ge "$NEED_HERE" ] || fail "Only $FREE_HERE MB free in $HERE; the libraries need about $NEED_HERE MB. Free some space and try again."
ok "$FREE_HERE MB free for the libraries (needs about $NEED_HERE MB)"
if [ "$FREE_DATA" -lt "$NEED_DATA_MB" ]; then
    warn "Only $FREE_DATA MB free in $DATA_HOME for models and recordings. A model needs 75-3100 MB and one hour of audio about 115 MB."
else
    ok "$FREE_DATA MB free for models and recordings (one hour of audio takes about 115 MB)"
fi

# 4. FFmpeg --------------------------------------------------------------------
step "4/10 Checking FFmpeg"
if command -v ffmpeg >/dev/null 2>&1; then
    ok "system FFmpeg found ($(ffmpeg -version 2>/dev/null | head -n1 | cut -d' ' -f1-3)); not required"
else
    ok "no system FFmpeg, which is fine: the app uses the FFmpeg libraries built into PyAV (installed in step 7)"
fi

# 5. Audio server --------------------------------------------------------------
step "5/10 Checking the audio system (PipeWire / PulseAudio)"
AUDIO=""
if command -v pw-record >/dev/null 2>&1 && command -v pw-dump >/dev/null 2>&1; then
    if timeout 5 pw-dump >/dev/null 2>&1; then
        AUDIO="pipewire"; ok "PipeWire is running ($(pw-record --version 2>/dev/null | grep -o 'libpipewire [0-9.]*' | head -n1))"
    else
        warn "PipeWire tools are installed but no PipeWire server answered."
    fi
fi
if [ -z "$AUDIO" ] && command -v parec >/dev/null 2>&1 && command -v pactl >/dev/null 2>&1; then
    if timeout 5 pactl info >/dev/null 2>&1; then
        AUDIO="pulse"; ok "PulseAudio-compatible server running ($(pactl info 2>/dev/null | sed -n 's/^Server Name: //p'))"
    fi
fi
if [ -z "$AUDIO" ]; then
    if ! command -v pw-record >/dev/null 2>&1 && ! command -v parec >/dev/null 2>&1; then
        offer_apt "Recording system audio" pipewire-bin
    fi
    warn "No audio server answered. This happens over SSH or before you log in to the desktop."
    warn "Installation continues; recording works once you run the app from your desktop session."
fi

# 6. Virtual environment -------------------------------------------------------
step "6/10 Creating the Python environment (.venv)"
if [ -x "$VENV/bin/python" ] && "$VENV/bin/python" -c "import sys; sys.exit(0 if sys.version_info >= (3, $MIN_PY_MINOR) else 1)" 2>/dev/null; then
    ok "using the existing environment $VENV"
else
    if [ -e "$VENV" ]; then
        warn "the existing .venv is broken or too old; making a new one"
        mv "$VENV" "$VENV.broken-$(date +%Y%m%d%H%M%S)"
    fi
    "$PYTHON" -m venv "$VENV"
    ok "created $VENV"
fi
PIP=("$VENV/bin/python" -m pip --disable-pip-version-check)

# 7. Dependencies --------------------------------------------------------------
step "7/10 Installing the libraries (about 650 MB the first time; needs internet)"
# (pip's own failure status is kept: pipefail; only its "already satisfied" lines are hidden)
if "${PIP[@]}" install -r "$HERE/requirements.txt" | { grep -v '^Requirement already satisfied' || true; }; then
    ok "libraries installed"
else
    fail "Installing the libraries failed (see the messages above). Check your internet connection and run ./install.sh again."
fi
"${PIP[@]}" install --quiet --no-deps -e "$HERE" \
    || fail "Installing the app itself failed (see the messages above)."
ok "app installed in the environment (command: $VENV/bin/lts)"
LTS="$VENV/bin/lts"
# start.sh compares this to decide whether the libraries must be installed again
cat "$HERE/requirements.txt" "$HERE/pyproject.toml" | sha256sum | cut -d' ' -f1 > "$VENV/.lts-installed"

# 8 + 9. Database and folders --------------------------------------------------
step "8-9/10 Creating the app folders and the database"
"$LTS" setup || fail "Could not create the app's folders or database (see the message above)."
ok "settings: ${XDG_CONFIG_HOME:-$HOME/.config}/$APP_ID"
ok "data (database, recordings, models): $DATA_HOME/$APP_ID"

# Desktop launcher (optional) --------------------------------------------------
if [ "$DESKTOP" = "1" ]; then
    APPS="$DATA_HOME/applications"
    ICONS="$DATA_HOME/icons/hicolor/scalable/apps"
    mkdir -p "$APPS" "$ICONS"
    cp "$HERE/assets/$APP_ID.svg" "$ICONS/$APP_ID.svg"
    # quote the path for the Exec key (desktop entry spec): \ " ` $ are escaped inside double quotes
    EXEC_PATH="$(printf '%s' "$HERE/start.sh" | sed -e 's/[\\"`$]/\\\\&/g')"
    cat > "$APPS/$APP_ID.desktop" <<EOF
[Desktop Entry]
Type=Application
Version=1.5
Name=$APP_NAME
GenericName=Offline transcription
Comment=Record what your computer plays and transcribe it offline (Arabic and English)
Exec="$EXEC_PATH" --launcher
Icon=$APP_ID
Terminal=false
Categories=AudioVideo;Audio;Recorder;
Keywords=transcription;speech;whisper;arabic;subtitles;lecture;
StartupNotify=false
EOF
    if command -v desktop-file-validate >/dev/null 2>&1; then
        desktop-file-validate "$APPS/$APP_ID.desktop" || warn "the menu entry has warnings (shown above)"
    fi
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database -q "$APPS" 2>/dev/null || true
    command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -q -t "$DATA_HOME/icons/hicolor" 2>/dev/null || true
    ok "added \"$APP_NAME\" to the applications menu"
fi

# Speech model (only with your consent) ----------------------------------------
HAVE_MODELS="$("$VENV/bin/python" -c 'from local_transcription_studio.transcription.models import ModelManager; print(" ".join(ModelManager().downloaded()))')"
if [ -z "$MODEL" ] && [ -z "$HAVE_MODELS" ]; then
    if [ -t 0 ]; then
        printf '\nNo speech model is downloaded yet. The recommended model is "small" (about 485 MB,\n'
        printf 'good for Arabic and English on most computers). It is downloaded once; after that\n'
        printf 'everything works offline.\n'
        read -r -p "Download the \"small\" model now? [Y/n] " answer
        case "${answer:-y}" in [Yy]*) MODEL="small" ;; *) MODEL="none" ;; esac
    else
        MODEL="none"
    fi
fi
if [ -n "$MODEL" ] && [ "$MODEL" != "none" ]; then
    step "Downloading the speech model \"$MODEL\" (needs internet, once)"
    "$LTS" models download "$MODEL" || fail "The model download failed. Check your internet connection and run:  $LTS models download $MODEL"
fi

# 10. Verify -------------------------------------------------------------------
step "10/10 Verifying the installation"
if "$LTS" check --no-port; then
    :
else
    fail "Some checks failed (marked FAIL above). Fix them and run ./install.sh again."
fi

printf '\n%sInstallation complete.%s\n\n' "$G$B" "$N"
printf 'Start the app with:\n    %s/start.sh\n' "$HERE"
[ "$DESKTOP" = "1" ] && printf 'or open "%s" from the applications menu.\n' "$APP_NAME"
if [ -z "$HAVE_MODELS" ] && { [ -z "$MODEL" ] || [ "$MODEL" = "none" ]; }; then
    printf '\nBefore your first recording, download a speech model once (needs internet):\n    %s models download small\n' "$LTS"
fi
