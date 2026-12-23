#!/usr/bin/env bash
# Remove Local Transcription Studio.
#
#   ./uninstall.sh
#
# Always removed: the Python environment (.venv) and the applications-menu entry.
# Your recordings, transcripts, database, settings and speech models are only
# deleted if you answer "yes" to each question; the default keeps them.
# Exported TXT files (e.g. in ~/Documents/Transcripts) are never touched, and
# neither is this source folder (delete it yourself afterwards if you like).
set -euo pipefail

APP_NAME="Local Transcription Studio"
APP_ID="local-transcription-studio"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="$HERE/.venv"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
CONFIG="${XDG_CONFIG_HOME:-$HOME/.config}/$APP_ID"
DATA="$DATA_HOME/$APP_ID"

case "${1:-}" in -h|--help) sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;; esac
[ $# -eq 0 ] || { echo "Unknown option: $1 (see ./uninstall.sh --help)" >&2; exit 2; }

size() { du -sh "$1" 2>/dev/null | cut -f1; }
ask() {  # $1 = question; default is NO; without a terminal the answer is always no
    local answer
    [ -t 0 ] || { echo "$1 [y/N] n (no terminal: kept)"; return 1; }
    read -r -p "$1 [y/N] " answer
    [[ "$answer" =~ ^([Yy]|[Yy][Ee][Ss])$ ]]
}

echo "Uninstalling $APP_NAME"

# Locations as the app sees them (custom recordings or models folders included)
if [ -z "${LTS_MODELS_DIR:-}" ] && [ -f "$HERE/.env" ]; then  # same rule as run.sh: only this key is read
    line="$(grep -E '^[[:space:]]*LTS_MODELS_DIR[[:space:]]*=' "$HERE/.env" | tail -n1 || true)"
    if [ -n "$line" ]; then
        value="${line#*=}"; value="${value%%[[:space:]]#*}"; value="${value%"${value##*[![:space:]]}"}"
        value="${value#"${value%%[![:space:]]*}"}"
        value="${value#\"}"; value="${value%\"}"; value="${value#\'}"; value="${value%\'}"
        [ -n "$value" ] && export LTS_MODELS_DIR="$value"
    fi
fi
MODELS="${LTS_MODELS_DIR:-$DATA/models}"
SESSIONS="$DATA/sessions"
if [ -x "$VENV/bin/python" ]; then
    # stop if the app is running: deleting files under a running recording would lose it
    if RUNNING="$("$VENV/bin/python" -c '
from local_transcription_studio.instance import read_lock_info
i = read_lock_info()
print(i.get("url", "yes") if i is not None else "")' 2>/dev/null)" && [ -n "$RUNNING" ]; then
        echo "The app is running ($RUNNING). Quit it first (Quit button in the app), then run ./uninstall.sh again." >&2
        exit 1
    fi
    PATHS="$("$VENV/bin/python" -c '
from local_transcription_studio.app.app_settings import load_app_settings
from local_transcription_studio.paths import models_dir
print(models_dir()); print(load_app_settings().sessions_dir)' 2>/dev/null)" && {
        MODELS="$(sed -n 1p <<<"$PATHS")"; SESSIONS="$(sed -n 2p <<<"$PATHS")"; }
fi

# 1. Program files: always
if [ -d "$VENV" ]; then
    rm -rf "$VENV"
    echo "  removed the Python environment $VENV"
fi
for f in "$DATA_HOME/applications/$APP_ID.desktop" "$DATA_HOME/icons/hicolor/scalable/apps/$APP_ID.svg"; do
    if [ -e "$f" ]; then rm -f "$f"; echo "  removed $f"; fi
done
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database -q "$DATA_HOME/applications" 2>/dev/null || true
rm -rf "${XDG_RUNTIME_DIR:-/nonexistent}/$APP_ID" 2>/dev/null || true   # temporary download copies

# 2. Your data: only when you say yes
echo
if [ -d "$MODELS" ] && [ -n "$(ls -A "$MODELS" 2>/dev/null)" ]; then
    if ask "Delete the downloaded speech models ($(size "$MODELS") in $MODELS)? They can be downloaded again later."; then
        rm -rf "$MODELS"; echo "  deleted $MODELS"
    else
        echo "  kept $MODELS"
    fi
fi
if [ -d "$SESSIONS" ] && [ -n "$(ls -A "$SESSIONS" 2>/dev/null)" ]; then
    COUNT="$(find "$SESSIONS" -mindepth 1 -maxdepth 1 -type d | wc -l)"
    echo "Your recordings and transcripts: $COUNT session folder(s), $(size "$SESSIONS"), in $SESSIONS"
    if ask "Delete ALL of them permanently? This cannot be undone."; then
        if ask "Are you sure? Type y to delete $COUNT recording(s) and transcript(s) for good."; then
            rm -rf "$SESSIONS"; echo "  deleted $SESSIONS"
        else
            echo "  kept $SESSIONS"
        fi
    else
        echo "  kept $SESSIONS"
    fi
fi
if [ -d "$DATA" ] || [ -d "$CONFIG" ]; then
    if ask "Delete the history database, logs and settings ($DATA, $CONFIG)?"; then
        # the sessions folder inside $DATA is only removed if you deleted it above
        if [ -d "$SESSIONS" ] && [[ "$SESSIONS" == "$DATA"/* ]]; then
            find "$DATA" -mindepth 1 -maxdepth 1 ! -path "$SESSIONS" ! -path "$MODELS" -exec rm -rf {} +
            echo "  deleted the database, logs and settings (your recordings in $SESSIONS were kept)"
        elif [ -d "$MODELS" ] && [[ "$MODELS" == "$DATA"/* ]]; then
            find "$DATA" -mindepth 1 -maxdepth 1 ! -path "$MODELS" -exec rm -rf {} +
            echo "  deleted the database, logs and settings (the models were kept)"
        else
            rm -rf "$DATA"; echo "  deleted $DATA"
        fi
        rm -rf "$CONFIG"; echo "  deleted $CONFIG"
    else
        echo "  kept $DATA and $CONFIG"
    fi
fi

echo
echo "$APP_NAME is uninstalled."
echo "The source folder $HERE is still here; delete it yourself if you no longer need it."
echo "To install again: ./install.sh"
