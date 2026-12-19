#!/usr/bin/env bash
# AirDrive for Linux launcher (X11/Xorg desktop).
# Loads API keys from ~/.config/airdrive/env (never logs them), then starts the
# desktop app windowless. Local services (on-device speech model + OpenCode Go
# proxy) are started by the app itself when needed.
set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$HOME/.local/bin:$HOME/.local/share/airdrive/node/bin:$PATH"

ENV_FILE="$HOME/.config/airdrive/env"
if [ -r "$ENV_FILE" ]; then
  set -a
  # shellcheck disable=SC1090
  . "$ENV_FILE"
  set +a
fi

export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1

PY="$REPO/.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "AirDrive: Python venv missing at $PY (run ./install.sh)" >&2
  exit 1
fi

mkdir -p "$HOME/.airdrive"
if [ "${AIRDRIVE_FOREGROUND:-0}" = "1" ]; then
  exec "$PY" -m airdrive.app "$@"
fi

# Detach from the launching terminal / desktop runner and keep stderr in a log.
nohup "$PY" -m airdrive.app "$@" >>"$HOME/.airdrive/launch.log" 2>&1 </dev/null &
disown 2>/dev/null || true
