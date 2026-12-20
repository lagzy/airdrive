#!/usr/bin/env bash
# AirDrive installer for Linux (X11/Xorg desktop, x86_64 or arm64).
#
# Sets up system libraries (Tesseract OCR, PortAudio, AT-SPI, X11/xcb), uv and
# Python 3.12, Node.js 22.19+, the Python app venv, the Pi sidecar runtime,
# local speech/model-proxy services, a local speech model, configuration,
# an optional API key in ~/.config/airdrive/env (mode 600), and a desktop
# launcher. Safe to re-run; existing config and env secrets are preserved.
#
# Usage:
#   ./install.sh [--stt parakeet|cohere|gigaam|mimo] [--skip-models]
#                [--skip-node] [--skip-shortcut] [--no-prompt] [--force]
#                [--launch] [--help]
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODE_VERSION="22.19.0"
NODE_ARCH=""
STT_ENGINE="${AIRDRIVE_STT:-parakeet}"
SKIP_MODELS=0
SKIP_NODE=0
SKIP_SHORTCUT=0
NO_PROMPT=0
FORCE=0
LAUNCH=0

usage() {
  sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --stt) STT_ENGINE="${2:?--stt needs an engine}"; shift 2 ;;
    --stt=*) STT_ENGINE="${1#*=}"; shift ;;
    --skip-models) SKIP_MODELS=1; shift ;;
    --skip-node) SKIP_NODE=1; shift ;;
    --skip-shortcut) SKIP_SHORTCUT=1; shift ;;
    --no-prompt) NO_PROMPT=1; shift ;;
    --force) FORCE=1; shift ;;
    --launch) LAUNCH=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

STT_ENGINE="$(printf '%s' "$STT_ENGINE" | tr '[:upper:]' '[:lower:]')"
case "$STT_ENGINE" in
  cohere|parakeet|gigaam|mimo) ;;
  *) echo "Unsupported STT engine '$STT_ENGINE'. Choose cohere, parakeet, gigaam, or mimo." >&2; exit 2 ;;
esac

export PATH="$HOME/.local/bin:$PATH"

step() { printf '\n==> %s\n' "$*"; }
warn() { printf 'Warning: %s\n' "$*" >&2; }
fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }
as_root() {
  if [ "$(id -u)" -eq 0 ]; then "$@"
  elif have sudo; then sudo "$@"
  else return 1; fi
}

disk_probe() {
  local probe="$1"
  while [ ! -e "$probe" ] && [ "$probe" != "/" ]; do
    probe="$(dirname "$probe")"
  done
  printf '%s\n' "$probe"
}

free_mb() {
  df -Pm "$(disk_probe "$1")" 2>/dev/null | awk 'NR==2 {print $4}'
}

disk_device() {
  df -Pm "$(disk_probe "$1")" 2>/dev/null | awk 'NR==2 {print $1}'
}

preflight_disk() {
  [ "${AIRDRIVE_SKIP_DISK_CHECK:-0}" = "1" ] && return 0
  local path="$1" need="$2" label="$3" free
  free="$(free_mb "$path" || true)"
  case "$free" in
    ''|*[!0-9]*) warn "Could not determine free disk space for $path."; return 0 ;;
  esac
  if [ "$free" -lt "$need" ]; then
    fail "Not enough free disk space for $label at $path (${free} MB free, ${need} MB required). Free up space and re-run ./install.sh."
  fi
  echo "Disk space OK for $label: ${free} MB free at $path"
}

model_present() {
  local models_dir="$1" target="$2"
  [ -d "$models_dir/$target" ] && [ -n "$(find "$models_dir/$target" -type f -print -quit 2>/dev/null || true)" ]
}

install_staged_venv() {
  local target="$1" req="$2" what="$3" smoke="$4"
  local parent leaf staging backup req_hash
  req_hash="$(sha256sum "$req" | awk '{ print $1 }')"
  if [ "$FORCE" -eq 0 ] && [ -x "$target/bin/python" ] && [ -f "$target/.airdrive-req-hash" ] \
     && [ "$(cat "$target/.airdrive-req-hash" 2>/dev/null || true)" = "$req_hash" ]; then
    if "$target/bin/python" -c "$smoke" >/dev/null 2>&1; then
      echo "$what is up to date."
      return 0
    fi
    warn "$what failed import validation; rebuilding in a staging environment."
  fi
  parent="$(dirname "$target")"
  leaf="$(basename "$target")"
  mkdir -p "$parent"
  staging="$parent/$leaf.staging.$$"
  backup="$parent/$leaf.backup.$$"
  rm -rf "$staging" "$backup"
  if ! "$UV" venv --python 3.12 "$staging"; then
    rm -rf "$staging"
    fail "$what: uv venv failed"
  fi
  if ! "$UV" pip install --python "$staging/bin/python" -r "$req"; then
    rm -rf "$staging"
    fail "$what: dependency install failed; existing environment left unchanged"
  fi
  if ! "$staging/bin/python" -c "$smoke" >/dev/null 2>&1; then
    rm -rf "$staging"
    fail "$what: new environment failed import validation ($smoke); existing environment left unchanged"
  fi
  printf '%s\n' "$req_hash" > "$staging/.airdrive-req-hash"
  if [ -d "$target" ]; then
    if ! mv "$target" "$backup"; then
      rm -rf "$staging"
      fail "$what: could not move existing environment aside"
    fi
  fi
  if ! mv "$staging" "$target"; then
    [ -d "$backup" ] && mv "$backup" "$target" || true
    rm -rf "$staging"
    fail "$what: could not activate new environment"
  fi
  rm -rf "$backup"
}

stop_services() {
  local server="$SVC_DIR/server.py"
  if [ -f "$server" ] && [ -x "$SVC_PY" ] && grep -q -- '--stop' "$server" 2>/dev/null; then
    if have timeout; then
      timeout 10 "$SVC_PY" "$server" --stop >/dev/null 2>&1 || true
    else
      "$SVC_PY" "$server" --stop >/dev/null 2>&1 || true
    fi
  fi
  if [ -f "$SVC_DIR/server.pid" ]; then
    local pid
    pid="$(cat "$SVC_DIR/server.pid" 2>/dev/null || true)"
    case "$pid" in
      ''|*[!0-9]*) ;;
      *)
        if [ -r "/proc/$pid/cmdline" ] && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q 'server.py'; then
          kill "$pid" 2>/dev/null || true
        fi
        ;;
    esac
    rm -f "$SVC_DIR/server.pid" 2>/dev/null || true
  fi
  if have pkill; then
    pkill -f "$SVC_DIR/server.py" >/dev/null 2>&1 || true
    pkill -f "airdrive-services/server.py" >/dev/null 2>&1 || true
  fi
  sleep 0.3 2>/dev/null || sleep 1
}

if [ "$(uname -s)" != "Linux" ]; then
  fail "install.sh is for Linux. On Windows use install.ps1."
fi

cat <<'BANNER'
  _    _      _ ____       _
 / \  (_)  __| |  _ \ _ __(_)_   _____
/ _ \ | | / _` | | | | '__| \ \ / / _ \
/_/ \_\|_| \__,_|_| |_| |  | |\ V /  __/
                     \_\ |_| \_/ \___|  for Linux
BANNER
echo "AirDrive installer"
echo "Project folder: $REPO"
echo "Speech engine:  $STT_ENGINE"

if [ "${XDG_SESSION_TYPE:-}" = "wayland" ]; then
  warn "Wayland session detected. AirDrive Linux requires an X11/Xorg session; native Wayland is not supported."
  warn "Installation can continue, but log out and choose an Xorg/X11 session before launching AirDrive."
  if have apt-get; then
    warn "Debian GNOME: if 'GNOME on Xorg' is missing at login, run: sudo apt install gnome-session-xsession"
  fi
fi

# ------------------------------------------------------------------ disk preflight
APP_MB=1600
HOME_MB=1200
if [ "$SKIP_NODE" -eq 0 ]; then HOME_MB=$((HOME_MB + 400)); fi
if [ "$SKIP_MODELS" -eq 0 ] && [ "$STT_ENGINE" != "mimo" ]; then
  MODEL_TARGET=""
  MODEL_MB=0
  case "$STT_ENGINE" in
    cohere) MODEL_MB=2600; MODEL_TARGET="cohere-transcribe-2.0-int8" ;;
    parakeet) MODEL_MB=900; MODEL_TARGET="sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8" ;;
    gigaam) MODEL_MB=500; MODEL_TARGET="gigaam-v4-rnnt-int8" ;;
  esac
  if [ -n "$MODEL_TARGET" ] && model_present "$HOME/airdrive-services/models" "$MODEL_TARGET"; then
    MODEL_MB=0
  fi
  HOME_MB=$((HOME_MB + MODEL_MB))
fi
REPO_DEV="$(disk_device "$REPO" || true)"
HOME_DEV="$(disk_device "$HOME" || true)"
if [ -n "$REPO_DEV" ] && [ "$REPO_DEV" = "$HOME_DEV" ]; then
  preflight_disk "$REPO" "$((APP_MB + HOME_MB))" "AirDrive app, services and speech models"
else
  preflight_disk "$REPO" "$APP_MB" "Python/Pi runtime on the app drive"
  preflight_disk "$HOME" "$HOME_MB" "services and speech models"
fi

# ------------------------------------------------------------------ system deps
step "Checking system packages"
install_system_packages() {
  if have apt-get; then
    local core=(python3 python3-venv python3-pyatspi at-spi2-core libportaudio2 tesseract-ocr tesseract-ocr-eng libx11-6 libxtst6 xdg-utils git curl ca-certificates)
    local extra=(libxcb-cursor0 libxkbcommon-x11-0 libegl1 libgl1 libfontconfig1 libdbus-1-3
      libxcb-xinerama0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0
      libxcb-shape0 libxcb-xkb1 libxcb-randr0 libxcb-sync1 libxcb-xinput0 xz-utils)
    local missing=() p
    for p in "${core[@]}" "${extra[@]}"; do
      dpkg -s "$p" >/dev/null 2>&1 || missing+=("$p")
    done
    if [ "${#missing[@]}" -eq 0 ]; then return 0; fi
    step "Installing system packages with apt"
    as_root env DEBIAN_FRONTEND=noninteractive apt-get update -y >/dev/null || warn "apt-get update failed"
    as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y "${core[@]}" || warn "Some apt packages could not be installed"
    for p in "${extra[@]}"; do
      dpkg -s "$p" >/dev/null 2>&1 || as_root env DEBIAN_FRONTEND=noninteractive apt-get install -y "$p" >/dev/null 2>&1 || true
    done
  elif have dnf; then
    local core=(python3 python3-pip python3-pyatspi at-spi2-core portaudio tesseract tesseract-langpack-eng libX11 libXtst xdg-utils git curl ca-certificates)
    local extra=(xcb-util-cursor libxkbcommon-x11 mesa-libEGL mesa-libGL fontconfig dbus-libs xcb-util-wm xcb-util-image xcb-util-keysyms xcb-util-renderutil libxcb xcb-util)
    step "Installing system packages with dnf"
    as_root dnf install -y "${core[@]}" || warn "Some dnf packages could not be installed"
    local p
    for p in "${extra[@]}"; do as_root dnf install -y "$p" >/dev/null 2>&1 || true; done
  elif have pacman; then
    local core=(python python-pyatspi at-spi2-core portaudio tesseract tesseract-data-eng libx11 libxtst xdg-utils git curl ca-certificates)
    local extra=(xcb-util-cursor libxkbcommon-x11 libegl mesa fontconfig dbus xcb-util-wm xcb-util-image xcb-util-keysyms xcb-util-renderutil libxcb xcb-util)
    step "Installing system packages with pacman"
    as_root pacman -S --needed --noconfirm "${core[@]}" || warn "Some pacman packages could not be installed"
    local p
    for p in "${extra[@]}"; do as_root pacman -S --needed --noconfirm "$p" >/dev/null 2>&1 || true; done
  else
    warn "No supported package manager (apt/dnf/pacman) found; install Python 3, Tesseract, PortAudio, xdg-utils, and X11/xcb libraries manually."
  fi
}
install_system_packages
for cmd in git curl python3 tesseract xdg-open; do
  have "$cmd" || warn "Required command '$cmd' is missing; install it and rerun ./install.sh"
done

# ------------------------------------------------------------------ uv / Python
step "Ensuring uv and Python 3.12"
if ! have uv; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
UV="$(command -v uv || true)"
[ -n "$UV" ] || fail "uv was not installed. Install it from https://docs.astral.sh/uv/ and rerun ./install.sh."
"$UV" python install 3.12

# ------------------------------------------------------------------ Node.js
node_path() {
  local n
  for n in "$HOME/.local/bin/node" "$HOME/.local/share/airdrive/node/bin/node" "$(command -v node 2>/dev/null || true)"; do
    if [ -n "$n" ] && [ -x "$n" ] && node_version_ok "$n"; then
      printf '%s\n' "$n"
      return 0
    fi
  done
  return 1
}
node_version_ok() {
  "$1" -e 'const [a,b]=process.versions.node.split(".").map(Number); process.exit((a>22||(a===22&&b>=19))?0:1)' >/dev/null 2>&1
}
NODE=""
if [ "$SKIP_NODE" -eq 0 ]; then
  if NODE="$(node_path)"; then
    echo "Node.js: $("$NODE" -v) ($NODE)"
  else
    step "Installing Node.js ${NODE_VERSION} into ~/.local/share/airdrive/node"
    case "$(uname -m)" in
      x86_64|amd64) NODE_ARCH="x64" ;;
      aarch64|arm64) NODE_ARCH="arm64" ;;
      *) fail "Unsupported CPU architecture for automatic Node.js install: $(uname -m)" ;;
    esac
    node_dir="$HOME/.local/share/airdrive/node"
    mkdir -p "$HOME/.local/share/airdrive" "$HOME/.local/bin"
    tmp="$(mktemp -d)"
    fname="node-v${NODE_VERSION}-linux-${NODE_ARCH}.tar.gz"
    url="https://nodejs.org/dist/v${NODE_VERSION}/${fname}"
    curl -fsSL "$url" -o "$tmp/$fname"
    if curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/SHASUMS256.txt" -o "$tmp/SHASUMS256.txt" 2>/dev/null; then
      expected="$(awk -v f="$fname" '$2 == f { print $1 }' "$tmp/SHASUMS256.txt")"
      got="$(sha256sum "$tmp/$fname" | awk '{ print $1 }')"
      [ -z "$expected" ] || [ "$expected" = "$got" ] || fail "Node.js download checksum mismatch"
    else
      warn "Could not fetch Node.js SHASUMS256.txt; skipping checksum verification."
    fi
    mkdir -p "$tmp/node-extract"
    tar -xzf "$tmp/$fname" -C "$tmp/node-extract" --strip-components=1
    old_node=""
    if [ -d "$node_dir" ]; then
      old_node="$HOME/.local/share/airdrive/node.old.$$"
      rm -rf "$old_node"
      mv "$node_dir" "$old_node"
    fi
    if ! mv "$tmp/node-extract" "$node_dir"; then
      [ -n "$old_node" ] && mv "$old_node" "$node_dir" || true
      rm -rf "$tmp"
      fail "Could not activate the downloaded Node.js runtime"
    fi
    [ -n "$old_node" ] && rm -rf "$old_node"
    ln -sf "$node_dir/bin/node" "$HOME/.local/bin/node"
    ln -sf "$node_dir/bin/npm" "$HOME/.local/bin/npm"
    ln -sf "$node_dir/bin/npx" "$HOME/.local/bin/npx"
    rm -rf "$tmp"
    NODE="$(node_path)" || fail "Node.js ${NODE_VERSION} install did not produce a working node binary"
    echo "Node.js: $("$NODE" -v) ($NODE)"
  fi
  export PATH="$(dirname "$NODE"):$PATH"
else
  echo "Skipping Node.js setup (--skip-node)."
  NODE="$(node_path || true)"
fi
if [ -n "$NODE" ]; then
  mkdir -p "$HOME/.local/bin"
  if [ "$NODE" != "$HOME/.local/bin/node" ]; then
    ln -sf "$NODE" "$HOME/.local/bin/node"
  fi
  node_real="$(readlink -f "$NODE" 2>/dev/null || printf '%s' "$NODE")"
  node_bin_dir="$(cd "$(dirname "$node_real")" && pwd)"
  local_bin_dir="$(cd "$HOME/.local/bin" && pwd)"
  if [ "$node_bin_dir" != "$local_bin_dir" ]; then
    if [ -x "$node_bin_dir/npm" ]; then ln -sf "$node_bin_dir/npm" "$HOME/.local/bin/npm"; fi
    if [ -x "$node_bin_dir/npx" ]; then ln -sf "$node_bin_dir/npx" "$HOME/.local/bin/npx"; fi
  fi
fi

# ------------------------------------------------------------------ app venv
[ -f "$REPO/requirements.txt" ] || fail "requirements.txt not found in $REPO; run install.sh from the repository root."
VENV_DIR="$REPO/.venv"
APP_PY="$VENV_DIR/bin/python"
step "Setting up the AirDrive Python environment"
install_staged_venv "$VENV_DIR" "$REPO/requirements.txt" "AirDrive Python environment" 'import PySide6, httpx, sounddevice, numpy'

# ------------------------------------------------------------------ Pi runtime
PI_DIR="$REPO/airdrive/pi_runtime"
PI_MARKER="$PI_DIR/node_modules/@earendil-works/pi-coding-agent/package.json"
[ -d "$PI_DIR" ] || fail "Pi runtime folder is missing: $PI_DIR"
step "Setting up the Pi coding-agent sidecar"
if [ "$FORCE" -eq 1 ] || [ ! -f "$PI_MARKER" ]; then
  [ -n "$NODE" ] || fail "Node.js 22.19+ is required to install the Pi runtime (rerun without --skip-node)."
  NPM="$(dirname "$NODE")/npm"
  if [ ! -x "$NPM" ]; then
    NPM="$(command -v npm || true)"
  fi
  [ -n "$NPM" ] || fail "npm was not found next to Node.js. Reinstall Node.js 22.19+."
  (
    cd "$PI_DIR"
    if [ -f package-lock.json ]; then
      "$NPM" ci --ignore-scripts --no-audit --no-fund
    else
      "$NPM" install --ignore-scripts --no-audit --no-fund
    fi
  )
fi
[ -f "$PI_MARKER" ] || fail "Pi runtime did not install correctly."
echo "Pi runtime ready."

# ------------------------------------------------------------------ services
SVC_DIR="$HOME/airdrive-services"
MODELS_DIR="$SVC_DIR/models"
SVC_PY="$SVC_DIR/.venv/bin/python"
step "Setting up loopback speech and model-proxy services"
mkdir -p "$SVC_DIR" "$MODELS_DIR" "$SVC_DIR/hf-cache"
stop_services
for name in server.py requirements.txt download_models.py; do
  cp -f "$REPO/services/$name" "$SVC_DIR/$name"
done
if [ -f "$REPO/services/silero_vad.onnx" ] && { [ ! -f "$MODELS_DIR/silero_vad.onnx" ] || [ "$FORCE" -eq 1 ]; }; then
  cp -f "$REPO/services/silero_vad.onnx" "$MODELS_DIR/silero_vad.onnx"
fi
install_staged_venv "$SVC_DIR/.venv" "$SVC_DIR/requirements.txt" "services environment" 'import httpx, onnxruntime, sherpa_onnx, numpy'

if [ "$SKIP_MODELS" -eq 0 ] && [ "$STT_ENGINE" != "mimo" ]; then
  step "Preparing local speech model: $STT_ENGINE"
  HF_HOME="$SVC_DIR/hf-cache" HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    "$SVC_PY" "$SVC_DIR/download_models.py" --model "$STT_ENGINE" --models-dir "$MODELS_DIR"
elif [ "$STT_ENGINE" = "mimo" ]; then
  echo "MiMo STT uses OpenCode Go through the loopback proxy (no local model download)."
elif [ "$SKIP_MODELS" -eq 1 ]; then
  echo "Skipping model download (--skip-models). Install one later with:"
  echo "  \"$SVC_PY\" \"$SVC_DIR/download_models.py\" --model $STT_ENGINE --models-dir \"$MODELS_DIR\""
fi

# ------------------------------------------------------------------ config
step "Checking AirDrive configuration"
CFG_DIR="$HOME/.config/airdrive"
mkdir -p "$CFG_DIR" "$HOME/.airdrive"
CFG_TOML="$CFG_DIR/config.toml"
if [ ! -f "$CFG_TOML" ]; then
  cp "$REPO/config/airdrive.toml" "$CFG_TOML"
  echo "Created $CFG_TOML"
else
  echo "Keeping existing $CFG_TOML"
fi
SETTINGS="$CFG_DIR/airdrive.json"
if [ ! -f "$SETTINGS" ]; then
  cat > "$SETTINGS" <<JSON
{
  "orb_x": null,
  "orb_y": null,
  "custom_instructions": "",
  "action_speed": "fast",
  "voice_mode": "voice",
  "talk_mode": "auto",
  "confirm_mode": "yolo",
  "muted": false,
  "mode": "drive",
  "stt_model": "$STT_ENGINE",
  "planner_model": "muse-ember-1.1",
  "reasoning_effort": "low"
}
JSON
  echo "Created $SETTINGS (stt_model=$STT_ENGINE)"
else
  echo "Keeping existing $SETTINGS"
fi

# ------------------------------------------------------------------ API key
step "Checking OpenCode Go API key"
ENV_FILE="$CFG_DIR/env"
if [ -f "$ENV_FILE" ] && grep -Eq '^(export )?(OPENCODE_GO_API_KEY|OPENAI_COMPATIBLE_API_KEY|TYPESAFE_API_KEY)=' "$ENV_FILE"; then
  chmod 600 "$ENV_FILE" 2>/dev/null || true
  echo "OpenCode Go key found in ~/.config/airdrive/env (value not shown)."
else
  KEY="${OPENCODE_GO_API_KEY:-${OPENAI_COMPATIBLE_API_KEY:-${TYPESAFE_API_KEY:-}}}"
  if [ -z "$KEY" ] && [ "$NO_PROMPT" -eq 0 ]; then
    echo "AirDrive uses an OpenCode Go key for planning and the loopback model proxy."
    echo "Local fast commands still work without a key. Leave blank to skip for now."
    read -r -s -p "Paste OpenCode Go API key (hidden): " KEY || true
    echo
  fi
  if [ -n "$KEY" ]; then
    esc=${KEY//\'/\'\\\'\'}
    umask 077
    cat > "$ENV_FILE" <<EOF
export OPENCODE_GO_API_KEY='$esc'
export OPENAI_COMPATIBLE_API_KEY='$esc'
export TYPESAFE_API_KEY='$esc'
EOF
    chmod 600 "$ENV_FILE"
    echo "Saved key to ~/.config/airdrive/env (mode 600; value not shown or logged)."
  else
    echo "No API key saved. Set OPENCODE_GO_API_KEY in your environment or run ./install.sh again."
  fi
fi

# ------------------------------------------------------------------ shortcut
chmod +x "$REPO/start-airdrive.sh" "$REPO/make-shortcuts.sh" 2>/dev/null || true
if [ "$SKIP_SHORTCUT" -eq 0 ]; then
  step "Creating the AirDrive desktop shortcut"
  if [ -f "$REPO/make-shortcuts.sh" ]; then
    bash "$REPO/make-shortcuts.sh" || warn "Shortcut was not created"
  else
    warn "make-shortcuts.sh is missing"
  fi
else
  echo "Skipping desktop shortcut (--skip-shortcut)."
fi

# ------------------------------------------------------------------ verify
step "Verifying the installation"
(
  cd "$REPO"
  "$APP_PY" - <<'PY'
import sys
import PySide6, httpx, websockets, sounddevice, numpy, sherpa_onnx, mss, PIL, Xlib
from airdrive.app import load_settings
print("App imports OK:", sys.version.split()[0])
PY
) || fail "AirDrive import smoke test failed."
if [ -n "$NODE" ]; then
  "$NODE" --check "$REPO/airdrive/pi_runtime/bridge.mjs" || fail "Pi bridge syntax check failed."
fi
if ! have tesseract; then
  warn "tesseract was not found; Linux OCR grounding will be disabled until you install tesseract-ocr."
elif ! tesseract --list-langs 2>/dev/null | grep -Eq '^(eng|rus)$'; then
  warn "Tesseract language data (eng) may be missing; install tesseract-ocr-eng."
fi
if have python3 && python3 -c 'import pyatspi' >/dev/null 2>&1; then
  echo "AT-SPI accessibility bridge: available (pyatspi)."
else
  warn "pyatspi is not available to system python3; AirDrive will use Tesseract OCR instead of AT-SPI controls."
fi
if [ ! -f "$MODELS_DIR/silero_vad.onnx" ]; then
  warn "silero_vad.onnx missing; voice falls back to energy-based VAD."
fi

echo ""
echo "AirDrive is ready."
echo "  App folder:    $REPO"
echo "  Services:      $SVC_DIR"
echo "  Models:        $MODELS_DIR"
echo "  Settings:      $CFG_DIR"
echo ""
echo "Launch from your app menu / desktop shortcut, or run:"
echo "  \"$REPO/start-airdrive.sh\""
echo "Hotkeys: Ctrl+Space panel, Ctrl+D voice/typing mode, Ctrl+Alt+Space push-to-talk."
echo "Linux target: X11/Xorg session. Esc twice stops a running task."
if [ "${XDG_SESSION_TYPE:-}" = "wayland" ]; then
  echo "NOTE: this shell is a Wayland session; log out and choose an Xorg/X11 session before launching AirDrive."
fi

if [ "$LAUNCH" -eq 1 ]; then
  step "Launching AirDrive"
  "$REPO/start-airdrive.sh"
fi
