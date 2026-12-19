#!/usr/bin/env bash
# Create/update the AirDrive Linux application launcher and desktop shortcut.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$APP_DIR"
LAUNCHER="$REPO/start-airdrive.sh"
ICON="$REPO/assets/airdrive-icon.png"
[ -x "$LAUNCHER" ] || chmod +x "$LAUNCHER" 2>/dev/null || true

DESKTOP_FILE="$APP_DIR/airdrive.desktop"
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=AirDrive
Comment=Voice-first computer-use desktop agent
Exec="$LAUNCHER"
Path=$REPO
Icon=$ICON
Terminal=false
Categories=Utility;Accessibility;
StartupNotify=false
EOF
chmod +x "$DESKTOP_FILE"
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
fi
echo "launcher: $DESKTOP_FILE"

DESKTOP_DIR=""
if command -v xdg-user-dir >/dev/null 2>&1; then
  DESKTOP_DIR="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
fi
if [ -z "$DESKTOP_DIR" ] || [ "$DESKTOP_DIR" = "$HOME" ]; then
  DESKTOP_DIR="$HOME/Desktop"
fi
if [ -d "$DESKTOP_DIR" ]; then
  cp -f "$DESKTOP_FILE" "$DESKTOP_DIR/AirDrive.desktop"
  chmod +x "$DESKTOP_DIR/AirDrive.desktop"
  if command -v gio >/dev/null 2>&1; then
    gio set "$DESKTOP_DIR/AirDrive.desktop" metadata::trusted true >/dev/null 2>&1 || true
  fi
  echo "shortcut: $DESKTOP_DIR/AirDrive.desktop"
else
  echo "Desktop folder not found; application menu launcher installed instead."
fi
