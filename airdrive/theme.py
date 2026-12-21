"""Shared look and platform helpers for the AirDrive desktop app (Windows/Linux)."""
from __future__ import annotations

import ctypes
import os
import sys

from PySide6.QtGui import QColor, QFont

# ---- palette (dark glass + warm aurora) ----
INK = "#f3f5fa"
INK_SOFT = "#c9cddb"
MUTED = "#8b90a3"
DIM = "#5c6173"
BG = "#0f1016"
BG_GLASS = QColor(18, 19, 27, 242)
BG_GLASS_SOFT = QColor(24, 26, 36, 232)
BG_CARD = QColor(13, 14, 20, 236)
CARD_BG = "#14151d"
CARD_BG2 = "#1b1d28"
BORDER = QColor(255, 255, 255, 26)
BORDER_STRONG = QColor(255, 255, 255, 44)
ACCENT = "#ff7a45"        # warm orange (AirDrive / AirDrive-ish mark colour)
ACCENT_HI = "#ffb86b"
AMBER = "#ffb02e"
GREEN = "#3ddc97"
RED = "#ff5f57"
CYAN = "#63e3ff"
VIOLET = "#8b7cff"
PINK = "#ff5f9e"

ORB_COLORS = ("#ff8a3d", "#ff5f6d", "#9b5cff", "#4cc9ff")
ORB_BG = QColor(16, 17, 24, 220)

if sys.platform == "win32":
    FONT_FAMILY = "Segoe UI Variable Text"
    FONT_FALLBACK = "Segoe UI"
elif sys.platform == "darwin":
    FONT_FAMILY = "SF Pro Text"
    FONT_FALLBACK = "Helvetica Neue"
else:
    FONT_FAMILY = "Inter"
    FONT_FALLBACK = "Noto Sans"


def font(size: int = 10, weight: QFont.Weight = QFont.Weight.Normal, family: str | None = None) -> QFont:
    if family:
        f = QFont(family, size)
    else:
        f = QFont(FONT_FAMILY, size)
        if f.family().lower() != FONT_FAMILY.lower():
            f = QFont(FONT_FALLBACK, size)
    f.setWeight(weight)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


# ---- drawing colours (airdrive/draw.py names + hex) ----
NAMED_DRAW_COLORS = {
    "red": "#ff4d4d",
    "orange": "#ff9f0a",
    "yellow": "#ffd60a",
    "green": "#32d74b",
    "mint": "#63e6e2",
    "teal": "#40c8e0",
    "cyan": "#64d2ff",
    "blue": "#0a84ff",
    "indigo": "#5e5ce6",
    "purple": "#bf5af2",
    "pink": "#ff375f",
    "brown": "#ac8e68",
    "gray": "#98989d",
    "grey": "#98989d",
    "white": "#ffffff",
    "black": "#000000",
}

DRAW_DEFAULT = "#ff8a3d"
DRAW_DEFAULT_ALT = "#63e3ff"


def resolve_draw_color(value, default: str = DRAW_DEFAULT) -> QColor:
    """Colour from a draw option (`red`, `#RRGGBB`, `#RRGGBBAA`) or default."""
    if isinstance(value, QColor):
        c = QColor(value)
    elif isinstance(value, str) and value:
        s = value.strip()
        low = s.lower()
        if low in NAMED_DRAW_COLORS:
            c = QColor(NAMED_DRAW_COLORS[low])
        elif s.startswith("#") and len(s) in (7, 9):
            c = QColor(s[:7])
            if len(s) == 9:
                c.setAlpha(max(0x40, int(s[7:9], 16)))
        else:
            c = QColor(default)
    else:
        c = QColor(default)
    if c.alpha() < 0x40:
        c.setAlpha(0x40)
    return c


# ---- capture exclusion (screen sharing / AirDrive frames must not see our UI) ----
WDA_EXCLUDEFROMCAPTURE = 0x11
WDA_NONE = 0x0


def capture_visible() -> bool:
    """Whether AirDrive's UI is allowed in screen captures.

    Windows' WDA_EXCLUDEFROMCAPTURE hides a window from *every* capture client,
    including remote desktop / RustDesk viewers, so the default is visible.
    Set AIRDRIVE_CAPTURE_VISIBLE=0 (or pass --hide-from-capture) to opt into
    hiding AirDrive's own UI from AirDrive's planner screenshots and sharing.
    """
    raw = os.environ.get("AIRDRIVE_CAPTURE_VISIBLE")
    if raw is None or not str(raw).strip():
        return True
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


def _set_affinity(hwnd: int, value: int) -> bool:
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        user32 = ctypes.windll.user32
        ok = user32.SetWindowDisplayAffinity(ctypes.c_void_p(hwnd), int(value))
        return bool(ok)
    except Exception:
        return False


def exclude_from_capture(hwnd: int, *, force: bool = False) -> bool:
    """Hide one top-level HWND from screen capture (visible to the user only).

    Uses WDA_EXCLUDEFROMCAPTURE; called again on a timer by the owning widget
    because it may be applied before the HWND is mapped. ``force=True``
    bypasses the ``capture_visible()`` env gate for controller/game runs.
    """
    if sys.platform != "win32" or not hwnd:
        return False
    if not force and capture_visible():
        return False
    return _set_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE)


def restore_from_capture(hwnd: int) -> bool:
    """Restore normal capture visibility (WDA_NONE) for one top-level HWND."""
    return _set_affinity(hwnd, WDA_NONE)


def exclude_widget(widget, *, force: bool = False) -> bool:
    """Apply capture exclusion to a Qt widget's top-level HWND."""
    try:
        return exclude_from_capture(int(widget.winId()), force=force)
    except Exception:
        return False


def restore_widget(widget) -> bool:
    """Restore normal capture visibility to a Qt widget's top-level HWND."""
    try:
        return restore_from_capture(int(widget.winId()))
    except Exception:
        return False


def sync_widget_capture_exclusion(widget, *, forced: bool = False) -> bool:
    """Apply the capture affinity matching the current forced/env policy.

    ``forced=True`` excludes regardless of ``capture_visible()`` (controller
    shared frames). ``forced=False`` preserves the launch-time behavior:
    excluded only when ``capture_visible()`` is false (``--hide-from-capture``),
    otherwise restored to WDA_NONE.
    """
    try:
        hwnd = int(widget.winId())
    except Exception:
        return False
    if forced:
        return exclude_from_capture(hwnd, force=True)
    if not capture_visible():
        return exclude_from_capture(hwnd)
    return restore_from_capture(hwnd)


# ---- focus restore (give the keyboard back to the app the user was in) ----
def foreground_hwnd() -> int:
    if sys.platform != "win32":
        return 0
    try:
        u = ctypes.windll.user32
        u.GetForegroundWindow.restype = ctypes.c_void_p
        return int(u.GetForegroundWindow() or 0)
    except Exception:
        return 0


def hwnd_pid(hwnd: int) -> int:
    if sys.platform != "win32" or not hwnd:
        return 0
    try:
        u = ctypes.windll.user32
        u.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        pid = ctypes.c_ulong(0)
        u.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
        return int(pid.value)
    except Exception:
        return 0


def restore_foreground(hwnd: int) -> None:
    """Give keyboard focus back to the window that was active before our
    panel took it, when the panel closes (so the next keystroke goes to the
    user's app, not to our own UI)."""
    if sys.platform != "win32" or not hwnd or hwnd == foreground_hwnd():
        return
    if hwnd_pid(hwnd) == os.getpid():
        return
    try:
        u = ctypes.windll.user32
        u.IsWindow.argtypes = [ctypes.c_void_p]
        u.IsWindowVisible.argtypes = [ctypes.c_void_p]
        u.SetForegroundWindow.argtypes = [ctypes.c_void_p]
        h = ctypes.c_void_p(hwnd)
        if u.IsWindow(h) and u.IsWindowVisible(h):
            u.SetForegroundWindow(h)
    except Exception:
        pass
