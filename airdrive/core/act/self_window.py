"""Hit-testing for AirDrive's own windows.

AirDrive's orb, control capsule and panel are normal top-level windows (some
always-on-top).  An agent click/key press must never operate AirDrive's own
controls - notably the Stop button - by accident.  This module answers one
question in physical virtual-screen pixels: which process owns the topmost
window at a point?  Keyboard input has a separate foreground-PID guard.
"""
from __future__ import annotations

import sys
from typing import Any


def window_owner_pid_at(x: Any, y: Any) -> int:
    """Return the PID of the window at physical screen point (x, y), or 0."""
    try:
        px = int(round(float(x)))
        py = int(round(float(y)))
    except (TypeError, ValueError, OverflowError):
        return 0
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            from .._win32 import ensure_dpi_aware

            ensure_dpi_aware()
            user32 = ctypes.WinDLL("user32", use_last_error=True)

            class _POINT(ctypes.Structure):
                _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

            user32.WindowFromPoint.argtypes = [_POINT]
            user32.WindowFromPoint.restype = wintypes.HWND
            user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
            user32.GetAncestor.restype = wintypes.HWND
            user32.GetWindowThreadProcessId.argtypes = [
                wintypes.HWND,
                ctypes.POINTER(wintypes.DWORD),
            ]
            user32.GetWindowThreadProcessId.restype = wintypes.DWORD

            hwnd = user32.WindowFromPoint(_POINT(px, py))
            if not hwnd:
                return 0
            # Resolve to the top-level owner so child/control windows match the
            # AirDrive process PID as well.
            root = user32.GetAncestor(hwnd, 2)  # GA_ROOT
            if root:
                hwnd = root
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            return int(pid.value)
        except Exception:
            return 0
    if sys.platform.startswith("linux"):
        try:
            from Xlib import X, display as xdisplay

            disp = xdisplay.Display()
            try:
                root = disp.screen().root
                q = root.query_pointer()
                child = getattr(q, "child", None)
                win = child if child else root
                prop = win.get_full_property(disp.intern_atom("_NET_WM_PID"), X.AnyPropertyType)
                return int(prop.value[0]) if prop is not None and prop.value else 0
            finally:
                try:
                    disp.close()
                except Exception:
                    pass
        except Exception:
            return 0
    return 0


def point_is_own_window(x: Any, y: Any, owner_pid: Any) -> bool:
    """True when the topmost window at (x, y) belongs to ``owner_pid``."""
    try:
        owner = int(owner_pid or 0)
    except (TypeError, ValueError):
        return False
    if owner <= 0:
        return False
    return window_owner_pid_at(x, y) == owner
