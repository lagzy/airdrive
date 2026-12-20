"""Display enumeration and cursor position via Win32 (ctypes).

Coordinates are physical virtual-screen pixels with the origin at the primary
display's top-left, Y growing down. Secondary monitors to the left or above can
therefore have negative origins, matching Mapping's assumptions and mss's
capture rectangles.

``ensure_dpi_aware()`` is called before enumerating so Windows does not
virtualize monitor rects under 125/150/200% scaling. Because the rects are
already physical pixels, ``DisplayGeometry.scale`` is always ``1.0`` here and
consumers must not multiply by ``scale`` a second time. Degenerate monitors
(non-positive width/height) are skipped.
"""

from __future__ import annotations

import ctypes
import re
from ctypes import wintypes

from .._win32 import ensure_dpi_aware
from ..types import DisplayGeometry

MONITORINFOF_PRIMARY = 1

user32 = ctypes.WinDLL("user32", use_last_error=True)


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


_MONITORENUMPROC = ctypes.WINFUNCTYPE(
    wintypes.BOOL,
    wintypes.HMONITOR,
    wintypes.HDC,
    ctypes.POINTER(wintypes.RECT),
    wintypes.LPARAM,
)


user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFOEXW)]
user32.GetMonitorInfoW.restype = wintypes.BOOL
user32.EnumDisplayMonitors.argtypes = [wintypes.HDC, ctypes.POINTER(wintypes.RECT), _MONITORENUMPROC, wintypes.LPARAM]
user32.EnumDisplayMonitors.restype = wintypes.BOOL


def _display_number(device: str, fallback: int) -> int:
    """'\\\\.\\DISPLAY2' -> 2 (stable per monitor), else the enumeration index."""
    match = re.search(r"(\d+)$", device or "")
    return int(match.group(1)) if match else fallback


def list_displays() -> list[DisplayGeometry]:
    ensure_dpi_aware()
    found: list[DisplayGeometry] = []

    def collect(hmonitor, _hdc, _rect, _lparam):
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(_MONITORINFOEXW)
        if not user32.GetMonitorInfoW(hmonitor, ctypes.byref(info)):
            return True
        rect = info.rcMonitor
        width = int(rect.right) - int(rect.left)
        height = int(rect.bottom) - int(rect.top)
        if width <= 0 or height <= 0:
            return True
        found.append(
            DisplayGeometry(
                display_id=_display_number(info.szDevice, len(found) + 1),
                x=float(rect.left),
                y=float(rect.top),
                width_pt=float(width),
                height_pt=float(height),
                scale=1.0,
                is_main=bool(info.dwFlags & MONITORINFOF_PRIMARY),
            )
        )
        return True

    # Keep a reference to the callback for the duration of the call.
    callback = _MONITORENUMPROC(collect)
    if not user32.EnumDisplayMonitors(None, None, callback, 0):
        raise OSError(ctypes.get_last_error(), "EnumDisplayMonitors failed")
    found.sort(key=lambda d: (not d.is_main, d.x, d.y))
    return found


def cursor_position() -> tuple[float, float]:
    ensure_dpi_aware()
    point = wintypes.POINT()
    if not user32.GetCursorPos(ctypes.byref(point)):
        raise OSError(ctypes.get_last_error(), "GetCursorPos failed")
    return float(point.x), float(point.y)
