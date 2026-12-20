"""Display enumeration and cursor position: Quartz on macOS, Win32 on Windows, X11 on Linux.

Display geometry is in the platform's global screen coordinate space: Quartz
points on macOS, physical virtual-screen pixels on Windows and X11 root
coordinates on Linux (see ``DisplayGeometry``). Monitors left of or above the
primary display have negative origins in every one of these spaces. Degenerate
monitors (non-positive size or non-finite values) are filtered out.
"""

from __future__ import annotations

import math
import sys

from ..types import DisplayGeometry


def _valid_geometry(x: float, y: float, w: float, h: float) -> bool:
    return all(math.isfinite(float(v)) for v in (x, y, w, h)) and float(w) > 0 and float(h) > 0


def _quartz():
    import Quartz  # noqa: N813

    return Quartz


def _list_displays_quartz() -> list[DisplayGeometry]:
    Q = _quartz()
    err, ids, count = Q.CGGetActiveDisplayList(16, None, None)
    if err:
        return []
    main = Q.CGMainDisplayID()
    out = []
    for did in list(ids)[:count]:
        b = Q.CGDisplayBounds(did)
        x, y = float(b.origin.x), float(b.origin.y)
        w, h = float(b.size.width), float(b.size.height)
        if not _valid_geometry(x, y, w, h):
            continue
        mode = Q.CGDisplayCopyDisplayMode(did)
        scale = 1.0
        if mode is not None:
            logical_w = Q.CGDisplayModeGetWidth(mode)
            pixel_w = Q.CGDisplayModeGetPixelWidth(mode)
            if logical_w and pixel_w:
                try:
                    ratio = float(pixel_w) / float(logical_w)
                except (TypeError, ValueError, ZeroDivisionError):
                    ratio = 1.0
                if math.isfinite(ratio) and ratio > 0:
                    scale = ratio
        out.append(
            DisplayGeometry(
                display_id=int(did),
                x=x,
                y=y,
                width_pt=w,
                height_pt=h,
                scale=float(scale),
                is_main=int(did) == int(main),
            )
        )
    out.sort(key=lambda d: (not d.is_main, d.x, d.y))
    return out


def _cursor_position_quartz() -> tuple[float, float]:
    Q = _quartz()
    p = Q.CGEventGetLocation(Q.CGEventCreate(None))
    return float(p.x), float(p.y)


def list_displays() -> list[DisplayGeometry]:
    if sys.platform == "win32":
        from .displays_win import list_displays as _win_list

        return _win_list()
    if sys.platform.startswith("linux"):
        from .displays_linux import list_displays as _linux_list

        return _linux_list()
    return _list_displays_quartz()


def cursor_position() -> tuple[float, float]:
    if sys.platform == "win32":
        from .displays_win import cursor_position as _win_cursor

        return _win_cursor()
    if sys.platform.startswith("linux"):
        from .displays_linux import cursor_position as _linux_cursor

        return _linux_cursor()
    return _cursor_position_quartz()


def _contains(d: DisplayGeometry, x: float, y: float) -> bool:
    contains = getattr(d, "contains", None)
    if callable(contains):
        try:
            return bool(contains(x, y))
        except Exception:
            return False
    try:
        dx, dy = float(d.x), float(d.y)
        dw, dh = float(d.width_pt), float(d.height_pt)
    except (AttributeError, TypeError, ValueError):
        return False
    if not all(math.isfinite(v) for v in (x, y, dx, dy, dw, dh)):
        return False
    return dw > 0 and dh > 0 and dx <= x < dx + dw and dy <= y < dy + dh


def display_at(x: float, y: float, displays: list[DisplayGeometry] | None = None) -> DisplayGeometry | None:
    """Display whose half-open rectangle contains global point ``(x, y)``.

    Negative monitor origins work; gaps between monitors and the exclusive
    right/bottom edges return ``None``. Passing an explicit list never
    enumerates the live displays (an empty list stays empty).
    """
    try:
        xf, yf = float(x), float(y)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(xf) and math.isfinite(yf)):
        return None
    candidates = list_displays() if displays is None else displays
    for d in candidates:
        if _contains(d, xf, yf):
            return d
    return None


def pick_display(index: int = 0) -> DisplayGeometry:
    """index 0 = display under the cursor; 1..N = sorted list (main first)."""
    displays = list_displays()
    if not displays:
        raise RuntimeError("no active display: the screen is asleep or locked, wake it and retry")
    if index > 0:
        return displays[min(index, len(displays)) - 1]
    x, y = cursor_position()
    return display_at(x, y, displays) or displays[0]
