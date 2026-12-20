"""Display enumeration and cursor position for Linux X11.

Uses mss for monitor geometry and python-xlib for the pointer. AirDrive's
Linux target is an X11/Xorg session: native Wayland does not expose global
screen capture or absolute pointer injection to ordinary applications.

Coordinates are X11 root-window pixels (physical pixels, ``scale == 1``). With
multiple X11 outputs, monitors left of or above the primary have negative
origins. ``mss.monitors[0]`` is the virtual bounding box and is skipped;
degenerate outputs (non-positive size or non-finite values) are filtered out.
"""

from __future__ import annotations

import math
import os

from ..types import DisplayGeometry


def _wayland_message() -> str | None:
    if os.environ.get("XDG_SESSION_TYPE", "").strip().lower() != "wayland":
        return None
    if os.environ.get("AIRDRIVE_ALLOW_XWAYLAND", "").strip().lower() in {"1", "true", "yes", "on"}:
        return None
    return (
        "AirDrive Linux requires an X11/Xorg session; native Wayland is not supported. "
        "Log out and choose an Xorg/X11 session (on Debian GNOME install gnome-session-xsession "
        "and pick 'GNOME on Xorg', or use XFCE/KDE X11). Set AIRDRIVE_ALLOW_XWAYLAND=1 to try "
        "XWayland anyway."
    )


def _x11_display():
    message = _wayland_message()
    if message:
        raise RuntimeError(message)
    if not os.environ.get("DISPLAY"):
        raise RuntimeError(
            "No X11 display found (DISPLAY is not set). AirDrive Linux support "
            "currently requires an X11/Xorg session."
        )
    try:
        from Xlib import display as xdisplay
    except Exception as exc:  # pragma: no cover - dependency installed by installer
        raise RuntimeError("python-xlib is required for Linux display access") from exc
    try:
        return xdisplay.Display()
    except Exception as exc:
        raise RuntimeError(f"Could not open X11 display {os.environ.get('DISPLAY')!r}: {exc}") from exc


def list_displays() -> list[DisplayGeometry]:
    message = _wayland_message()
    if message:
        raise RuntimeError(message)
    try:
        import mss
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("mss is required for screen capture") from exc
    try:
        with mss.MSS() as sct:
            monitors = list(sct.monitors)
    except Exception as exc:
        raise RuntimeError(
            "Could not enumerate X11 monitors (is this a native Wayland session? "
            "log into an X11/Xorg session)"
        ) from exc
    if len(monitors) < 2:
        raise RuntimeError("No active X11 display found.")
    out: list[DisplayGeometry] = []
    # mss.monitors[0] is the virtual bounding box; 1.. are physical outputs.
    for index, mon in enumerate(monitors[1:], start=1):
        try:
            x = float(mon["left"])
            y = float(mon["top"])
            width = float(mon["width"])
            height = float(mon["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x, y, width, height)):
            continue
        if width <= 0 or height <= 0:
            continue
        out.append(
            DisplayGeometry(
                display_id=index,
                x=x,
                y=y,
                width_pt=width,
                height_pt=height,
                scale=1.0,
                is_main=index == 1,
            )
        )
    out.sort(key=lambda d: (not d.is_main, d.x, d.y))
    return out


def cursor_position() -> tuple[float, float]:
    disp = _x11_display()
    try:
        pointer = disp.screen().root.query_pointer()
        return float(pointer.root_x), float(pointer.root_y)
    finally:
        try:
            disp.close()
        except Exception:
            pass
