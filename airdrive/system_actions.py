"""Fail-closed local OS system actions for AirDrive (no model, no guessing).

Supported actions (allowlisted in ``ACTIONS``):

  volume_up / volume_down   tap the OS volume keys (optional step count)
  mute                      tap the OS mute key
  lock                      lock the workstation/session
  battery                   read the battery/power status
  minimize / maximize / restore   active window or one uniquely titled window
  switch_window             Alt+Tab / Alt+Shift+Tab (Cmd+Tab on macOS)
  move_window               snap the active window to a half/edge
  move_to_monitor           move the active window to another monitor

Every action raises :class:`RuntimeError` (``SystemActionError``) when it is
unsupported, ambiguous, or fails; callers must not guess. Platform helpers are
module-level functions so tests can replace them with fakes.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

__all__ = ["ACTIONS", "SystemActionError", "perform"]


class SystemActionError(RuntimeError):
    """A system action could not be performed safely."""


ACTIONS = frozenset(
    {
        "volume_up",
        "volume_down",
        "mute",
        "lock",
        "battery",
        "minimize",
        "maximize",
        "restore",
        "switch_window",
        "move_window",
        "move_to_monitor",
    }
)

_VOLUME_KEYS = {"volume_up": "volumeup", "volume_down": "volumedown"}
_MAX_VOLUME_STEPS = 50
_MOVE_SIDES = frozenset({"left", "right", "top", "bottom"})
_MAX_WINDOW_TARGET = 120


# --------------------------------------------------------------------- platform
def _platform() -> str:
    """Current platform tag; a helper so tests can fake another OS."""
    return sys.platform


def _run_command(args: list[str], *, timeout: float = 5.0) -> bool:
    """Run a fixed, allow-listed helper command; True on exit status 0."""
    try:
        proc = subprocess.run(
            list(args),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except Exception:
        return False
    return proc.returncode == 0


def _run_capture(args: list[str], *, timeout: float = 5.0) -> str:
    try:
        proc = subprocess.run(
            list(args),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
            text=True,
        )
    except Exception:
        return ""
    return proc.stdout if proc.returncode == 0 else ""


# ------------------------------------------------------------------- key events
def _key_events(keys) -> list:
    """Build core/act OSEvents for a key chord (pure; usable in tests)."""
    from airdrive.core.act.events import OSEvent
    from airdrive.core.act.keys import KEY_CODES, MODIFIERS, flags_for, parse_combo

    if isinstance(keys, str):
        parsed = parse_combo(keys)
        if not parsed:
            raise SystemActionError(f"Unknown key combination {keys!r}.")
        seq = tuple(parsed)
    else:
        seq = tuple(keys or ())
    if not seq:
        raise SystemActionError("No keys to press.")
    for k in seq:
        if k not in KEY_CODES:
            raise SystemActionError(f"Unknown key {k!r}.")
    mods = [k for k in seq if k in MODIFIERS]
    mains = [k for k in seq if k not in MODIFIERS]
    flags = flags_for(mods)
    events = []
    acc = 0
    for m in mods:
        acc |= flags_for([m])
        events.append(OSEvent("key_down", keycode=KEY_CODES[m], key=m, flags=acc))
    for k in mains:
        events.append(OSEvent("key_down", keycode=KEY_CODES[k], key=k, flags=flags))
        events.append(OSEvent("key_up", keycode=KEY_CODES[k], key=k, flags=flags))
    for m in reversed(mods):
        acc &= ~flags_for([m])
        events.append(OSEvent("key_up", keycode=KEY_CODES[m], key=m, flags=acc))
    return events


def _live_backend():
    """The live OS input backend (fakeable)."""
    from airdrive.core.act.backend import live_backend

    return live_backend()


def _post_keys(keys) -> None:
    """Post a key chord through the platform input backend (fakeable)."""
    try:
        events = _key_events(keys)
        backend = _live_backend()
        for ev in events:
            backend.post(ev)
    except SystemActionError:
        raise
    except Exception as exc:
        raise SystemActionError(f"Could not send keys: {exc}") from exc


# ----------------------------------------------------------------------- volume
def _volume_steps(target: str) -> int:
    raw = str(target or "").strip().lower()
    if not raw:
        return 1
    if not re.fullmatch(r"\d{1,3}", raw):
        raise SystemActionError(f"Unsupported volume step count {target!r}.")
    count = int(raw)
    if not 1 <= count <= _MAX_VOLUME_STEPS:
        raise SystemActionError(f"Volume step count must be 1-{_MAX_VOLUME_STEPS}.")
    return count


def _do_volume(action: str, target: str) -> str:
    count = _volume_steps(target)
    key = _VOLUME_KEYS[action]
    for _ in range(count):
        _post_keys((key,))
    label = "up" if action == "volume_up" else "down"
    return f"Volume {label}" if count == 1 else f"Volume {label} by {count} steps"


def _do_mute(target: str) -> str:
    raw = str(target or "").strip().lower()
    if raw not in ("", "toggle"):
        raise SystemActionError("Mute does not take a target.")
    _post_keys(("mute",))
    return "Muted"


# ------------------------------------------------------------------------- lock
def _windows_lock() -> None:
    import ctypes

    if not ctypes.windll.user32.LockWorkStation():
        raise SystemActionError("Windows refused to lock the workstation.")


def _linux_lock() -> None:
    for args in (["loginctl", "lock-session"], ["xdg-screensaver", "lock"]):
        if _run_command(args):
            return
    raise SystemActionError("Could not lock the screen (loginctl and xdg-screensaver failed).")


def _do_lock(target: str) -> str:
    if str(target or "").strip():
        raise SystemActionError("Lock does not take a target.")
    plat = _platform()
    if plat == "win32":
        _windows_lock()
    elif plat.startswith("linux"):
        _linux_lock()
    else:
        raise SystemActionError("Locking the screen is not supported on this platform.")
    return "Screen locked"


# ---------------------------------------------------------------------- battery
def _format_battery(
    *,
    percent: int | None,
    ac: bool | None,
    charging: bool = False,
    no_battery: bool = False,
    full: bool = False,
) -> str:
    if no_battery:
        return "No battery detected"
    head = f"Battery {percent}%" if percent is not None else "Battery level unknown"
    if full:
        return f"{head}, fully charged"
    if charging:
        return f"{head}, charging"
    if ac is True:
        return f"{head}, plugged in"
    if ac is False:
        return f"{head}, on battery"
    return head


def _windows_battery_status() -> str:
    import ctypes
    from ctypes import wintypes

    class SYSTEM_POWER_STATUS(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", wintypes.BYTE),
            ("BatteryFlag", wintypes.BYTE),
            ("BatteryLifePercent", wintypes.BYTE),
            ("SystemStatusFlag", wintypes.BYTE),
            ("BatteryLifeTime", wintypes.DWORD),
            ("BatteryFullLifeTime", wintypes.DWORD),
        ]

    status = SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        raise SystemActionError("Windows could not read the battery status.")
    percent = None if int(status.BatteryLifePercent) == 255 else int(status.BatteryLifePercent)
    ac = {0: False, 1: True}.get(int(status.ACLineStatus))
    flag = int(status.BatteryFlag)
    return _format_battery(
        percent=percent,
        ac=ac,
        charging=bool(flag & 8) and not bool(flag & 128),
        no_battery=bool(flag & 128),
    )


def _linux_battery_status(root: str | os.PathLike[str] = "/sys/class/power_supply") -> str:
    base = Path(root)
    if not base.is_dir():
        raise SystemActionError("No battery information is available.")
    batteries: list[tuple[int | None, str]] = []
    mains_online: bool | None = None
    for node in sorted(base.iterdir(), key=lambda p: p.name):
        try:
            kind = (node / "type").read_text(encoding="utf-8", errors="replace").strip().lower()
        except Exception:
            kind = ""
        if kind == "battery" or node.name.upper().startswith("BAT"):
            try:
                cap = int((node / "capacity").read_text(encoding="utf-8", errors="replace").strip())
            except Exception:
                cap = None
            try:
                status = (node / "status").read_text(encoding="utf-8", errors="replace").strip().lower()
            except Exception:
                status = ""
            batteries.append((cap, status))
        elif kind in ("mains", "usb"):
            try:
                online = int((node / "online").read_text(encoding="utf-8", errors="replace").strip())
            except Exception:
                continue
            if online in (0, 1):
                mains_online = mains_online or online == 1
    if not batteries:
        if mains_online is True:
            return "On AC power; no battery detected"
        raise SystemActionError("No battery information is available.")
    caps = [cap for cap, _ in batteries if cap is not None]
    percent = round(sum(caps) / len(caps)) if len(caps) == len(batteries) else None
    statuses = {s for _, s in batteries if s}
    charging = "charging" in statuses
    full = bool(statuses) and statuses <= {"full"}
    ac = mains_online
    if ac is None:
        if charging or full:
            ac = True
        elif "discharging" in statuses:
            ac = False
    return _format_battery(percent=percent, ac=ac, charging=charging, full=full and not charging)


def _battery_status() -> str:
    plat = _platform()
    if plat == "win32":
        return _windows_battery_status()
    if plat.startswith("linux"):
        return _linux_battery_status()
    raise SystemActionError("Battery status is not supported on this platform.")


def _do_battery(target: str) -> str:
    if str(target or "").strip():
        raise SystemActionError("Battery status does not take a target.")
    return _battery_status()


# ---------------------------------------------------------------- window helpers
def _windows_list_windows() -> list[tuple[int, str]]:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    out: list[tuple[int, str]] = []

    def callback(hwnd, _lparam):
        try:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = int(user32.GetWindowTextLengthW(hwnd))
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = " ".join(buf.value.split())
            if title:
                out.append((int(hwnd), title))
        except Exception:
            pass
        return True

    user32.EnumWindows(WNDENUMPROC(callback), 0)
    return out


def _windows_active_window() -> int | None:
    import ctypes

    hwnd = int(ctypes.windll.user32.GetForegroundWindow() or 0)
    return hwnd or None


def _windows_show_window(handle, action: str) -> None:
    import ctypes

    user32 = ctypes.windll.user32
    hwnd = int(handle)
    if not user32.IsWindow(hwnd):
        raise SystemActionError("The target window no longer exists.")
    cmd = {"minimize": 6, "maximize": 3, "restore": 9}[action]  # SW_MINIMIZE / SW_MAXIMIZE / SW_RESTORE
    user32.ShowWindow(hwnd, cmd)
    if action in ("maximize", "restore"):
        try:
            user32.SetForegroundWindow(hwnd)
        except Exception:
            pass


def _windows_window_rect(handle) -> tuple[int, int, int, int]:
    import ctypes
    from ctypes import wintypes

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]

    rect = RECT()
    if not ctypes.windll.user32.GetWindowRect(int(handle), ctypes.byref(rect)):
        raise SystemActionError("Windows could not read the target window's position.")
    return (
        int(rect.left),
        int(rect.top),
        int(rect.right - rect.left),
        int(rect.bottom - rect.top),
    )


def _windows_move_window(handle, x: int, y: int, w: int, h: int) -> None:
    import ctypes

    if not ctypes.windll.user32.MoveWindow(int(handle), int(x), int(y), max(1, int(w)), max(1, int(h)), True):
        raise SystemActionError("Windows refused to move the target window.")


def _windows_monitors() -> list[tuple[int, int, int, int, bool]]:
    import ctypes
    from ctypes import wintypes

    try:
        from airdrive.core.act.windows import ensure_dpi_aware

        ensure_dpi_aware()
    except Exception:
        pass
    user32 = ctypes.windll.user32

    class RECT(ctypes.Structure):
        _fields_ = [
            ("left", wintypes.LONG),
            ("top", wintypes.LONG),
            ("right", wintypes.LONG),
            ("bottom", wintypes.LONG),
        ]

    class MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", RECT),
            ("rcWork", RECT),
            ("dwFlags", wintypes.DWORD),
            ("szDevice", wintypes.WCHAR * 32),
        ]

    MONITORENUMPROC = ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(RECT), wintypes.LPARAM
    )
    out: list[tuple[int, int, int, int, bool]] = []

    def callback(hmonitor, _hdc, _lprect, _lparam):
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(MONITORINFOEXW)
        if user32.GetMonitorInfoW(hmonitor, ctypes.byref(info)):
            r = info.rcWork
            w = int(r.right - r.left)
            h = int(r.bottom - r.top)
            if w > 0 and h > 0:
                out.append((int(r.left), int(r.top), w, h, bool(int(info.dwFlags) & 1)))
        return True

    user32.EnumDisplayMonitors(0, 0, MONITORENUMPROC(callback), 0)
    if not out:
        raise SystemActionError("Windows could not enumerate monitors.")
    return out


def _x11_display():
    if not os.environ.get("DISPLAY"):
        raise SystemActionError("Linux window actions require an X11 session (DISPLAY is not set).")
    try:
        from Xlib import display as xdisplay
    except Exception as exc:
        raise SystemActionError("python-xlib is required for Linux window actions.") from exc
    try:
        return xdisplay.Display()
    except Exception as exc:
        raise SystemActionError(f"Could not open the X11 display: {exc}") from exc


def _linux_active_window() -> int | None:
    disp = _x11_display()
    try:
        from Xlib import X

        root = disp.screen().root
        prop = root.get_full_property(disp.intern_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
        wid = int(prop.value[0]) if prop is not None and prop.value else 0
        return wid or None
    except SystemActionError:
        raise
    except Exception as exc:
        raise SystemActionError(f"Could not read the active X11 window: {exc}") from exc
    finally:
        try:
            disp.close()
        except Exception:
            pass


def _linux_list_windows() -> list[tuple[int, str]]:
    disp = _x11_display()
    try:
        from Xlib import X
        from Xlib import error as xerror

        root = disp.screen().root
        prop = root.get_full_property(disp.intern_atom("_NET_CLIENT_LIST"), X.AnyPropertyType)
        out: list[tuple[int, str]] = []
        for raw in (prop.value if prop is not None else []):
            wid = int(raw)
            win = disp.create_resource_object("window", wid)
            title = ""
            try:
                name_prop = win.get_full_property(disp.intern_atom("_NET_WM_NAME"), X.AnyPropertyType)
                if name_prop is not None and name_prop.value:
                    val = name_prop.value
                    if isinstance(val, (bytes, bytearray)):
                        title = bytes(val).decode("utf-8", "replace")
                    else:
                        title = str(val)
                if not title:
                    wm_name = win.get_wm_name()
                    if isinstance(wm_name, (bytes, bytearray)):
                        title = bytes(wm_name).decode("utf-8", "replace")
                    elif wm_name:
                        title = str(wm_name)
            except (xerror.XError, OSError, ValueError):
                title = ""
            title = " ".join(title.split())
            if title:
                out.append((wid, title))
        return out
    except SystemActionError:
        raise
    except Exception as exc:
        raise SystemActionError(f"Could not list X11 windows: {exc}") from exc
    finally:
        try:
            disp.close()
        except Exception:
            pass


def _linux_show_window(handle, action: str) -> None:
    disp = _x11_display()
    try:
        from Xlib import X, protocol

        wid = int(handle)
        win = disp.create_resource_object("window", wid)
        root = disp.screen().root
        mask = X.SubstructureRedirectMask | X.SubstructureNotifyMask
        if action == "minimize":
            event = protocol.event.ClientMessage(
                window=win,
                client_type=disp.intern_atom("WM_CHANGE_STATE"),
                data=(32, [X.IconicState, 0, 0, 0, 0]),
            )
            root.send_event(event, event_mask=mask)
        elif action in ("maximize", "restore"):
            state = 1 if action == "maximize" else 0  # _NET_WM_STATE_ADD / _REMOVE
            event = protocol.event.ClientMessage(
                window=win,
                client_type=disp.intern_atom("_NET_WM_STATE"),
                data=(
                    32,
                    [
                        state,
                        disp.intern_atom("_NET_WM_STATE_MAXIMIZED_VERT"),
                        disp.intern_atom("_NET_WM_STATE_MAXIMIZED_HORZ"),
                        2,
                        0,
                    ],
                ),
            )
            root.send_event(event, event_mask=mask)
            if action == "restore":
                win.map()
                active = protocol.event.ClientMessage(
                    window=win,
                    client_type=disp.intern_atom("_NET_ACTIVE_WINDOW"),
                    data=(32, [2, X.CurrentTime, 0, 0, 0]),
                )
                root.send_event(active, event_mask=mask)
        else:
            raise SystemActionError(f"Unsupported window action {action!r}.")
        disp.sync()
    except SystemActionError:
        raise
    except Exception as exc:
        raise SystemActionError(f"Could not {action} the X11 window: {exc}") from exc
    finally:
        try:
            disp.close()
        except Exception:
            pass


def _linux_window_rect(handle) -> tuple[int, int, int, int]:
    disp = _x11_display()
    try:
        win = disp.create_resource_object("window", int(handle))
        root = disp.screen().root
        geom = win.get_geometry()
        pos = root.translate_coords(win, 0, 0)
        return int(pos.x), int(pos.y), int(geom.width), int(geom.height)
    except SystemActionError:
        raise
    except Exception as exc:
        raise SystemActionError(f"Could not read the X11 window geometry: {exc}") from exc
    finally:
        try:
            disp.close()
        except Exception:
            pass


def _linux_move_window(handle, x: int, y: int, w: int, h: int) -> None:
    disp = _x11_display()
    try:
        from Xlib import X, protocol

        win = disp.create_resource_object("window", int(handle))
        root = disp.screen().root
        # _NET_MOVERESIZE_WINDOW: NorthWest gravity, x/y/w/h flags, pager source.
        flags = 1 | 0xF00 | (2 << 12)
        event = protocol.event.ClientMessage(
            window=win,
            client_type=disp.intern_atom("_NET_MOVERESIZE_WINDOW"),
            data=(32, [flags, int(x), int(y), max(1, int(w)), max(1, int(h))]),
        )
        root.send_event(
            event, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask
        )
        disp.sync()
    except SystemActionError:
        raise
    except Exception as exc:
        raise SystemActionError(f"Could not move the X11 window: {exc}") from exc
    finally:
        try:
            disp.close()
        except Exception:
            pass


def _linux_monitors() -> list[tuple[int, int, int, int, bool]]:
    text = _run_capture(["xrandr", "--listmonitors"])
    monitors: list[tuple[int, int, int, int, bool]] = []
    for line in text.splitlines():
        match = re.search(r"(\d+)/\d+x(\d+)/\d+\+(-?\d+)\+(-?\d+)", line)
        if not match:
            continue
        width, height, x, y = (int(g) for g in match.groups())
        if width > 0 and height > 0:
            monitors.append((x, y, width, height, "+*" in line))
    if not monitors:
        disp = _x11_display()
        try:
            screen = disp.screen()
            w, h = int(screen.width_in_pixels), int(screen.height_in_pixels)
            if w <= 0 or h <= 0:
                raise SystemActionError("The X11 display has no usable monitors.")
            monitors = [(0, 0, w, h, True)]
        finally:
            try:
                disp.close()
            except Exception:
                pass
    if len(monitors) == 1 and not monitors[0][4]:
        monitors[0] = (*monitors[0][:4], True)
    return monitors


# Platform-neutral dispatching helpers (each is fakeable in tests).
def _monitors() -> list[tuple[int, int, int, int, bool]]:
    plat = _platform()
    if plat == "win32":
        return _windows_monitors()
    if plat.startswith("linux"):
        return _linux_monitors()
    raise SystemActionError("Window management is not supported on this platform.")


def _list_windows() -> list[tuple[object, str]]:
    plat = _platform()
    if plat == "win32":
        return _windows_list_windows()
    if plat.startswith("linux"):
        return _linux_list_windows()
    raise SystemActionError("Window management is not supported on this platform.")


def _active_window():
    plat = _platform()
    if plat == "win32":
        return _windows_active_window()
    if plat.startswith("linux"):
        return _linux_active_window()
    raise SystemActionError("Window management is not supported on this platform.")


def _show_window(handle, action: str) -> None:
    plat = _platform()
    if plat == "win32":
        _windows_show_window(handle, action)
        return
    if plat.startswith("linux"):
        _linux_show_window(handle, action)
        return
    raise SystemActionError("Window management is not supported on this platform.")


def _window_rect(handle) -> tuple[int, int, int, int]:
    plat = _platform()
    if plat == "win32":
        return _windows_window_rect(handle)
    if plat.startswith("linux"):
        return _linux_window_rect(handle)
    raise SystemActionError("Window management is not supported on this platform.")


def _move_window_to(handle, x: int, y: int, w: int, h: int) -> None:
    plat = _platform()
    if plat == "win32":
        _windows_move_window(handle, x, y, w, h)
        return
    if plat.startswith("linux"):
        _linux_move_window(handle, x, y, w, h)
        return
    raise SystemActionError("Window management is not supported on this platform.")


# ------------------------------------------------------------- window operations
def _resolve_window(target: str):
    """Active window for empty target, or the unique window whose title matches."""
    raw = " ".join(str(target or "").split())
    if not raw:
        handle = _active_window()
        if handle is None or handle == 0:
            raise SystemActionError("No active window is available.")
        return handle
    if len(raw) > _MAX_WINDOW_TARGET:
        raise SystemActionError("Window name is too long.")
    wanted = raw.casefold()
    matches: dict[object, str] = {}
    for handle, title in _list_windows():
        clean = " ".join(str(title or "").split())
        if wanted and wanted in clean.casefold():
            matches.setdefault(handle, clean)
    if not matches:
        raise SystemActionError(f'No window matching "{raw}" was found.')
    if len(matches) > 1:
        raise SystemActionError(f'More than one window matches "{raw}".')
    return next(iter(matches))


def _do_window_action(action: str, target: str) -> str:
    handle = _resolve_window(target)
    _show_window(handle, action)
    return {"minimize": "Window minimized", "maximize": "Window maximized", "restore": "Window restored"}[action]


def _do_switch_window(target: str) -> str:
    raw = str(target or "").strip().lower()
    if raw in ("", "next", "forward", "other", "another"):
        previous = False
    elif raw in ("previous", "prev", "back", "last"):
        previous = True
    else:
        raise SystemActionError(f"Unsupported window switch target {target!r}.")
    if _platform() == "darwin":
        combo = "cmd+shift+tab" if previous else "cmd+tab"
    else:
        combo = "alt+shift+tab" if previous else "alt+tab"
    _post_keys(combo)
    return "Switched to the previous window" if previous else "Switched to the next window"


def _sorted_monitors() -> list[tuple[int, int, int, int, bool]]:
    monitors = [tuple(m) for m in _monitors()]
    cleaned = [
        (int(m[0]), int(m[1]), int(m[2]), int(m[3]), bool(m[4]) if len(m) > 4 else False)
        for m in monitors
        if int(m[2]) > 0 and int(m[3]) > 0
    ]
    if not cleaned:
        raise SystemActionError("No usable monitors were found.")
    return sorted(cleaned, key=lambda m: (m[0], m[1]))


def _overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left = max(ax, bx)
    right = min(ax + aw, bx + bw)
    top = max(ay, by)
    bottom = min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0
    return (right - left) * (bottom - top)


def _monitor_index_for_rect(
    monitors: list[tuple[int, int, int, int, bool]], rect: tuple[int, int, int, int]
) -> int | None:
    areas = [_overlap_area(rect, m[:4]) for m in monitors]
    best = max(areas) if areas else 0
    if best <= 0:
        return None
    winners = [i for i, area in enumerate(areas) if area == best]
    if len(winners) != 1:
        return None
    return winners[0]


def _primary_index(monitors: list[tuple[int, int, int, int, bool]]) -> int | None:
    primaries = [i for i, m in enumerate(monitors) if m[4]]
    if len(primaries) == 1:
        return primaries[0]
    return None


def _do_move_window(target: str) -> str:
    side = str(target or "").strip().lower()
    if side not in _MOVE_SIDES:
        raise SystemActionError(f"Unsupported window move target {target!r}.")
    handle = _resolve_window("")
    rect = _window_rect(handle)
    monitors = _sorted_monitors()
    idx = _monitor_index_for_rect(monitors, rect)
    if idx is None:
        idx = _primary_index(monitors)
    if idx is None:
        raise SystemActionError("Could not determine which monitor the active window is on.")
    mx, my, mw, mh = monitors[idx][:4]
    half_w, half_h = max(1, mw // 2), max(1, mh // 2)
    if side == "left":
        x, y, w, h = mx, my, half_w, mh
    elif side == "right":
        x, y, w, h = mx + half_w, my, max(1, mw - half_w), mh
    elif side == "top":
        x, y, w, h = mx, my, mw, half_h
    else:
        x, y, w, h = mx, my + half_h, mw, max(1, mh - half_h)
    _move_window_to(handle, x, y, w, h)
    return f"Window moved to the {side} half of the screen"


_MONITOR_ORDINALS = {
    "first": "1",
    "1st": "1",
    "second": "2",
    "2nd": "2",
    "third": "3",
    "3rd": "3",
    "fourth": "4",
    "4th": "4",
    "fifth": "5",
    "5th": "5",
    "sixth": "6",
    "6th": "6",
    "seventh": "7",
    "7th": "7",
    "eighth": "8",
    "8th": "8",
    "ninth": "9",
    "9th": "9",
    "tenth": "10",
    "10th": "10",
}

_MONITOR_WORDS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}

_MONITOR_ALIASES = {
    "primary": "primary",
    "main": "primary",
    "next": "next",
    "other": "next",
    "another": "next",
    "previous": "previous",
    "prev": "previous",
    "last": "previous",
    "left": "left",
    "right": "right",
}


def _normalize_monitor_spec(target: str) -> str:
    raw = " ".join(str(target or "").casefold().replace("-", " ").split())
    raw = re.sub(r"^(?:the\s+|monitor\s+|screen\s+|display\s+)+", "", raw).strip()
    raw = re.sub(r"^(?:the\s+)+", "", raw).strip()
    raw = re.sub(r"\s+(?:monitor|screen|display)$", "", raw).strip()
    if raw in _MONITOR_ALIASES:
        return _MONITOR_ALIASES[raw]
    if raw in _MONITOR_ORDINALS:
        return _MONITOR_ORDINALS[raw]
    if raw in _MONITOR_WORDS:
        return _MONITOR_WORDS[raw]
    if re.fullmatch(r"\d{1,2}", raw):
        num = int(raw)
        if 1 <= num <= 16:
            return str(num)
    raise SystemActionError(f"Unsupported monitor target {target!r}.")


def _do_move_to_monitor(target: str) -> str:
    spec = _normalize_monitor_spec(target)
    monitors = _sorted_monitors()
    handle = _resolve_window("")
    rect = _window_rect(handle)
    current = _monitor_index_for_rect(monitors, rect)
    if spec.isdigit():
        idx = int(spec) - 1
        if not 0 <= idx < len(monitors):
            raise SystemActionError(
                f"Monitor {spec} is not available ({len(monitors)} monitor(s) connected)."
            )
    elif spec == "primary":
        idx = _primary_index(monitors)
        if idx is None:
            raise SystemActionError("Could not determine the primary monitor.")
    elif spec in ("next", "previous"):
        if len(monitors) < 2:
            raise SystemActionError("Only one monitor is available.")
        if current is None:
            raise SystemActionError("Could not determine which monitor the active window is on.")
        idx = (current + (1 if spec == "next" else -1)) % len(monitors)
    elif spec == "left":
        if len(monitors) < 2:
            raise SystemActionError("Only one monitor is available.")
        idx = 0
    elif spec == "right":
        if len(monitors) < 2:
            raise SystemActionError("Only one monitor is available.")
        idx = len(monitors) - 1
    else:
        raise SystemActionError(f"Unsupported monitor target {target!r}.")
    tx, ty, tw, th = monitors[idx][:4]
    w = min(max(1, int(rect[2])), tw)
    h = min(max(1, int(rect[3])), th)
    x = tx + (tw - w) // 2
    y = ty + (th - h) // 2
    _move_window_to(handle, x, y, w, h)
    if spec.isdigit():
        return f"Window moved to monitor {idx + 1}"
    return f"Window moved to the {spec} monitor"


# ------------------------------------------------------------------- dispatch
_HANDLERS = {
    "volume_up": lambda target: _do_volume("volume_up", target),
    "volume_down": lambda target: _do_volume("volume_down", target),
    "mute": _do_mute,
    "lock": _do_lock,
    "battery": _do_battery,
    "minimize": lambda target: _do_window_action("minimize", target),
    "maximize": lambda target: _do_window_action("maximize", target),
    "restore": lambda target: _do_window_action("restore", target),
    "switch_window": _do_switch_window,
    "move_window": _do_move_window,
    "move_to_monitor": _do_move_to_monitor,
}


def perform(action: str, target: str = "") -> str:
    """Perform one allow-listed system action or raise ``RuntimeError``."""
    name = str(action or "").strip().lower()
    handler = _HANDLERS.get(name)
    if handler is None:
        raise SystemActionError(f"Unsupported system action {action!r}.")
    if not isinstance(target, str):
        target = str(target if target is not None else "")
    try:
        return handler(target)
    except SystemActionError:
        raise
    except Exception as exc:
        raise SystemActionError(f"System action {name!r} failed: {exc}") from exc
