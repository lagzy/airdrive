"""Black out sensitive application windows before frames are gated/encoded.

Password managers and other configured apps must never appear in a captured
frame sent to a model or written to a run log. On Windows and Linux (X11) we
enumerate top-level windows, match configured app/process names, and paint
their intersection with the captured display black. AirDrive's own X11 windows
are also masked by PID because X11 has no equivalent of Windows' display
affinity capture exclusion.

Enumeration is cached for roughly a second and fails closed: if sensitive apps
are configured and enumeration fails, CaptureError is raised so no unmasked
frame is ever delivered.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterable

from PIL import Image, ImageDraw

from ..types import DisplayGeometry
from .backends import CaptureError

DEFAULT_TTL_S = 1.0


@dataclass(frozen=True)
class WindowRect:
    """One top-level window in global desktop coordinates (platform pixel/point units)."""

    app: str
    x: int
    y: int
    width: int
    height: int
    pid: int = 0
    title: str = ""
    aliases: tuple[str, ...] = ()


def _normalize_name(name: str) -> str:
    text = str(name or "").strip().lower()
    if not text:
        return ""
    # Process paths/executables -> base name without .exe.
    text = text.replace("\\", "/").rsplit("/", 1)[-1]
    if text.endswith(".exe"):
        text = text[:-4]
    return text.strip()


def _x11_root_position(win, root) -> tuple[int, int]:
    """Absolute root coordinates of a window by walking its parent chain."""
    x = 0
    y = 0
    current = win
    for _ in range(64):
        if current is None or int(current.id) == int(root.id):
            break
        try:
            geom = current.get_geometry()
        except Exception:
            break
        x += int(geom.x)
        y += int(geom.y)
        try:
            parent = current.query_tree().parent
        except Exception:
            break
        if parent is None or int(parent.id) == int(current.id):
            break
        current = parent
    return x, y


def _enumerate_windows_win() -> list[WindowRect]:
    """Enumerate visible top-level Windows windows with their process name."""
    from .._win32 import ensure_dpi_aware

    ensure_dpi_aware()
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    user32.EnumWindows.argtypes = [enum_proc, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    dwmapi = None
    try:
        dwmapi = ctypes.WinDLL("dwmapi")
        dwmapi.DwmGetWindowAttribute.argtypes = [
            wintypes.HWND,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
    except Exception:
        dwmapi = None

    process_names: dict[int, tuple[str, str]] = {}

    def _process_name(pid: int) -> tuple[str, str]:
        if pid in process_names:
            return process_names[pid]
        base = stem = ""
        handle = kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if handle:
            try:
                buf = ctypes.create_unicode_buffer(1024)
                size = wintypes.DWORD(len(buf))
                if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                    base = os.path.basename(buf.value)
                    stem = base[:-4] if base.lower().endswith(".exe") else base
            except Exception:
                pass
            finally:
                try:
                    kernel32.CloseHandle(handle)
                except Exception:
                    pass
        process_names[pid] = (base, stem)
        return base, stem

    def _cloaked(hwnd) -> bool:
        if dwmapi is None:
            return False
        value = wintypes.DWORD(0)
        try:
            result = dwmapi.DwmGetWindowAttribute(
                hwnd, 14, ctypes.byref(value), ctypes.sizeof(value)  # DWMWA_CLOAKED
            )
            return result == 0 and bool(value.value)
        except Exception:
            return False

    found: list[WindowRect] = []

    def collect(hwnd, _lparam):
        try:
            if not user32.IsWindowVisible(hwnd):
                return True
            if user32.IsIconic(hwnd):
                return True
            if _cloaked(hwnd):
                return True
            rect = wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            width = int(rect.right - rect.left)
            height = int(rect.bottom - rect.top)
            if width <= 0 or height <= 0:
                return True
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            pid_value = int(pid.value)
            exe, stem = _process_name(pid_value) if pid_value else ("", "")
            cls_buf = ctypes.create_unicode_buffer(256)
            cls = ""
            if user32.GetClassNameW(hwnd, cls_buf, len(cls_buf)):
                cls = cls_buf.value
            title_buf = ctypes.create_unicode_buffer(512)
            title = ""
            if user32.GetWindowTextW(hwnd, title_buf, len(title_buf)):
                title = title_buf.value
            app = exe or cls
            aliases = tuple(a for a in (stem, cls) if a)
            found.append(
                WindowRect(
                    app=app,
                    x=int(rect.left),
                    y=int(rect.top),
                    width=width,
                    height=height,
                    pid=pid_value,
                    title=title,
                    aliases=aliases,
                )
            )
        except Exception:
            pass
        return True

    callback = enum_proc(collect)
    if not user32.EnumWindows(callback, 0):
        err = ctypes.get_last_error()
        raise OSError(err, "EnumWindows failed")
    return found


def _enumerate_windows_x11() -> list[WindowRect]:
    """Enumerate mapped X11 top-level windows, including AirDrive's own."""
    if not os.environ.get("DISPLAY"):
        raise RuntimeError("DISPLAY is not set")
    try:
        from Xlib import X, display as xdisplay
    except Exception as exc:
        raise RuntimeError("python-xlib is required for X11 window enumeration") from exc
    try:
        disp = xdisplay.Display()
    except Exception as exc:
        raise RuntimeError(f"Could not open X11 display: {exc}") from exc
    try:
        root = disp.screen().root
        atom = disp.intern_atom
        prop_type = X.AnyPropertyType
        viewable = getattr(X, "IsViewable", 2)
        ids: list[int] = []
        for atom_name in ("_NET_CLIENT_LIST_STACKING", "_NET_CLIENT_LIST"):
            try:
                prop = root.get_full_property(atom(atom_name), prop_type)
            except Exception:
                prop = None
            if prop is not None and prop.value:
                ids.extend(int(v) for v in prop.value)
                if ids:
                    break
        # Root children catch override-redirect/our own windows not in the WM list.
        try:
            for child in root.query_tree().children:
                ids.append(int(child.id))
        except Exception:
            pass

        found: list[WindowRect] = []
        seen: set[int] = set()
        for wid in ids:
            if wid in seen:
                continue
            seen.add(wid)
            try:
                win = disp.create_resource_object("window", wid)
                attrs = win.get_attributes()
                if int(attrs.map_state) != int(viewable):
                    continue
                geom = win.get_geometry()
                width = int(geom.width)
                height = int(geom.height)
                if width <= 0 or height <= 0:
                    continue
                x, y = _x11_root_position(win, root)
                try:
                    ext = win.get_full_property(atom("_NET_FRAME_EXTENTS"), prop_type)
                    if ext is not None and len(ext.value) >= 4:
                        left, right, top, bottom = (int(v) for v in list(ext.value)[:4])
                        x -= left
                        y -= top
                        width += left + right
                        height += top + bottom
                except Exception:
                    pass
                pid = 0
                try:
                    pid_prop = win.get_full_property(atom("_NET_WM_PID"), prop_type)
                    if pid_prop is not None and pid_prop.value:
                        pid = int(pid_prop.value[0])
                except Exception:
                    pid = 0
                names: list[str] = []
                try:
                    wm_class = win.get_wm_class()
                    if wm_class:
                        names.extend(str(v) for v in wm_class if v)
                except Exception:
                    pass
                if pid:
                    try:
                        with open(f"/proc/{pid}/comm", encoding="utf-8", errors="replace") as fh:
                            comm = fh.read().strip()
                        if comm:
                            names.append(comm)
                    except Exception:
                        pass
                    try:
                        exe = os.path.basename(os.readlink(f"/proc/{pid}/exe"))
                        if exe:
                            names.append(exe)
                    except Exception:
                        pass
                app = names[0] if names else ""
                aliases = tuple(dict.fromkeys(names[1:]))
                found.append(
                    WindowRect(
                        app=app,
                        x=int(x),
                        y=int(y),
                        width=width,
                        height=height,
                        pid=pid,
                        aliases=aliases,
                    )
                )
            except Exception:
                continue
        return found
    finally:
        try:
            disp.close()
        except Exception:
            pass


def _enumerate_windows_quartz() -> list[WindowRect]:
    """Enumerate on-screen normal windows on macOS (Quartz global bounds)."""
    try:
        import Quartz
    except Exception as exc:
        raise RuntimeError("Quartz is required for macOS window enumeration") from exc
    options = int(
        getattr(Quartz, "kCGWindowListOptionOnScreenOnly", 1)
        | getattr(Quartz, "kCGWindowListExcludeDesktopElements", 16)
    )
    infos = Quartz.CGWindowListCopyWindowInfo(options, getattr(Quartz, "kCGNullWindowID", 0)) or []
    found: list[WindowRect] = []
    for info in infos:
        try:
            layer = int(info.get("kCGWindowLayer", 0) or 0)
            if layer != 0:
                continue
            bounds = info.get("kCGWindowBounds") or {}
            x = int(round(float(bounds.get("X", 0))))
            y = int(round(float(bounds.get("Y", 0))))
            width = int(round(float(bounds.get("Width", 0))))
            height = int(round(float(bounds.get("Height", 0))))
            if width <= 0 or height <= 0:
                continue
            owner = str(info.get("kCGWindowOwnerName", "") or "")
            pid = int(info.get("kCGWindowOwnerPID", 0) or 0)
            title = str(info.get("kCGWindowName", "") or "")
            found.append(
                WindowRect(
                    app=owner,
                    x=x,
                    y=y,
                    width=width,
                    height=height,
                    pid=pid,
                    title=title,
                )
            )
        except Exception:
            continue
    return found


def _enumerate_platform_windows() -> list[WindowRect]:
    if sys.platform == "win32":
        return _enumerate_windows_win()
    if sys.platform.startswith("linux"):
        return _enumerate_windows_x11()
    if sys.platform == "darwin":
        return _enumerate_windows_quartz()
    raise RuntimeError(f"window enumeration is unsupported on {sys.platform}")


def _map_rect(rect: WindowRect, display: DisplayGeometry, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """Map a global window rect into the captured image, clipped to it."""
    img_w, img_h = int(size[0]), int(size[1])
    if img_w <= 0 or img_h <= 0 or display.width_pt <= 0 or display.height_pt <= 0:
        return None
    sx = img_w / float(display.width_pt)
    sy = img_h / float(display.height_pt)
    x0f = (rect.x - display.x) * sx
    y0f = (rect.y - display.y) * sy
    x1f = (rect.x + rect.width - display.x) * sx
    y1f = (rect.y + rect.height - display.y) * sy
    x0 = max(0, min(img_w, int(math.floor(x0f))))
    y0 = max(0, min(img_h, int(math.floor(y0f))))
    x1 = max(0, min(img_w, int(math.ceil(x1f))))
    y1 = max(0, min(img_h, int(math.ceil(y1f))))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


class WindowMasker:
    """Mask configured sensitive app windows (and own X11 windows) black.

    `mask(img, display)` returns the image with all matching window rectangles
    filled black. Enumeration is cached for `ttl` seconds. If sensitive apps
    are configured and enumeration fails, CaptureError is raised (fail closed).
    """

    def __init__(
        self,
        apps: Iterable[str] | None = None,
        *,
        ttl: float = DEFAULT_TTL_S,
        enumerator: Callable[[], list[WindowRect]] | None = None,
        own_pid: int | None = None,
        include_own_pid: bool | None = None,
    ) -> None:
        self.apps = tuple(str(app).strip() for app in (apps or ()) if str(app).strip())
        self._app_set = frozenset(n for n in (_normalize_name(app) for app in self.apps) if n)
        self.ttl = max(0.0, float(ttl))
        self._enumerator = enumerator
        self.own_pid = os.getpid() if own_pid is None else int(own_pid)
        if include_own_pid is None:
            include_own_pid = sys.platform.startswith("linux")
        self.include_own_pid = bool(include_own_pid)
        self._lock = threading.Lock()
        self._cached: list[WindowRect] | None = None
        self._cached_at = 0.0

    def _matches(self, rect: WindowRect) -> bool:
        if self.include_own_pid and rect.pid and int(rect.pid) == self.own_pid:
            return True
        if not self._app_set:
            return False
        candidates = (rect.app, *rect.aliases)
        for candidate in candidates:
            if _normalize_name(candidate) in self._app_set:
                return True
        return False

    def _enumerate(self) -> list[WindowRect]:
        fn = self._enumerator or _enumerate_platform_windows
        windows = fn()
        return list(windows or [])

    def _rects(self) -> list[WindowRect]:
        now = time.monotonic()
        with self._lock:
            if self._cached is not None and (now - self._cached_at) < self.ttl:
                return self._cached
        try:
            windows = self._enumerate()
        except Exception as exc:
            if self._app_set:
                # Fail closed: never deliver a frame when configured sensitive
                # windows could not be enumerated.
                raise CaptureError(f"sensitive window masking failed: {exc}") from exc
            windows = []
        matched = [rect for rect in windows if self._matches(rect)]
        with self._lock:
            self._cached = matched
            self._cached_at = time.monotonic()
        return matched

    def invalidate(self) -> None:
        with self._lock:
            self._cached = None
            self._cached_at = 0.0

    def mask(self, img: Image.Image, display: DisplayGeometry) -> Image.Image:
        """Return `img` with matching sensitive window regions filled black."""
        rects = self._rects()
        if not rects:
            return img
        boxes = []
        for rect in rects:
            box = _map_rect(rect, display, img.size)
            if box is not None:
                boxes.append(box)
        if not boxes:
            return img
        out = img.copy()
        draw = ImageDraw.Draw(out)
        fill = (0, 0, 0, 255) if out.mode == "RGBA" else (0, 0, 0)
        for x0, y0, x1, y1 in boxes:
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=fill)
        return out


def make_masker(cfg) -> WindowMasker | None:
    """Build a WindowMasker from config, or None when masking is disabled/unneeded."""
    if not getattr(cfg, "mask_sensitive_windows", True):
        return None
    apps = list(getattr(cfg, "sensitive_window_apps", None) or [])
    # On X11 AirDrive's own windows are masked by PID even with no configured apps.
    if not apps and not sys.platform.startswith("linux"):
        return None
    return WindowMasker(apps)
