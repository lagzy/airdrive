"""Accessibility control lookup for deterministic pointing (Windows + Linux).

AirDrive's OCR can read painted labels, but taskbar icons and some app
controls have no on-screen text (for example Chrome's pinned taskbar button,
whose UIA name is localized while its AutomationId is ``Appid: Chrome``).
This module runs `uiautomation` on a dedicated daemon thread on Windows,
inspects the taskbar and foreground window, and returns one unambiguous
control in capture-frame pixels. Matching follows OpenSky's rule: exact name
or AutomationId first; duplicate matches are refused rather than guessed.

On Linux, `LinuxAtspiResolver` queries the active window through AT-SPI2 via
the system Python helper (`linux_atspi.py`) when `pyatspi` is installed, and
callers fall back to Tesseract OCR when it is not.
"""
from __future__ import annotations

import asyncio
import difflib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .core._win32 import ensure_dpi_aware
from .core.act.mapping import display_bounds, frame_to_screen, frame_to_screen_rect, screen_to_frame_rect

__all__ = ["UiaTarget", "UiaResolver", "LinuxAtspiResolver", "make_resolver", "match_controls"]

_SUPPORTED_TYPES = {
    "ButtonControl",
    "HyperlinkControl",
    "ListItemControl",
    "TabItemControl",
    "MenuItemControl",
    "CheckBoxControl",
    "RadioButtonControl",
    "SplitButtonControl",
    "TreeItemControl",
    "EditControl",
    "ComboBoxControl",
    "DataItemControl",
    "ImageControl",
    "TextControl",
    "CustomControl",
    "SliderControl",
    "SpinnerControl",
    "ThumbControl",
    "HeaderItemControl",
    "MenuBarControl",
    "ToolBarControl",
    "TreeControl",
    "ListControl",
    "TabControl",
    "DocumentControl",
    "GroupControl",
}
_SUFFIX = re.compile(r" (?:button|tab|link|icon|app|application|shortcut|item)$")
_EXCLUDED_LINUX_ROLES = {"application", "frame", "window", "unknown"}
_SUPPORTED_LINUX_ROLES = {
    "push button", "button", "link", "label", "text", "entry", "edit",
    "list item", "menu item", "check box", "radio button", "toggle button",
    "page tab", "tab", "combo box", "table cell", "tree item", "icon",
}
_FOCUS_VERIFY_WAIT_S = 0.14
_FOCUS_POLL_S = 0.015
_COORD_TEXT = re.compile(r"^\s*\(\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*\)\s*$")
_COORD_SKIP_TYPES = frozenset(
    {
        "GroupControl",
        "DocumentControl",
        "TreeControl",
        "ListControl",
        "TabControl",
        "MenuBarControl",
        "ToolBarControl",
    }
)


@dataclass(frozen=True)
class UiaTarget:
    """A located UI Automation control in screenshot-frame coordinates."""

    text: str
    x: float
    y: float
    w: float
    h: float
    automation_id: str = ""
    control_type: str = ""
    score: float = 0.0
    screen_x: float = 0.0
    screen_y: float = 0.0
    screen_w: float = 0.0
    screen_h: float = 0.0
    source: str = "uia"
    enabled: bool = True
    focused: bool = False
    help: str = ""
    description: str = ""
    password: bool = False

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h


def _norm(text: Any) -> str:
    s = str(text or "").casefold()
    return " ".join("".join(ch if ch.isalnum() else " " for ch in s).split())


def _target_names(target: str) -> set[str]:
    full = _norm(target)
    if full.startswith("the "):
        full = full[4:].strip()
    names = {full} if full else set()
    cur = full
    for _ in range(2):
        nxt = _SUFFIX.sub("", cur).strip()
        if nxt and nxt != cur:
            names.add(nxt)
            cur = nxt
        else:
            break
    return names


def _score(name: str, automation_id: str, names: set[str], target_norm: str, tokens: list[str]) -> float:
    cname = _norm(name)
    aid = _norm(automation_id)
    aid_core = re.sub(r"^appid ", "", aid).strip()
    if not names:
        return 0.0
    if cname and cname in names:
        return 100.0
    if aid_core and aid_core in names:
        return 98.0
    if aid and aid in names:
        return 97.0
    if not tokens:
        return 0.0
    ctokens = set(cname.split())
    if ctokens and all(t in ctokens for t in tokens):
        return 75.0 + 10.0 * (len(tokens) / max(1, len(ctokens)))
    atokens = set(aid.split()) | set(aid_core.split())
    if atokens and all(t in atokens for t in tokens):
        return 65.0
    if target_norm and len(target_norm) >= 4 and aid:
        if target_norm in aid or any(len(t) >= 5 and t in aid for t in tokens):
            return 52.0
    # STT near-misses for app names: "enge" -> "Edge" ("msedge" contains
    # "edge"). Every target token must fuzzily match a candidate token or
    # substring; ambiguous matches are still refused by the caller.
    if tokens and all(len(t) >= 3 for t in tokens):
        cset = ctokens | atokens
        ratios: list[float] = []
        for t in tokens:
            best = 0.0
            for ct in cset:
                if not ct:
                    continue
                r = difflib.SequenceMatcher(None, t, ct).ratio()
                if r > best:
                    best = r
                if len(ct) > len(t):
                    for length in (len(t) - 1, len(t), len(t) + 1):
                        if 2 <= length < len(ct):
                            for i in range(len(ct) - length + 1):
                                rr = difflib.SequenceMatcher(None, t, ct[i : i + length]).ratio()
                                if rr > best:
                                    best = rr
            if best < 0.74:
                return 0.0
            ratios.append(best)
        return 60.0 + 15.0 * (sum(ratios) / len(ratios))
    return 0.0


def rank_controls(
    controls: list[dict[str, Any]],
    target: str,
    *,
    display: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
) -> list[tuple[float, UiaTarget]]:
    """Rank visible UIA controls matching ``target`` (best first).

    Duplicate wrappers with the same rectangle and identity are collapsed; a
    caller that needs one unambiguous hit checks that only one remains at the
    top score.
    """
    bounds = display_bounds(display)
    try:
        fw, fh = float(frame_w), float(frame_h)
    except (TypeError, ValueError):
        return []
    if bounds is None or not (math.isfinite(fw) and math.isfinite(fh)) or fw <= 0 or fh <= 0:
        return []
    dx, dy, dw, dh = bounds
    names = _target_names(target)
    # Match using the shortest accepted form so "the Chrome icon" / "Edge
    # icon" test tokens ["chrome"] / ["edge"], not ["chrome", "icon"].
    target_norm = min(names, key=len) if names else _norm(target)
    tokens = target_norm.split()
    if not names or not tokens:
        return []

    best_by_key: dict[tuple[Any, ...], tuple[float, UiaTarget]] = {}
    for c in controls:
        if not isinstance(c, dict):
            continue
        try:
            x, y, w, h = (float(c.get(k, 0.0)) for k in ("x", "y", "w", "h"))
        except (TypeError, ValueError):
            continue
        if w <= 2.0 or h <= 2.0:
            continue
        if c.get("offscreen"):
            continue
        enabled = c.get("is_enabled", c.get("enabled", True))
        if enabled is not None and not bool(enabled):
            # Never arm a control UIA says is disabled.
            continue
        focused = bool(c.get("focused", c.get("focus", False)))
        cx, cy = x + w / 2.0, y + h / 2.0
        # Half-open display bounds (negative origins on secondary monitors are
        # ordinary offsets); controls centred outside the selected display are
        # ignored even if their rectangle touches its edge.
        if not (dx <= cx < dx + dw and dy <= cy < dy + dh):
            continue
        name = str(c.get("name", ""))
        aid = str(c.get("automation_id", ""))
        s = _score(name, aid, names, target_norm, tokens)
        if s < 50.0:
            # Help text / description can label icon-only or custom controls.
            for meta, cap in ((str(c.get("help", "") or ""), 82.0), (str(c.get("description", "") or ""), 76.0)):
                if not meta:
                    continue
                ms = _score(meta, aid, names, target_norm, tokens)
                if ms > 0:
                    s = max(s, min(cap, ms * 0.82))
        if s < 50.0:
            continue
        if focused:
            s += 2.0
        key = (
            round(x),
            round(y),
            round(w),
            round(h),
            aid,
        )
        prev = best_by_key.get(key)
        if prev is not None and prev[0] >= s:
            continue
        sx, sy, sw, sh = x, y, w, h
        frame_rect = screen_to_frame_rect((sx, sy, sw, sh), bounds, fw, fh)
        if frame_rect is None:
            continue
        fx, fy, fw_px, fh_px = frame_rect
        best_by_key[key] = (
            s,
            UiaTarget(
                text=name or target,
                x=fx,
                y=fy,
                w=fw_px,
                h=fh_px,
                automation_id=aid,
                control_type=str(c.get("control_type", "")),
                score=s,
                screen_x=sx,
                screen_y=sy,
                screen_w=sw,
                screen_h=sh,
                enabled=True,
                focused=focused,
                help=str(c.get("help", "") or ""),
                description=str(c.get("description", "") or ""),
                password=bool(c.get("password", c.get("is_password", False))),
            ),
        )
    ranked = sorted(best_by_key.values(), key=lambda pair: pair[0], reverse=True)
    return ranked


# ---------------------------------------------------------------- focus refs
def _ref_get(ref: Any, *names: str) -> Any:
    if ref is None:
        return None
    if isinstance(ref, Mapping):
        for name in names:
            if name in ref and ref[name] is not None:
                return ref[name]
    for name in names:
        try:
            value = getattr(ref, name, None)
        except Exception:
            value = None
        if value is not None:
            return value
    return None


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def ref_fields(ref: Any) -> dict[str, Any] | None:
    """Normalize a mapping/object control reference (frame-space rect)."""
    if ref is None:
        return None
    aid = str(_ref_get(ref, "automation_id", "automationId") or "")
    text = str(_ref_get(ref, "text", "name", "label") or "")
    ctype = str(_ref_get(ref, "control_type", "controlType", "role") or "")
    source = str(_ref_get(ref, "source", "kind") or "")
    x = _opt_float(_ref_get(ref, "x"))
    y = _opt_float(_ref_get(ref, "y"))
    w = _opt_float(_ref_get(ref, "w", "width"))
    h = _opt_float(_ref_get(ref, "h", "height"))
    has_rect = x is not None and y is not None
    if not (aid or text or has_rect):
        return None
    return {
        "automation_id": aid,
        "text": text,
        "control_type": ctype,
        "source": source,
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "has_rect": has_rect,
        "raw": ref,
    }


def _is_coord_ref(ref: Any, data: dict[str, Any]) -> bool:
    """True for an x/y coopoint reference rather than a named control."""
    source = str(_ref_get(ref, "source", "kind") or data.get("source") or "").strip().lower()
    if source == "coords":
        return bool(data.get("has_rect"))
    if data.get("automation_id"):
        return False
    text = str(data.get("text") or "").strip()
    if not text:
        return bool(data.get("has_rect"))
    if _COORD_TEXT.match(text):
        return bool(data.get("has_rect"))
    return False


def _point_candidates(ref: dict[str, Any], display: Any, frame_w: int, frame_h: int) -> list[tuple[float, float]]:
    if not ref.get("has_rect"):
        return []
    # A coordinate ref's x/y is the point itself (ControlRef uses w=h=1 for
    # a point); do not shift it to the centre of the 1x1 box.
    px, py = float(ref["x"]), float(ref["y"])
    point = frame_to_screen(px, py, display, frame_w, frame_h)
    return [point if point is not None else (px, py)]


def _rect_to_screen(ref: dict[str, Any], display: Any, frame_w: int, frame_h: int) -> tuple[float, float, float, float] | None:
    if not ref.get("has_rect"):
        return None
    x, y = float(ref["x"]), float(ref["y"])
    w = float(ref["w"]) if ref.get("w") is not None else 0.0
    h = float(ref["h"]) if ref.get("h") is not None else 0.0
    rect = frame_to_screen_rect((x, y, w, h), display, frame_w, frame_h)
    return rect if rect is not None else (x, y, w, h)


def _rect_candidates(ref: dict[str, Any], display: Any, frame_w: int, frame_h: int) -> list[tuple[float, float, float, float]]:
    """Screen-space rects: converted frame rect plus raw rect fallback."""
    rect = _rect_to_screen(ref, display, frame_w, frame_h)
    if rect is None:
        return []
    out = [rect]
    raw = (
        float(ref["x"]),
        float(ref["y"]),
        float(ref["w"]) if ref.get("w") is not None else 0.0,
        float(ref["h"]) if ref.get("h") is not None else 0.0,
    )
    if any(abs(a - b) > 0.01 for a, b in zip(rect, raw)):
        out.append(raw)
    return out


def _text_matches_ref(row_name: str, wanted: str) -> bool:
    rn = _norm(row_name)
    if not rn:
        return False
    names = _target_names(wanted)
    if rn in names:
        return True
    if rn == _norm(wanted):
        return True
    # Also accept a row whose own suffix-stripped form matches the wanted one.
    return bool(_target_names(row_name) & names)


def _type_matches_ref(row_type: str, wanted: str) -> bool:
    a = _norm(row_type)
    b = _norm(wanted)
    if not b or not a:
        return True
    if a == b:
        return True
    ca = a[:-7].strip() if a.endswith("control") else a
    cb = b[:-7].strip() if b.endswith("control") else b
    if ca == cb:
        return True
    ta, tb = set(ca.split()), set(cb.split())
    return bool(ta & tb) and (ta <= tb or tb <= ta)


def _rect_matches_ref(row: dict[str, Any], rect: tuple[float, float, float, float]) -> bool:
    try:
        rx, ry, rw, rh = (float(row.get(k, 0.0)) for k in ("x", "y", "w", "h"))
    except (TypeError, ValueError):
        return False
    fx, fy, fw, fh = rect
    tol = max(8.0, 0.5 * min(max(1.0, rw), max(1.0, rh), max(1.0, fw or rw), max(1.0, fh or rh)))
    rcx, rcy = rx + rw / 2.0, ry + rh / 2.0
    if fw > 0 and fh > 0:
        fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
        if abs(rcx - fcx) <= tol and abs(rcy - fcy) <= tol:
            return True
        ix = max(0.0, min(rx + rw, fx + fw) - max(rx, fx))
        iy = max(0.0, min(ry + rh, fy + fh) - max(ry, fy))
        inter = ix * iy
        smaller = min(max(1.0, rw * rh), max(1.0, fw * fh))
        return inter / smaller >= 0.5
    # Point reference.
    return abs(rcx - fx) <= tol and abs(rcy - fy) <= tol


def _row_matches_ref(row: dict[str, Any], ref: dict[str, Any], rect: tuple[float, float, float, float] | None) -> bool:
    aid_req = _norm(ref.get("automation_id"))
    text_req = str(ref.get("text") or "")
    row_name = str(row.get("name") or row.get("text") or "")
    row_aid = _norm(row.get("automation_id"))
    if aid_req:
        if row_aid:
            if row_aid != aid_req:
                return False
        elif text_req:
            if not _text_matches_ref(row_name, text_req):
                return False
        else:
            return False
    elif text_req:
        if not _text_matches_ref(row_name, text_req):
            return False
    else:
        # Coordinates alone are not an identity: fail closed.
        return False
    ctype_req = str(ref.get("control_type") or "")
    row_type = str(row.get("control_type") or row.get("role") or "")
    if ctype_req and row_type and not _type_matches_ref(row_type, ctype_req):
        return False
    if rect is not None and not _rect_matches_ref(row, rect):
        return False
    return True


def _row_contains_point(row: dict[str, Any], point: tuple[float, float]) -> bool:
    try:
        rx, ry, rw, rh = (float(row.get(k, 0.0)) for k in ("x", "y", "w", "h"))
    except (TypeError, ValueError):
        return False
    if rw <= 0.0 or rh <= 0.0:
        return False
    px, py = point
    return rx - 0.01 <= px <= rx + rw + 0.01 and ry - 0.01 <= py <= ry + rh + 0.01


def _coord_point_matches(
    entries: list[tuple[Any, dict[str, Any]]],
    points: list[tuple[float, float]],
) -> list[tuple[Any, dict[str, Any]]]:
    """Controls containing a point; the unique smallest (deepest) one wins."""
    candidates: list[tuple[Any, dict[str, Any]]] = []
    seen: set[tuple[Any, ...]] = set()
    for ctrl, row in entries:
        enabled = row.get("enabled", row.get("is_enabled", True))
        if enabled is not None and not bool(enabled):
            continue
        rtype = str(row.get("control_type") or row.get("role") or "")
        if rtype in _COORD_SKIP_TYPES:
            continue
        if not any(_row_contains_point(row, point) for point in points):
            continue
        key = (
            round(float(row.get("x", 0.0))),
            round(float(row.get("y", 0.0))),
            round(float(row.get("w", 0.0))),
            round(float(row.get("h", 0.0))),
            _norm(row.get("automation_id")),
            _norm(row.get("name")),
        )
        if key in seen:
            continue
        seen.add(key)
        candidates.append((ctrl, row))
    if not candidates:
        return []
    def area(row: dict[str, Any]) -> float:
        try:
            return max(0.0, float(row.get("w", 0.0))) * max(0.0, float(row.get("h", 0.0)))
        except (TypeError, ValueError):
            return 0.0
    best_area = min(area(row) for _ctrl, row in candidates)
    return [(ctrl, row) for ctrl, row in candidates if abs(area(row) - best_area) <= 1e-6]


def match_controls(
    controls: list[dict[str, Any]],
    target: str,
    *,
    display: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
) -> UiaTarget | None:
    """Pick one unambiguous visible control; exposed for unit tests.

    `controls` rows contain name, automation_id, control_type, x/y/w/h
    (screen pixels). `display` is (left, top, width, height) in screen px.
    """
    ranked = rank_controls(controls, target, display=display, frame_w=frame_w, frame_h=frame_h)
    if not ranked:
        return None
    best_score = ranked[0][0]
    top = [t for s, t in ranked if abs(s - best_score) < 0.01]
    if len(top) != 1:
        return None
    return top[0]


class UiaResolver:
    """Lazy daemon worker around `uiautomation`; safe to call from asyncio."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._queue: queue.Queue = queue.Queue()
        self._error: str | None = None
        self._closed = False
        # Short-TTL snapshot shared by find() and candidates(): one foreground
        # walk feeds both lookups (OCR-miss label resolution calls them back to
        # back).
        self._snapshot_ttl = 0.35
        self._cache_lock = threading.Lock()
        self._cache_key = 0
        self._cache_at = 0.0
        self._cache_tray: list[dict[str, Any]] = []
        self._cache_fg: list[dict[str, Any]] = []
        self._cache_fg_walked = False

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def available(self) -> bool:
        return self._error is None and self._thread is not None and self._thread.is_alive()

    def start(self, timeout: float = 4.0) -> None:
        with self._lock:
            if self._thread is not None or self._closed:
                return
            self._ready.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name="airdrive-uia")
            self._thread.start()
        self._ready.wait(timeout)

    def invalidate(self) -> None:
        """Drop the cached control snapshot (e.g. after a window/UI change)."""
        with self._cache_lock:
            self._cache_key = 0
            self._cache_at = 0.0
            self._cache_tray = []
            self._cache_fg = []
            self._cache_fg_walked = False

    def close(self) -> None:
        self._closed = True
        self.invalidate()
        try:
            self._queue.put_nowait(None)
        except Exception:
            pass
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=0.6)

    def _run(self) -> None:
        # Match the capture/injection backends: UIA BoundingRectangle values
        # are physical virtual-screen pixels only when this process is
        # per-monitor DPI aware (125/150/200% scaling would otherwise
        # virtualize them and misalign every control against the frame).
        try:
            ensure_dpi_aware()
        except Exception as exc:
            self._error = f"DPI awareness unavailable: {type(exc).__name__}: {exc}"
            self._ready.set()
            return

        auto = None
        root = None
        try:
            try:
                import comtypes
                comtypes.CoInitialize()
            except Exception:
                try:
                    import pythoncom
                    pythoncom.CoInitialize()
                except Exception:
                    pass
            import uiautomation as auto  # type: ignore
            root = auto.GetRootControl()
            self._auto = auto
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self._ready.set()
            return
        finally:
            self._ready.set()

        while True:
            job = self._queue.get()
            if job is None or self._closed:
                return
            kind, loop, fut, target, display, frame_w, frame_h = job
            try:
                if kind == "candidates":
                    result = self._candidates_sync(auto, root, target, display, frame_w, frame_h)
                elif kind == "focus":
                    result = self._focus_sync(auto, root, target, display, frame_w, frame_h)
                else:
                    result = self._find_sync(auto, root, target, display, frame_w, frame_h)
            except Exception:
                result = [] if kind == "candidates" else False if kind == "focus" else None

            def _finish(res=result, loop=loop, fut=fut) -> None:
                if fut.done():
                    return
                try:
                    fut.set_result(res)
                except Exception:
                    pass

            try:
                loop.call_soon_threadsafe(_finish)
            except Exception:
                pass

    @staticmethod
    def _control_text(ch, *names: str) -> str:
        for name in names:
            try:
                value = getattr(ch, name, "")
                if callable(value):
                    value = value()
                if value:
                    return str(value)
            except Exception:
                continue
        return ""

    @staticmethod
    def _control_bool(ch, name: str, default: bool = False) -> bool:
        try:
            value = getattr(ch, name)
            if callable(value):
                value = value()
            return bool(value)
        except Exception:
            return default

    @staticmethod
    def _scroll_into_view(ch) -> bool:
        patterns = []
        try:
            getter = getattr(ch, "GetScrollItemPattern", None)
            patterns.append(getter() if callable(getter) else getter)
        except Exception:
            pass
        try:
            patterns.append(getattr(ch, "ScrollItemPattern", None))
        except Exception:
            pass
        try:
            get_pattern = getattr(ch, "GetPattern", None)
            if callable(get_pattern):
                # UIA_ScrollItemPatternId
                patterns.append(get_pattern(10017))
        except Exception:
            pass
        for pattern in patterns:
            if pattern is None:
                continue
            try:
                fn = getattr(pattern, "ScrollIntoView", None)
                if callable(fn):
                    fn()
                    return True
            except Exception:
                continue
        try:
            direct = getattr(ch, "ScrollIntoView", None)
            if callable(direct):
                direct()
                return True
        except Exception:
            pass
        return False

    @classmethod
    def _node_row(cls, ch, ctype: str) -> dict[str, Any] | None:
        def read_rect():
            r = ch.BoundingRectangle
            return float(r.left), float(r.top), float(r.width()), float(r.height())

        offscreen = cls._control_bool(ch, "IsOffscreen", False)
        try:
            x, y, w, h = read_rect()
        except Exception:
            return None
        if (offscreen or w <= 2.0 or h <= 2.0) and cls._scroll_into_view(ch):
            # Bring offscreen controls into view and re-read their live state.
            try:
                refresh = getattr(ch, "Refresh", None)
                if callable(refresh):
                    refresh()
            except Exception:
                pass
            offscreen = cls._control_bool(ch, "IsOffscreen", False)
            try:
                x, y, w, h = read_rect()
            except Exception:
                return None
        if w <= 2.0 or h <= 2.0:
            return None
        name = cls._control_text(ch, "Name")
        aid = cls._control_text(ch, "AutomationId")
        row: dict[str, Any] = {
            "name": name,
            "automation_id": aid,
            "control_type": ctype,
            "x": x, "y": y, "w": w, "h": h,
            "offscreen": offscreen,
            "enabled": cls._control_bool(ch, "IsEnabled", True),
            "focused": cls._control_bool(ch, "HasKeyboardFocus", False),
            "help": cls._control_text(ch, "HelpText", "Help"),
            "description": cls._control_text(ch, "FullDescription", "Description"),
            "password": cls._control_bool(ch, "IsPassword", False),
        }
        return row

    @staticmethod
    def _iter_nodes(roots: list[Any], max_depth: int, limit: int, budget_s: float):
        """Yield (control, depth) breadth-first, round-robin across roots."""
        queues: list[deque] = []
        for root in roots:
            if root is None:
                continue
            q: deque = deque()
            try:
                children = root.GetChildren()
            except Exception:
                children = None
            for ch in children or []:
                q.append((ch, 1))
            if q:
                queues.append(q)
        deadline = time.monotonic() + max(0.05, budget_s)
        visited_cap = max(limit * 4, 500)
        visited = 0
        index = 0
        while queues and visited < visited_cap:
            if time.monotonic() >= deadline:
                break
            pos = index % len(queues)
            q = queues[pos]
            if not q:
                queues.pop(pos)
                continue
            node, depth = q.popleft()
            index += 1
            visited += 1
            yield node, depth
            if depth < max_depth:
                try:
                    children = node.GetChildren()
                except Exception:
                    children = None
                if children:
                    for ch in children:
                        q.append((ch, depth + 1))

    @staticmethod
    def _walk_many(roots: list[Any], max_depth: int, limit: int, budget_s: float) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for node, _depth in UiaResolver._iter_nodes(roots, max_depth, limit, budget_s):
            if len(out) >= limit:
                break
            try:
                ctype = str(node.ControlTypeName)
            except Exception:
                continue
            if ctype not in _SUPPORTED_TYPES:
                continue
            row = UiaResolver._node_row(node, ctype)
            if row is not None:
                out.append(row)
        return out

    @staticmethod
    def _walk(ctrl, max_depth: int, limit: int, budget_s: float) -> list[dict[str, Any]]:
        return UiaResolver._walk_many([ctrl], max_depth, limit, budget_s)

    @staticmethod
    def _walk_refs_many(roots: list[Any], max_depth: int, limit: int, budget_s: float) -> list[tuple[Any, dict[str, Any]]]:
        out: list[tuple[Any, dict[str, Any]]] = []
        for node, _depth in UiaResolver._iter_nodes(roots, max_depth, limit, budget_s):
            if len(out) >= limit:
                break
            try:
                ctype = str(node.ControlTypeName)
            except Exception:
                continue
            if ctype not in _SUPPORTED_TYPES:
                continue
            row = UiaResolver._node_row(node, ctype)
            if row is not None:
                out.append((node, row))
        return out

    @staticmethod
    def _foreground_key() -> int:
        """Foreground HWND for cache keying (0 on non-Windows; TTL still bounds it)."""
        try:
            import ctypes

            get_fg = ctypes.windll.user32.GetForegroundWindow
            get_fg.restype = ctypes.c_void_p
            return int(get_fg() or 0)
        except Exception:
            return 0

    @staticmethod
    def _control_class(ch) -> str:
        try:
            return str(getattr(ch, "ClassName", "") or "")
        except Exception:
            return ""

    @classmethod
    def _top_level_children(cls, root) -> list[Any]:
        """Enumerate root children once.

        Never call ``root.Control(ClassName=...)`` for optional windows: a
        missing class makes uiautomation poll for its 10 s search timeout,
        stalling the single UIA worker and starving every later lookup.
        """
        getter = getattr(root, "GetChildren", None)
        if not callable(getter):
            return []
        try:
            children = getter()
        except Exception:
            return []
        return [child for child in (children or []) if child is not None]

    def _walk_tray(self, root, children: list[Any] | None = None) -> list[dict[str, Any]]:
        if children is None:
            children = self._top_level_children(root)
        for child in children:
            if self._control_class(child) == "Shell_TrayWnd":
                return self._walk(child, 4, 120, 0.55)
        return []

    def _walk_fg(self, auto) -> list[dict[str, Any]]:
        try:
            fg = auto.GetForegroundControl()
            if fg is not None:
                return self._walk(fg, 3, 120, 0.65)
        except Exception:
            pass
        return []

    _EXTRA_TRAY_CLASSES = (
        "Shell_SecondaryTrayWnd",
        "NotifyIconOverflowWindow",
        "TopLevelWindowForOverflowXamlIsland",
        "TaskListThumbnailWnd",
    )
    _DESKTOP_CLASSES = ("Progman", "WorkerW")

    def _desktop_roots(self, root, children: list[Any] | None = None) -> list[Any]:
        """Explorer's desktop shell window(s) that own the icon list view."""
        if children is None:
            children = self._top_level_children(root)
        return [child for child in children if self._control_class(child) in self._DESKTOP_CLASSES]

    def _walk_desktop(self, root, children: list[Any] | None = None) -> list[dict[str, Any]]:
        roots = self._desktop_roots(root, children)
        if not roots:
            return []
        # Progman/WorkerW -> SHELLDLL_DefView -> SysListView32 -> icon items.
        return self._walk_many(roots, 3, 240, 0.8)

    def _extra_roots(self, root, children: list[Any] | None = None) -> list[Any]:
        """Showing tray siblings, overflow popups and top-level windows."""
        if children is None:
            children = self._top_level_children(root)
        roots: list[Any] = []
        for child in children:
            cls = self._control_class(child)
            if cls in ("Shell_TrayWnd",) or cls in self._DESKTOP_CLASSES:
                continue
            if cls in self._EXTRA_TRAY_CLASSES:
                roots.append(child)
                continue
            try:
                offscreen = bool(getattr(child, "IsOffscreen", False))
            except Exception:
                offscreen = False
            if not offscreen:
                roots.append(child)
        return roots

    def _walk_extra(self, auto, root, children: list[Any] | None = None) -> list[dict[str, Any]]:
        roots = self._extra_roots(root, children)
        if not roots:
            return []
        return self._walk_many(roots, 4, 220, 0.75)

    def _snapshot(
        self,
        auto,
        root,
        *,
        need_fg: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return cached/walked (tray, foreground) controls in one walk per TTL.

        `find()` may snapshot the tray alone for its decisive-match fast path;
        `candidates()` then reuses those tray controls and only walks the
        foreground window, so the tray is never walked twice.
        """
        key = self._foreground_key()
        now = time.monotonic()
        with self._cache_lock:
            fresh = (
                self._cache_at > 0.0
                and self._cache_key == key
                and now - self._cache_at < self._snapshot_ttl
            )
            if fresh and (not need_fg or self._cache_fg_walked):
                return list(self._cache_tray), list(self._cache_fg)
            tray = list(self._cache_tray) if fresh else None
            fg = list(self._cache_fg) if fresh and self._cache_fg_walked else None
            fg_walked_before = fresh and self._cache_fg_walked

        children: list[Any] | None = None
        if tray is None or (need_fg and fg is None):
            children = self._top_level_children(root)
        if tray is None:
            tray = self._walk_tray(root, children)
        if need_fg and fg is None:
            try:
                desktop = self._walk_desktop(root, children)
            except Exception:
                desktop = []
            fg = self._walk_fg(auto)
            try:
                extra = self._walk_extra(auto, root, children)
            except Exception:
                extra = []
            fg = list(desktop) + list(fg) + list(extra)
        elif fg is None:
            fg = []
        fg_walked = bool(need_fg or fg_walked_before)
        with self._cache_lock:
            self._cache_key = key
            self._cache_at = time.monotonic()
            self._cache_tray = list(tray)
            self._cache_fg = list(fg)
            self._cache_fg_walked = fg_walked
        return list(tray), list(fg)

    def _find_sync(
        self,
        auto,
        root,
        target: str,
        display: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
    ) -> UiaTarget | None:
        # Taskbar first: pinned/running app buttons are frequent pointing targets.
        # A unique token/AutomationId match is already decisive; walking a huge
        # foreground browser tree after that only risked a timeout.
        try:
            tray_controls, _ = self._snapshot(auto, root, need_fg=False)
        except Exception:
            tray_controls = []
        if tray_controls:
            hit = match_controls(tray_controls, target, display=display, frame_w=frame_w, frame_h=frame_h)
            if hit is not None and hit.score >= 70.0:
                return hit

        # Foreground window controls (buttons, links, tabs, menu items), with a
        # strict time budget so a huge web page tree can never time out UIA.
        try:
            tray_controls, fg_controls = self._snapshot(auto, root, need_fg=True)
        except Exception:
            fg_controls = []
        if not fg_controls:
            hit = match_controls(tray_controls, target, display=display, frame_w=frame_w, frame_h=frame_h) if tray_controls else None
            return hit
        all_controls = tray_controls + fg_controls
        return match_controls(all_controls, target, display=display, frame_w=frame_w, frame_h=frame_h)

    def _candidates_sync(
        self,
        auto,
        root,
        target: str,
        display: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
    ) -> list[UiaTarget]:
        try:
            tray_controls, fg_controls = self._snapshot(auto, root, need_fg=True)
        except Exception:
            return []
        ranked = rank_controls(
            tray_controls + fg_controls,
            target,
            display=display,
            frame_w=frame_w,
            frame_h=frame_h,
        )
        return [item for _, item in ranked[:16]]

    async def find(
        self,
        target: str,
        *,
        display: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
        timeout: float = 2.2,
    ) -> UiaTarget | None:
        if not str(target or "").strip():
            return None
        self.start()
        if self._closed or self._error is not None or not self.available:
            return None
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._queue.put(("find", loop, fut, str(target), tuple(display), int(frame_w), int(frame_h)))
        try:
            return await asyncio.wait_for(fut, timeout=timeout)
        except Exception:
            return None

    async def candidates(
        self,
        target: str,
        *,
        display: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
        timeout: float = 2.2,
    ) -> list[UiaTarget]:
        if not str(target or "").strip():
            return []
        self.start()
        if self._closed or self._error is not None or not self.available:
            return []
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._queue.put(("candidates", loop, fut, str(target), tuple(display), int(frame_w), int(frame_h)))
        try:
            result = await asyncio.wait_for(fut, timeout=timeout)
            return list(result or [])
        except Exception:
            return []

    def _focus_roots(self, auto, root) -> list[Any]:
        roots: list[Any] = []

        def add(obj) -> None:
            if obj is not None and all(obj is not x for x in roots):
                roots.append(obj)

        for child in self._top_level_children(root):
            cls = self._control_class(child)
            try:
                offscreen = bool(getattr(child, "IsOffscreen", False))
            except Exception:
                offscreen = False
            if offscreen and cls not in self._EXTRA_TRAY_CLASSES:
                continue
            add(child)
        try:
            add(auto.GetForegroundControl())
        except Exception:
            pass
        if not roots:
            add(root)
        return roots

    @staticmethod
    def _focused_rect_matches(focused, row: dict[str, Any]) -> bool:
        """False only when the focused control exposes a different rectangle."""
        try:
            r = getattr(focused, "BoundingRectangle")
            rect = (float(r.left), float(r.top), float(r.width()), float(r.height()))
        except Exception:
            fx = getattr(focused, "x", None)
            fy = getattr(focused, "y", None)
            fw = getattr(focused, "w", None)
            fh = getattr(focused, "h", None)
            try:
                if fx is None or fy is None:
                    return True
                rect = (float(fx), float(fy), float(fw or 0.0), float(fh or 0.0))
            except Exception:
                return True
        return _rect_matches_ref(row, rect)

    @classmethod
    def _control_identity_matches(cls, focused, ctrl, row: dict[str, Any]) -> bool:
        if focused is ctrl:
            return True
        try:
            if focused == ctrl:
                return True
        except Exception:
            pass
        ftype = str(getattr(focused, "ControlTypeName", "") or getattr(focused, "control_type", "") or "")
        rtype = str(row.get("control_type") or "")
        if ftype and rtype and not _type_matches_ref(rtype, ftype):
            return False
        faid = _norm(getattr(focused, "AutomationId", "") or "")
        raid = _norm(row.get("automation_id"))
        if faid and raid and faid == raid:
            return cls._focused_rect_matches(focused, row)
        fname = str(getattr(focused, "Name", "") or getattr(focused, "text", "") or "")
        rname = str(row.get("name") or row.get("text") or "")
        if fname and rname and _norm(fname) == _norm(rname):
            return cls._focused_rect_matches(focused, row)
        return False

    @classmethod
    def _control_focused(cls, auto, ctrl, row: dict[str, Any]) -> bool:
        try:
            hk = getattr(ctrl, "HasKeyboardFocus", None)
            if callable(hk):
                hk = hk()
            if bool(hk):
                return True
        except Exception:
            pass
        getter = getattr(auto, "GetFocusedControl", None)
        if callable(getter):
            try:
                focused = getter()
            except Exception:
                focused = None
            if focused is not None and cls._control_identity_matches(focused, ctrl, row):
                return True
        return False

    @staticmethod
    def _object_rect(obj) -> tuple[float, float, float, float] | None:
        try:
            r = getattr(obj, "BoundingRectangle")
            return float(r.left), float(r.top), float(r.width()), float(r.height())
        except Exception:
            pass
        fx = getattr(obj, "x", None)
        fy = getattr(obj, "y", None)
        try:
            if fx is None or fy is None:
                return None
            return float(fx), float(fy), float(getattr(obj, "w", 0.0) or 0.0), float(getattr(obj, "h", 0.0) or 0.0)
        except Exception:
            return None

    @classmethod
    def _object_contains_points(cls, obj, points: list[tuple[float, float]], row: dict[str, Any] | None = None) -> bool:
        rect = cls._object_rect(obj)
        if rect is not None:
            rrow = {"x": rect[0], "y": rect[1], "w": rect[2], "h": rect[3]}
            if any(_row_contains_point(rrow, point) for point in points):
                return True
            return False
        if row is not None:
            return any(_row_contains_point(row, point) for point in points)
        return False

    @staticmethod
    def _focused_has_identity(obj) -> bool:
        return bool(
            getattr(obj, "AutomationId", "")
            or getattr(obj, "Name", "")
            or getattr(obj, "ControlTypeName", "")
            or getattr(obj, "automation_id", "")
            or getattr(obj, "text", "")
            or getattr(obj, "control_type", "")
        )

    @classmethod
    def _coord_control_focused(cls, auto, ctrl, row: dict[str, Any], points: list[tuple[float, float]]) -> bool:
        getter = getattr(auto, "GetFocusedControl", None)
        if callable(getter):
            try:
                focused = getter()
            except Exception:
                focused = None
            if focused is not None:
                if cls._control_identity_matches(focused, ctrl, row):
                    return cls._object_contains_points(focused, points, row)
                if not cls._focused_has_identity(focused):
                    return cls._object_contains_points(focused, points, row)
                # A different identified control got focus: fail closed.
                return False
        try:
            hk = getattr(ctrl, "HasKeyboardFocus", None)
            if callable(hk):
                hk = hk()
            if bool(hk):
                return cls._object_contains_points(ctrl, points, row)
        except Exception:
            pass
        return False

    def _focus_sync(
        self,
        auto,
        root,
        ref: Any,
        display: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
    ) -> bool:
        data = ref_fields(ref)
        if data is None:
            return False
        coords_mode = _is_coord_ref(ref, data)
        points: list[tuple[float, float]] = []
        rects: list[tuple[float, float, float, float]] = []
        if coords_mode:
            points = _point_candidates(data, display, frame_w, frame_h)
            if not points:
                return False
        else:
            rects = _rect_candidates(data, display, frame_w, frame_h)
        roots = self._focus_roots(auto, root)
        if not roots:
            return False
        try:
            entries = self._walk_refs_many(roots, 5, 400, 1.1)
        except Exception:
            return False
        if coords_mode:
            matches = _coord_point_matches(entries, points)
        else:
            matches = []
            seen: set[tuple[Any, ...]] = set()
            for ctrl, row in entries:
                if not any(_row_matches_ref(row, data, rect) for rect in (rects or [None])):
                    continue
                key = (
                    round(float(row.get("x", 0.0))),
                    round(float(row.get("y", 0.0))),
                    round(float(row.get("w", 0.0))),
                    round(float(row.get("h", 0.0))),
                    _norm(row.get("automation_id")),
                    _norm(row.get("name")),
                )
                if key in seen:
                    continue
                seen.add(key)
                matches.append((ctrl, row))
        if len(matches) != 1:
            return False
        ctrl, row = matches[0]
        set_focus = getattr(ctrl, "SetFocus", None)
        if not callable(set_focus):
            return False
        try:
            set_focus()
        except Exception:
            return False
        deadline = time.monotonic() + _FOCUS_VERIFY_WAIT_S
        while True:
            if coords_mode:
                focused_ok = self._coord_control_focused(auto, ctrl, row, points)
            else:
                focused_ok = self._control_focused(auto, ctrl, row)
            if focused_ok:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(_FOCUS_POLL_S)

    async def focus_target(
        self,
        ref: Any,
        *,
        display: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
        timeout: float = 2.6,
    ) -> bool:
        data = ref_fields(ref)
        if data is None:
            return False
        self.start()
        if self._closed or self._error is not None or not self.available:
            return False
        payload = {
            "automation_id": data.get("automation_id", ""),
            "text": data.get("text", ""),
            "control_type": data.get("control_type", ""),
            "source": data.get("source", ""),
            "x": data.get("x"),
            "y": data.get("y"),
            "w": data.get("w"),
            "h": data.get("h"),
        }
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._queue.put(("focus", loop, fut, payload, tuple(display), int(frame_w), int(frame_h)))
        try:
            return bool(await asyncio.wait_for(fut, timeout=timeout))
        except Exception:
            return False


class LinuxAtspiResolver:
    """AT-SPI2 accessibility bridge for Linux via the system Python + pyatspi.

    The uv-managed app venv does not include distro `pyatspi`, so a small
    helper runs under `/usr/bin/python3`. If AT-SPI is missing, `available` is
    false and callers simply fall back to OCR.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._probed = False
        self._available = False
        self._error: str | None = None
        self._closed = False
        self._python: str | None = None
        self._helper = Path(__file__).with_name("linux_atspi.py")
        self._cache_at = 0.0
        self._cache: list[dict[str, Any]] = []

    @property
    def error(self) -> str | None:
        return self._error

    @property
    def available(self) -> bool:
        return bool(self._available and not self._closed)

    def _python_candidates(self) -> list[str]:
        out: list[str] = []
        for candidate in ("/usr/bin/python3", shutil.which("python3")):
            if candidate and candidate not in out and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                out.append(candidate)
        return out

    def start(self, timeout: float = 4.0) -> None:
        with self._lock:
            if self._probed or self._closed:
                return
            self._probed = True
            if not self._helper.is_file():
                self._error = f"AT-SPI helper missing: {self._helper}"
                return
            candidates = self._python_candidates()
            if not candidates:
                self._error = "system python3 not found for AT-SPI helper"
                return
            errors: list[str] = []
            for py in candidates:
                try:
                    proc = subprocess.run(
                        [py, str(self._helper), "--probe"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=max(0.5, min(3.0, float(timeout))),
                        check=False,
                    )
                except Exception as exc:
                    errors.append(f"{py}: {type(exc).__name__}: {exc}")
                    continue
                if proc.returncode == 0:
                    self._python = py
                    self._available = True
                    self._error = None
                    return
                errors.append((proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:180])
            self._error = "; ".join(errors)[:300] or "AT-SPI unavailable"
            self._available = False

    def close(self) -> None:
        self._closed = True

    def invalidate(self) -> None:
        self._cache_at = 0.0
        self._cache = []

    async def _controls(self, timeout: float = 2.2) -> list[dict[str, Any]]:
        self.start()
        if not self.available or not self._python:
            return []
        now = time.monotonic()
        if now - self._cache_at < 0.45 and self._cache:
            return list(self._cache)
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                self._python,
                str(self._helper),
                "--limit",
                "400",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, _err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except Exception:
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    await proc.wait()
                except Exception:
                    pass
            return list(self._cache) if now - self._cache_at < 1.0 else []
        if proc.returncode != 0:
            return []
        try:
            data = json.loads((out or b"").decode("utf-8", "replace"))
        except Exception:
            return []
        if not isinstance(data, list):
            return []
        rows: list[dict[str, Any]] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            try:
                rows.append({
                    "name": str(item.get("name") or ""),
                    "role": str(item.get("role") or ""),
                    "automation_id": str(item.get("automation_id") or ""),
                    "x": float(item.get("x", 0.0)),
                    "y": float(item.get("y", 0.0)),
                    "w": float(item.get("w", 0.0)),
                    "h": float(item.get("h", 0.0)),
                    "enabled": bool(item.get("enabled", item.get("is_enabled", True))),
                    "focused": bool(item.get("focused", item.get("focus", False))),
                    "help": str(item.get("help") or ""),
                    "description": str(item.get("description") or ""),
                })
            except (TypeError, ValueError):
                continue
        self._cache = rows
        self._cache_at = now
        return list(rows)

    @staticmethod
    def _rows(controls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for c in controls:
            row: dict[str, Any] = {
                "name": c.get("name", ""),
                "automation_id": c.get("automation_id", ""),
                "control_type": c.get("role", ""),
                "x": c.get("x", 0.0),
                "y": c.get("y", 0.0),
                "w": c.get("w", 0.0),
                "h": c.get("h", 0.0),
                "offscreen": False,
            }
            # Metadata is passed through when the helper supplied it, keeping
            # the legacy row shape for plain {name, role, x, y, w, h} inputs.
            for key in ("enabled", "focused", "focus", "help", "description", "password"):
                if key in c:
                    row[key] = c[key]
            rows.append(row)
        return rows

    async def find(
        self,
        target: str,
        *,
        display: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
        timeout: float = 2.2,
    ) -> UiaTarget | None:
        if not str(target or "").strip():
            return None
        controls = await self._controls(timeout=timeout)
        if not controls:
            return None
        return match_controls(
            self._rows(controls),
            target,
            display=tuple(display),
            frame_w=int(frame_w),
            frame_h=int(frame_h),
        )

    async def candidates(
        self,
        target: str,
        *,
        display: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
        timeout: float = 2.2,
    ) -> list[UiaTarget]:
        if not str(target or "").strip():
            return []
        controls = await self._controls(timeout=timeout)
        if not controls:
            return []
        ranked = rank_controls(
            self._rows(controls),
            target,
            display=tuple(display),
            frame_w=int(frame_w),
            frame_h=int(frame_h),
        )
        return [item for _, item in ranked[:16]]

    async def focus_target(
        self,
        ref: Any,
        *,
        display: tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
        timeout: float = 2.6,
    ) -> bool:
        data = ref_fields(ref)
        if data is None:
            return False
        self.start()
        if not self.available or not self._python:
            return False
        payload = {
            "ref": {
                "automation_id": data.get("automation_id", ""),
                "text": data.get("text", ""),
                "control_type": data.get("control_type", ""),
                "source": data.get("source", ""),
                "x": data.get("x"),
                "y": data.get("y"),
                "w": data.get("w"),
                "h": data.get("h"),
            },
            "display": [float(v) for v in display],
            "frame_w": int(frame_w),
            "frame_h": int(frame_h),
        }
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                self._python,
                str(self._helper),
                "--focus",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out, _err = await asyncio.wait_for(
                proc.communicate(json.dumps(payload).encode("utf-8")),
                timeout=timeout,
            )
        except Exception:
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    await proc.wait()
                except Exception:
                    pass
            return False
        if proc.returncode != 0:
            return False
        try:
            result = json.loads((out or b"").decode("utf-8", "replace"))
        except Exception:
            return False
        ok = bool(isinstance(result, dict) and result.get("ok") is True)
        if ok:
            self.invalidate()
        return ok


def make_resolver():
    """Create the platform accessibility resolver (Windows UIA or Linux AT-SPI)."""
    if sys.platform == "win32":
        return UiaResolver()
    return LinuxAtspiResolver()
