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
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
}
_SUFFIX = re.compile(r" (?:button|tab|link|icon|app|application|shortcut|item)$")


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
    dx, dy, dw, dh = (float(v) for v in display)
    fw, fh = float(frame_w), float(frame_h)
    if dw <= 0 or dh <= 0 or fw <= 0 or fh <= 0:
        return []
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
        cx, cy = x + w / 2.0, y + h / 2.0
        if not (dx <= cx <= dx + dw and dy <= cy <= dy + dh):
            continue
        s = _score(str(c.get("name", "")), str(c.get("automation_id", "")), names, target_norm, tokens)
        if s < 50.0:
            continue
        key = (
            round(x),
            round(y),
            round(w),
            round(h),
            str(c.get("automation_id", "")),
        )
        prev = best_by_key.get(key)
        if prev is not None and prev[0] >= s:
            continue
        sx, sy, sw, sh = x, y, w, h
        best_by_key[key] = (
            s,
            UiaTarget(
                text=str(c.get("name") or target),
                x=(sx - dx) * fw / dw,
                y=(sy - dy) * fh / dh,
                w=sw * fw / dw,
                h=sh * fh / dh,
                automation_id=str(c.get("automation_id", "")),
                control_type=str(c.get("control_type", "")),
                score=s,
                screen_x=sx,
                screen_y=sy,
                screen_w=sw,
                screen_h=sh,
            ),
        )
    ranked = sorted(best_by_key.values(), key=lambda pair: pair[0], reverse=True)
    return ranked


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
                else:
                    result = self._find_sync(auto, root, target, display, frame_w, frame_h)
            except Exception:
                result = [] if kind == "candidates" else None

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
    def _walk(ctrl, max_depth: int, limit: int, budget_s: float) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        stack: list[tuple[Any, int]] = [(ctrl, 0)]
        deadline = time.monotonic() + max(0.05, budget_s)
        while stack and len(out) < limit:
            if time.monotonic() >= deadline:
                break
            node, depth = stack.pop()
            try:
                children = node.GetChildren()
            except Exception:
                continue
            if not children:
                continue
            for ch in children:
                if len(out) >= limit or time.monotonic() >= deadline:
                    break
                try:
                    ctype = ch.ControlTypeName
                except Exception:
                    continue
                try:
                    if ctype in _SUPPORTED_TYPES:
                        r = ch.BoundingRectangle
                        x, y = float(r.left), float(r.top)
                        w, h = float(r.width()), float(r.height())
                        if w > 2.0 and h > 2.0:
                            out.append({
                                "name": ch.Name or "",
                                "automation_id": ch.AutomationId or "",
                                "control_type": ctype,
                                "x": x, "y": y, "w": w, "h": h,
                                "offscreen": bool(getattr(ch, "IsOffscreen", False)),
                            })
                except Exception:
                    pass
                if depth < max_depth:
                    stack.append((ch, depth + 1))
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

    def _walk_tray(self, root) -> list[dict[str, Any]]:
        try:
            tray = root.Control(searchDepth=2, ClassName="Shell_TrayWnd")
            if tray:
                return self._walk(tray, 4, 120, 0.55)
        except Exception:
            pass
        return []

    def _walk_fg(self, auto) -> list[dict[str, Any]]:
        try:
            fg = auto.GetForegroundControl()
            if fg is not None:
                return self._walk(fg, 3, 120, 0.65)
        except Exception:
            pass
        return []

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

        if tray is None:
            tray = self._walk_tray(root)
        if need_fg and fg is None:
            fg = self._walk_fg(auto)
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
                    "x": float(item.get("x", 0.0)),
                    "y": float(item.get("y", 0.0)),
                    "w": float(item.get("w", 0.0)),
                    "h": float(item.get("h", 0.0)),
                })
            except (TypeError, ValueError):
                continue
        self._cache = rows
        self._cache_at = now
        return list(rows)

    @staticmethod
    def _rows(controls: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "name": c.get("name", ""),
                "automation_id": "",
                "control_type": c.get("role", ""),
                "x": c.get("x", 0.0),
                "y": c.get("y", 0.0),
                "w": c.get("w", 0.0),
                "h": c.get("h", 0.0),
                "offscreen": False,
            }
            for c in controls
        ]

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


def make_resolver():
    """Create the platform accessibility resolver (Windows UIA or Linux AT-SPI)."""
    if sys.platform == "win32":
        return UiaResolver()
    return LinuxAtspiResolver()
