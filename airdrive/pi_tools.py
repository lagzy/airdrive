"""Desktop tools exposed to AirDrive's Pi harness.

Pi (Node sidecar) owns the model loop and native tool calling. This module is
the Python "hands" side of each custom tool: it observes the screen, grounds
controls through WinRT OCR + UIA on Windows (Tesseract + AT-SPI on Linux), and
executes validated AirDrive commands through the existing ``AirDriveExecutor``
and ``SafetyGate``.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import ctypes
import difflib
import json
import math
import os
import re
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from airdrive.core.act.self_window import point_is_own_window
from airdrive.core.commands import Command, parse_line, quote
from airdrive.core.safety.secure import is_secure_control, redact_secure_controls

from . import ocr, open_targets, script_runner
from .verification import verify_action, verify_expectations


class ToolError(RuntimeError):
    """A model-visible tool failure (returned with isError=True)."""


class _ControllerCancel:
    """Cancel predicate for controller runs: steer, emergency stop, shutdown."""

    def __init__(self, steer_signal: Any = None, killswitch: Any = None, engine: Any = None) -> None:
        self._steer = steer_signal
        self._killswitch = killswitch
        self._engine = engine

    def is_set(self) -> bool:
        try:
            if getattr(self._engine, "_shutdown_requested", False):
                return True
        except Exception:
            pass
        try:
            if self._killswitch is not None and getattr(self._killswitch, "stopped", False):
                return True
        except Exception:
            pass
        try:
            if self._steer is not None and self._steer.is_set():
                return True
        except Exception:
            pass
        return False


HOVER_DWELL_S = 0.7
VERIFY_SETTLE_S = 0.12
VERIFY_RETRY_SETTLE_S = 0.18
OPEN_FOREGROUND_WAIT_S = 2.0
OPEN_FOREGROUND_POLL_S = 0.05
# A full UIA snapshot walk can take 2s+ on a large desktop/browser tree. Cap
# how long tool calls wait for it; OCR is ~15ms warm and covers most targets.
UIA_CANDIDATE_TIMEOUT_S = 1.0
UIA_SECURE_TIMEOUT_S = 3.0
UIA_PROBE_TIMEOUT_S = 0.25
UIA_SLOW_THRESHOLD_S = 0.45
UIA_OCR_GRACE_S = 0.12
# Wait briefly for the capture loop to publish the post-action frame before
# paying an extra verify/retry settle cycle.
POST_ACTION_FRAME_WAIT_S = 0.18
POST_ACTION_FRAME_POLL_S = 0.02
POST_CONTROLLER_FRAME_WAIT_S = 0.25
_CONTROLLER_WARM_CODE = 'def run(api):\n    return "warm"\n'
# Screenshot secure-field redaction scans UIA only when credential context is
# plausible; typing/coordinate safety checks always scan UIA separately.
_SECURE_CONTEXT_RE = re.compile(
    r"(?i)(?:password|passwd|passcode|passphrase|secret|credential|"
    r"sign[\s_-]?in|log[\s_-]?in|login|security|"
    r"парол|секрет|авториз|вход|логин|безопасн|учетн|учётн)"
)
_SPECULATIVE_ALLOWED = frozenset(
    {
        "desktop_observe",
        "desktop_find_control",
        "desktop_point",
        "desktop_wait",
        "desktop_answer",
        "desktop_verify",
        "desktop_skill",
    }
)
_BROWSER_ACTIONS = frozenset(
    {
        "open",
        "navigate",
        "observe",
        "click",
        "type_text",
        "key",
        "scroll",
        "screenshot",
        "close",
        "status",
    }
)
_BROWSER_READ_ONLY = frozenset({"observe", "status", "screenshot"})
_BROWSER_MUTATING = frozenset({"open", "navigate", "click", "type_text", "key", "scroll", "close"})

# Foreground dialogs that must stop a sequence before the agent acts inside
# them: UAC/security prompts are never approved, and an unexpected
# Open/Save file dialog is treated as a focus steal.
_SECURITY_FG_APPS = frozenset(
    {
        "consent",
        "logonui",
        "credentialuibroker",
        "sechealthui",
        "smartscreen",
        "securityhealthsystray",
        "windowssecurity",
        "useraccountcontrol",
    }
)
_SECURITY_FG_TITLES = tuple(
    re.compile(p, re.I)
    for p in (
        r"user account control",
        r"windows security",
        r"windows defender",
        r"security (?:warning|alert)",
        r"windows protected your pc",
        r"smart\s?screen",
        r"\bpermission\b",
        r"\bfirewall\b",
        r"controlled folder access",
        r"allow (?:this )?app",
        r"run as administrator",
    )
)
_OPEN_SAVE_FG_TITLES = tuple(
    re.compile(p, re.I)
    for p in (
        r"^(?:open|save(?:\s+as)?|open\s+file|save\s+file|select\s+(?:file|folder)|"
        r"choose\s+(?:file|folder)|browse(?:\s+for)?(?:\s+folder)?|file\s+upload)"
        r"(?:\s*[-–—:(].*)?$",
    )
)
_SECURE_QUERY_TOKENS = ("password", "passcode", "pin", "secret", "пароль")


def _new_browser_session():
    """Factory for the isolated CDP browser session (tests can override)."""
    from airdrive.core.browser import BrowserSession

    return BrowserSession()


_STATE_SNAPSHOT_MAX_CHARS = 3000
_CHECKPOINTS_MAX_CHARS = 2000
_CHECKPOINT_MAX_ITEMS = 32
_CHECKPOINT_MAX_STR = 240


def _snapshot_json_safe(value: Any, *, depth: int = 0) -> Any:
    """Coerce a controller state snapshot into a bounded JSON-safe value."""
    if depth > 8:
        try:
            return str(value)[:200]
        except Exception:
            return "<unserializable>"
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= 128:
                break
            try:
                key_text = str(key)[:128]
            except Exception:
                key_text = f"key{index}"
            try:
                out[key_text] = _snapshot_json_safe(item, depth=depth + 1)
            except Exception:
                out[key_text] = "<unserializable>"
        return out
    if isinstance(value, (list, tuple)):
        return [_snapshot_json_safe(item, depth=depth + 1) for item in list(value)[:128]]
    try:
        return str(value)[:2000]
    except Exception:
        return "<unserializable>"


def state_snapshot_view(
    raw: Any, *, max_chars: int = _STATE_SNAPSHOT_MAX_CHARS
) -> tuple[str, Any]:
    """Return ``(display_text, details_value)`` for a controller state snapshot.

    Missing/empty/invalid snapshots yield ``("", None)``. Valid snapshots are
    rendered as compact JSON and truncated to roughly ``max_chars`` characters
    so calibrated controller probe constants stay visible without bloating the
    model context.
    """
    if raw is None:
        return "", None
    value = raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return "", None
        try:
            value = json.loads(text)
        except Exception:
            value = text
    try:
        safe = _snapshot_json_safe(value)
        rendered = json.dumps(safe, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        return "", None
    if len(rendered) <= max_chars:
        return rendered, safe
    suffix = "… [truncated]"
    limit = max(1, int(max_chars))
    if limit > len(suffix):
        clipped = rendered[: limit - len(suffix)] + suffix
    else:
        clipped = rendered[:limit]
    return clipped, clipped


def _bounded_checkpoint(value: Any, *, depth: int = 0) -> Any:
    """Bound one checkpoint value so details stay small and JSON-safe."""
    if depth > 4:
        return "<...>"
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, str):
        text = " ".join(value.split())
        if len(text) <= _CHECKPOINT_MAX_STR:
            return text
        return text[: _CHECKPOINT_MAX_STR - 1] + "…"
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= 16:
                break
            try:
                key_text = str(key)[:64]
            except Exception:
                key_text = f"key{index}"
            out[key_text] = _bounded_checkpoint(item, depth=depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [_bounded_checkpoint(item, depth=depth + 1) for item in list(value)[:16]]
    try:
        return _bounded_checkpoint(str(value), depth=depth + 1)
    except Exception:
        return "<unserializable>"


def checkpoints_view(
    raw: Any, *, max_chars: int = _CHECKPOINTS_MAX_CHARS
) -> tuple[str, Any]:
    """Return ``(display_text, details_value)`` for controller checkpoints.

    Only a list of strings/dicts is accepted; missing or malformed values are
    ignored so an older/invalid worker result never breaks the tool reply.
    """
    if not isinstance(raw, list) or not raw:
        return "", None
    items: list[Any] = []
    for item in raw[:_CHECKPOINT_MAX_ITEMS]:
        if isinstance(item, str):
            text = " ".join(item.split())
            if text:
                items.append(_bounded_checkpoint(text))
        elif isinstance(item, dict):
            if item:
                items.append(_bounded_checkpoint(item))
    if not items:
        return "", None
    parts: list[str] = []
    for item in items:
        if isinstance(item, str):
            parts.append(item)
        else:
            try:
                parts.append(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
            except Exception:
                parts.append("<unserializable>")
    rendered = " | ".join(parts)
    limit = max(1, int(max_chars))
    if len(rendered) <= limit:
        return rendered, items
    suffix = "… [truncated]"
    if limit > len(suffix):
        clipped = rendered[: limit - len(suffix)] + suffix
    else:
        clipped = rendered[:limit]
    return clipped, clipped


def controller_focus_preflight_error(
    foreground: Any,
    *,
    owner_pid: Any = None,
    shared_browser_pids: Any = (),
) -> str | None:
    """Return an actionable error if AirDrive's own window owns focus.

    Pure/testable: compares the foreground window PID/flags against the
    AirDrive owner PID while allowing a shared game browser window. Returns
    ``None`` when controller input may proceed.
    """
    if not isinstance(foreground, dict):
        return None
    try:
        owner = int(owner_pid if owner_pid is not None else os.getpid())
    except (TypeError, ValueError):
        owner = os.getpid()
    if owner <= 0:
        return None
    allowed: set[int] = set()
    raw_pids = shared_browser_pids or ()
    if isinstance(raw_pids, (int, float, str)):
        raw_pids = (raw_pids,)
    try:
        for raw_pid in raw_pids:
            try:
                pid = int(raw_pid or 0)
            except (TypeError, ValueError):
                continue
            if pid > 0:
                allowed.add(pid)
    except TypeError:
        pass
    try:
        fg_pid = int(foreground.get("pid") or 0)
    except (TypeError, ValueError):
        fg_pid = 0
    if fg_pid > 0 and fg_pid in allowed:
        return None
    own_flag = bool(
        foreground.get("own")
        or foreground.get("is_own")
        or foreground.get("own_window")
        or foreground.get("self_window")
    )
    if not own_flag and not (fg_pid > 0 and fg_pid == owner):
        return None
    app = str(foreground.get("app") or foreground.get("process") or "").strip()
    title = str(foreground.get("title") or "").strip()
    detail = " — ".join(part for part in (app, title) if part)
    where = f" ({_short(detail, 100)})" if detail else ""
    return (
        f"AirDrive's own window has focus{where}; the target app/game window must be focused "
        "before desktop_controller runs. Bring the target app/game window to the foreground "
        "first (AirDrive does not auto-focus it and controller keyboard input is blocked "
        "while AirDrive has focus), then retry."
    )


@dataclass
class ControlRef:
    id: str
    text: str
    x: float
    y: float
    w: float
    h: float
    source: str  # uia | ocr | coords
    automation_id: str = ""
    control_type: str = ""
    score: float = 0.0
    password: bool = False

    @property
    def secure(self) -> bool:
        return bool(self.password)

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0


def _short(text: str, n: int = 36) -> str:
    t = " ".join(str(text or "").split())
    return t if len(t) <= n else t[: max(1, n - 1)] + "…"


def _linux_window_title() -> str:
    """Title of the active X11 window (`_NET_WM_NAME`, then WM_NAME)."""
    try:
        from Xlib import X, display as xdisplay

        disp = xdisplay.Display()
        try:
            root = disp.screen().root
            prop = root.get_full_property(disp.intern_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
            wid = int(prop.value[0]) if prop is not None and prop.value else 0
            if not wid:
                return ""
            win = disp.create_resource_object("window", wid)
            name_prop = win.get_full_property(disp.intern_atom("_NET_WM_NAME"), X.AnyPropertyType)
            if name_prop is not None and name_prop.value:
                val = name_prop.value
                if isinstance(val, bytes):
                    return val.decode("utf-8", "replace")
                return str(val)
            wm_name = win.get_wm_name()
            if isinstance(wm_name, bytes):
                return wm_name.decode("utf-8", "replace")
            return str(wm_name or "")
        finally:
            try:
                disp.close()
            except Exception:
                pass
    except Exception:
        return ""


def _foreground_pid_safe() -> int:
    """PID owning the OS foreground window, or 0 when unavailable."""
    if sys.platform.startswith("linux"):
        try:
            from Xlib import X, display as xdisplay

            disp = xdisplay.Display()
            try:
                root = disp.screen().root
                prop = root.get_full_property(disp.intern_atom("_NET_ACTIVE_WINDOW"), X.AnyPropertyType)
                wid = int(prop.value[0]) if prop is not None and prop.value else 0
                if not wid:
                    return 0
                win = disp.create_resource_object("window", wid)
                pid_prop = win.get_full_property(disp.intern_atom("_NET_WM_PID"), X.AnyPropertyType)
                return int(pid_prop.value[0]) if pid_prop is not None and pid_prop.value else 0
            finally:
                try:
                    disp.close()
                except Exception:
                    pass
        except Exception:
            return 0
    if sys.platform != "win32":
        return 0
    try:
        user32 = ctypes.windll.user32
        user32.GetForegroundWindow.restype = ctypes.c_void_p
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return 0
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid))
        return int(pid.value)
    except Exception:
        return 0


def _foreground_dialog_kind(info: dict[str, Any]) -> tuple[str, str] | None:
    """(kind, label) for a security/permission dialog or Open/Save dialog."""
    app = str((info or {}).get("app") or "").strip().casefold()
    if app.endswith(".exe"):
        app = app[:-4]
    title = " ".join(str((info or {}).get("title") or "").split())
    if app in _SECURITY_FG_APPS or any(rx.search(title) for rx in _SECURITY_FG_TITLES):
        return "security", f"{app or 'dialog'} — {title or 'security dialog'}"
    if any(rx.match(title) for rx in _OPEN_SAVE_FG_TITLES):
        return "file_dialog", f"{app or 'dialog'} — {title}"
    return None


_SHELL_OVERLAY_APPS = frozenset(
    {
        "shellexperiencehost",
        "startmenuexperiencehost",
        "searchhost",
        "searchapp",
        "shellhost",
        "lockapp",
    }
)


def _is_shell_overlay(info: dict[str, Any]) -> bool:
    app = str((info or {}).get("app") or "").strip().casefold()
    if app.endswith(".exe"):
        app = app[:-4]
    return app in _SHELL_OVERLAY_APPS


def _dismiss_shell_overlay_escape() -> bool:
    """Best-effort Escape tap to close a Windows shell flyout (Win32 only)."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        user32.keybd_event(0x1B, 0, 0, None)
        time.sleep(0.02)
        user32.keybd_event(0x1B, 0, 2, None)
        return True
    except Exception:
        return False


def foreground_window_info() -> dict[str, Any]:
    """Foreground app process name and window title (best effort)."""
    app = None
    title = ""
    try:
        app = open_targets.foreground_app_name()
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        title = _linux_window_title()
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = ctypes.c_void_p
            hwnd = user32.GetForegroundWindow()
            if hwnd:
                buf = ctypes.create_unicode_buffer(512)
                user32.GetWindowTextW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
                user32.GetWindowTextW(hwnd, buf, 512)
                title = buf.value or ""
        except Exception:
            pass
    return {"app": app, "title": title, "pid": _foreground_pid_safe()}


def _open_target_matches(target: str, info: dict[str, Any]) -> bool:
    """Whether the target app/URL/folder token matches the foreground app or title."""
    raw = " ".join(str(target or "").split()).casefold()
    if not raw:
        return False
    app = str((info or {}).get("app") or "").casefold()
    title = str((info or {}).get("title") or "").casefold()
    hay = app + "\n" + title
    if not hay.strip():
        return False
    candidates: set[str] = set()
    if len(raw) >= 2:
        candidates.add(raw)
    stripped = re.sub(r"^[a-z][a-z0-9+.-]*://", "", raw)
    stripped = stripped.split("?", 1)[0].split("#", 1)[0].strip("/")
    if stripped:
        candidates.add(stripped)
        host = stripped.split("/", 1)[0]
        if host:
            candidates.add(host)
            if host.startswith("www."):
                candidates.add(host[4:])
    for cand in list(candidates):
        if cand.endswith(".exe") and len(cand) > 4:
            candidates.add(cand[:-4])
    for token in re.split(r"[^a-z0-9]+", raw):
        if len(token) >= 4:
            candidates.add(token)
    return any(len(cand) >= 2 and cand in hay for cand in candidates)


def _overlaps(a: ControlRef, b: ControlRef) -> bool:
    ax1, ay1 = a.x, a.y
    ax2, ay2 = a.x + a.w, a.y + a.h
    bx1, by1 = b.x, b.y
    bx2, by2 = b.x + b.w, b.y + b.h
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    if inter <= 0:
        return False
    smaller = min(max(1.0, a.w * a.h), max(1.0, b.w * b.h))
    return inter / smaller >= 0.5


def _pretty_type(control_type: str) -> str:
    t = str(control_type or "").strip()
    if t.endswith("Control"):
        t = t[:-7]
    return t or "control"


def ocr_candidates(result: ocr.OcrResult | None, query: str, *, limit: int = 8) -> list[tuple[float, ocr.OcrTarget]]:
    """Rank OCR lines/word spans against ``query`` for generic grounding."""
    if result is None or not result.lines:
        return []
    qn = ocr.norm_label(query)
    if not qn:
        return []
    q_tokens = [t for t in qn.split() if t]
    names = ocr.target_names(query)
    width = float(result.width or 0)
    height = float(result.height or 0)
    found: dict[tuple[int, int, int, int], tuple[float, ocr.OcrTarget]] = {}

    def add(text: str, x: float, y: float, w: float, h: float, score: float) -> None:
        if w <= 1.0 or h <= 1.0:
            return
        if width > 0 and height > 0:
            x = min(max(0.0, x), width)
            y = min(max(0.0, y), height)
            w = min(w, width - x)
            h = min(h, height - y)
        if w <= 1.0 or h <= 1.0:
            return
        key = (int(round(x / 2.0)), int(round(y / 2.0)), int(round(w / 2.0)), int(round(h / 2.0)))
        prev = found.get(key)
        if prev is not None and prev[0] >= score:
            return
        found[key] = (score, ocr.OcrTarget(text=text or query, x=x, y=y, w=w, h=h))

    for line in result.lines:
        text = " ".join(line.text.split())
        ln = ocr.norm_label(text)
        if not ln:
            continue
        if ln in names:
            score = 100.0
        elif q_tokens and all(t in ln.split() for t in q_tokens):
            ltoks = ln.split()
            score = 78.0 + 8.0 * (len(q_tokens) / max(1, len(ltoks)))
        elif qn in ln:
            score = 86.0 + 8.0 * (len(qn) / max(1, len(ln)))
        else:
            ratio = difflib.SequenceMatcher(None, qn, ln).ratio()
            if len(qn) < 3 or ratio < 0.56:
                continue
            score = 50.0 + 30.0 * ratio
        x, y, w, h = line.rect
        add(text, x, y, w, h, score)

        # Interior word spans for queries like "Save" in a longer toolbar line.
        words = list(line.words)
        if len(words) > 1 and len(words) <= 18 and q_tokens:
            normalized = [ocr.norm_label(word.text) for word in words]
            for n in range(1, min(4, len(q_tokens), len(words)) + 1):
                for i in range(0, len(words) - n + 1):
                    joined = " ".join(t for t in normalized[i : i + n] if t)
                    if joined and (joined in names or joined == qn):
                        span = words[i : i + n]
                        x1 = min(w.x for w in span)
                        y1 = min(w.y for w in span)
                        x2 = max(w.x + w.w for w in span)
                        y2 = max(w.y + w.h for w in span)
                        add(
                            " ".join(w.text for w in span),
                            x1,
                            y1,
                            max(0.0, x2 - x1),
                            max(0.0, y2 - y1),
                            98.0 if joined in names else 94.0,
                        )
    ranked = sorted(found.values(), key=lambda pair: pair[0], reverse=True)
    return ranked[:limit]


_REF_KEYS = frozenset({"$from_step", "path"})
_PATH_SEGMENT = re.compile(r"^[A-Za-z0-9_-]+$")


def _validate_step_ref(ref: dict[str, Any], *, step_index: int) -> tuple[int, str, list[str]]:
    extra = sorted(str(key) for key in set(ref) - _REF_KEYS)
    if extra:
        raise ToolError("Invalid step reference: unexpected key(s) " + ", ".join(extra))
    raw_from = ref.get("$from_step")
    if isinstance(raw_from, bool) or not isinstance(raw_from, int):
        raise ToolError("Step reference $from_step must be an earlier step number.")
    from_step = raw_from
    if from_step < 1 or from_step >= step_index:
        raise ToolError(
            f"Step reference $from_step={from_step} must name an earlier step "
            f"(1-{step_index - 1}); forward or self references are not allowed."
        )
    path = ref.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ToolError("Step reference needs a non-empty path string like 'details.candidates.0.id'.")
    segments = path.strip().split(".")
    if any(not _PATH_SEGMENT.match(seg) for seg in segments):
        raise ToolError(f"Invalid step reference path {path!r}.")
    return from_step, path.strip(), segments


def _validate_step_refs(value: Any, *, step_index: int) -> None:
    if isinstance(value, dict):
        if "$from_step" in value:
            _validate_step_ref(value, step_index=step_index)
            return
        for item in value.values():
            _validate_step_refs(item, step_index=step_index)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_step_refs(item, step_index=step_index)


def _resolve_step_ref(
    ref: dict[str, Any],
    *,
    step_index: int,
    retained: dict[int, dict[str, Any]],
) -> Any:
    """Resolve one {$from_step, path} reference against prior step results."""
    from_step, path, segments = _validate_step_ref(ref, step_index=step_index)
    result = retained.get(from_step)
    if result is None:
        raise ToolError(f"Step {from_step} has no retained result to reference.")
    if result.get("isError"):
        raise ToolError(f"Step {from_step} failed; its result cannot be referenced.")
    current: Any = result
    for seg in segments:
        if isinstance(current, dict):
            if seg not in current:
                raise ToolError(f"Step {from_step} result has no path {path!r}.")
            current = current[seg]
        elif isinstance(current, (list, tuple)):
            if not seg.isdigit():
                raise ToolError(f"Step {from_step} path {path!r} expected a list index at {seg!r}.")
            idx = int(seg)
            if idx >= len(current):
                raise ToolError(f"Step {from_step} path {path!r} index {idx} is out of range.")
            current = current[idx]
        else:
            raise ToolError(f"Step {from_step} path {path!r} is not available at {seg!r}.")
    if current is None:
        raise ToolError(f"Step {from_step} path {path!r} resolved to null.")
    return copy.deepcopy(current)


def _resolve_step_refs(
    value: Any,
    *,
    step_index: int,
    retained: dict[int, dict[str, Any]],
) -> Any:
    if isinstance(value, dict):
        if "$from_step" in value:
            return _resolve_step_ref(value, step_index=step_index, retained=retained)
        return {
            key: _resolve_step_refs(item, step_index=step_index, retained=retained)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_resolve_step_refs(item, step_index=step_index, retained=retained) for item in value]
    if isinstance(value, tuple):
        return tuple(_resolve_step_refs(item, step_index=step_index, retained=retained) for item in value)
    return value


class PiToolHost:
    """Executes one desktop tool call from Pi and returns AgentToolResult fields."""

    def __init__(
        self,
        engine,
        *,
        executor,
        killswitch,
        gate,
        mode: str,
        task_text: str,
        browser_session: Any = None,
    ):
        self.engine = engine
        self.executor = executor
        self.killswitch = killswitch
        self.gate = gate
        self.mode = mode
        self.task_text = task_text or ""
        self.guide = mode == "guide"
        self.dry_run = mode == "dry-run"
        self.live = mode == "drive" and not self.guide
        self.display = getattr(engine, "display", None)
        self._last_frame: Any = None
        self.bridge = engine.bridge
        self._refs: dict[str, ControlRef] = {}
        self._ref_order: list[str] = []
        self._ref_seq = 0
        self.tool_calls = 0
        self.last_summary = ""
        self.speculative = False
        self.mutated = False
        self.limit_check: Any = None
        self._controller_runs = 0
        self._controller_worker_warmed = False
        self._secure_ctx_sig: tuple[str, str] | None = None
        self._secure_ctx_active = False
        self._uia_probe_done = False
        self._uia_known_slow = False
        self._browser: Any = browser_session
        self._browser_shared = browser_session is not None
        self._dispatch = {
            "desktop_observe": self.desktop_observe,
            "desktop_find_control": self.desktop_find_control,
            "desktop_point": self.desktop_point,
            "desktop_click": self.desktop_click,
            "desktop_drag": self.desktop_drag,
            "desktop_scroll": self.desktop_scroll,
            "desktop_type": self.desktop_type,
            "desktop_keys": self.desktop_keys,
            "desktop_open": self.desktop_open,
            "desktop_draw": self.desktop_draw,
            "desktop_answer": self.desktop_answer,
            "desktop_wait": self.desktop_wait,
            "desktop_hover": self.desktop_hover,
            "desktop_screenshot": self.desktop_screenshot,
            "desktop_verify": self.desktop_verify,
            "desktop_sequence": self.desktop_sequence,
            "desktop_controller": self.desktop_controller,
            "desktop_browser": self.desktop_browser,
            "desktop_skill": self.desktop_skill,
            "desktop_memory": self.desktop_memory,
        }

    def set_speculative(self, enabled: bool) -> None:
        """Mark whether this host is serving a provisional (speculative) run.

        While speculative, only observation/annotation tools are allowed so a
        mid-utterance partial can never click, type, open or otherwise mutate
        the desktop before the user's final transcript arrives.
        """
        self.speculative = bool(enabled)

    def set_limit_check(self, check: Any) -> None:
        """Install a synchronous budget/abort predicate checked before dispatch."""
        self.limit_check = check

    def set_limit_reason(self, reason: str | None) -> None:
        """Set (or clear) a static budget/abort reason checked before dispatch."""
        self.limit_check = str(reason) if reason else None

    def _limit_message(self) -> str | None:
        check = self.limit_check
        if check is None:
            return None
        try:
            reason = check() if callable(check) else check
        except Exception:
            return "Task was stopped."
        return str(reason) if reason else None

    def _speculative_allows(self, name: str, args: Any) -> bool:
        if name in _SPECULATIVE_ALLOWED:
            return True
        if name == "desktop_browser":
            action = str(args.get("action") or "").strip().lower() if isinstance(args, dict) else ""
            return action in _BROWSER_READ_ONLY
        if name == "desktop_memory":
            action = str(args.get("action") or "list").strip().lower() if isinstance(args, dict) else "list"
            return action == "list"
        if name == "desktop_sequence":
            steps = args.get("steps") if isinstance(args, dict) else None
            if not isinstance(steps, list) or not steps:
                return False
            for step in steps:
                if not isinstance(step, dict):
                    return False
                tool = str(step.get("tool") or "").strip()
                if tool not in _SPECULATIVE_ALLOWED:
                    return False
            return True
        return False

    def _check_speculative(self, name: str, args: Any) -> None:
        if not self.speculative or self._speculative_allows(name, args):
            return
        detail = ""
        if name == "desktop_sequence" and isinstance(args, dict):
            steps = args.get("steps")
            if isinstance(steps, list):
                bad = [
                    str(step.get("tool") or "")
                    for step in steps
                    if isinstance(step, dict)
                    and str(step.get("tool") or "").strip() not in _SPECULATIVE_ALLOWED
                ]
                if bad:
                    detail = f" (step {bad[0]!r} has side effects)"
        raise ToolError(
            f"Speculative run (provisional voice partial) cannot use {name!r}{detail}; "
            "wait for the final request before acting."
        )

    # ---------------- dispatch ----------------
    async def _wait_if_paused(self) -> None:
        fn = getattr(self.engine, "_wait_if_paused", None)
        if not callable(fn):
            return
        outcome = fn()
        if hasattr(outcome, "__await__"):
            await outcome

    async def call(self, name: str, args: Any, tool_call_id: str = "") -> dict[str, Any]:
        self.tool_calls += 1
        args = args if isinstance(args, dict) else {}
        try:
            await self._wait_if_paused()
            self._check_alive()
            self._check_speculative(str(name), args)
            fn = self._dispatch.get(str(name))
            if fn is None:
                raise ToolError(f"Unknown tool: {name}")
            result = await fn(args)
            if not isinstance(result, dict):
                result = {"text": str(result)}
            result.setdefault("text", "ok")
            result.setdefault("details", {})
            result.setdefault("isError", False)
            return result
        except ToolError as exc:
            return {"text": f"Error: {exc}", "details": {"ok": False, "error": str(exc)}, "isError": True}
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {
                "text": f"Error: {type(exc).__name__}: {exc}",
                "details": {"ok": False, "error": str(exc)},
                "isError": True,
            }

    def _check_alive(self) -> None:
        if getattr(self.engine, "_shutdown_requested", False) or self.killswitch.stopped:
            self._close_browser_sync()
            raise ToolError("Task was stopped.")
        reason = self._limit_message()
        if reason:
            raise ToolError(reason)

    def _ensure_mutating(self) -> None:
        if self.guide:
            raise ToolError(
                "Guide mode only observes, answers and annotates; it never clicks, types, presses keys, "
                "scrolls, drags, opens apps or copies the screen."
            )

    async def _fresh_frame(self):
        frame = await self.engine._fresh_frame(1.0)
        if frame is None:
            raise ToolError("No screen frame is available yet. Wait briefly and call desktop_observe again.")
        self._last_frame = frame
        return frame

    def _freshness(self, frame) -> dict[str, Any]:
        """Freshness metadata for a frame (never required by callers)."""
        meta = getattr(frame, "meta", None) or {}
        out: dict[str, Any] = {}
        seq = getattr(frame, "seq", None)
        if seq is None:
            seq = meta.get("frame_seq")
        if seq is not None:
            try:
                out["frame_seq"] = int(seq)
            except (TypeError, ValueError):
                pass
        changed = getattr(frame, "changed", None)
        if changed is None:
            changed = meta.get("changed")
        if changed is not None:
            out["changed"] = bool(changed)
        age = meta.get("age_ms")
        if age is None:
            t = getattr(frame, "t", None)
            clock = getattr(self.engine, "clock", None)
            now = None
            if clock is not None and hasattr(clock, "now"):
                try:
                    now = float(clock.now())
                except Exception:
                    now = None
            if t is not None and now is not None:
                age = max(0.0, (now - float(t)) * 1000.0)
        if age is not None:
            try:
                out["age_ms"] = round(float(age), 1)
            except (TypeError, ValueError):
                pass
        return out

    @staticmethod
    def _frame_seq(frame: Any) -> int | None:
        if frame is None:
            return None
        seq = getattr(frame, "seq", None)
        if seq is None:
            meta = getattr(frame, "meta", None) or {}
            seq = meta.get("frame_seq")
        if seq is None:
            return None
        try:
            return int(seq)
        except (TypeError, ValueError):
            return None

    async def _wait_newer_frame(self, before_seq: int, timeout: float):
        deadline = time.monotonic() + max(0.0, float(timeout))
        latest = None
        while True:
            frame = await self._safe_fresh_frame()
            if frame is not None:
                latest = frame
                seq = self._frame_seq(frame)
                if seq is not None and seq != before_seq:
                    return frame
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return latest
            await asyncio.sleep(min(POST_ACTION_FRAME_POLL_S, remaining))

    async def _wait_frame_after(self, prev_seq: int, timeout: float):
        """Wait for a ring frame newer than ``prev_seq`` (screenshot guarantee)."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        latest = await self._fresh_frame()
        if self._frame_seq(latest) != prev_seq:
            return latest
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return latest
            await asyncio.sleep(min(POST_ACTION_FRAME_POLL_S, remaining))
            try:
                candidate = await self.engine._fresh_frame(min(0.05, POST_ACTION_FRAME_POLL_S))
            except asyncio.CancelledError:
                raise
            except Exception:
                return latest
            if candidate is not None:
                latest = candidate
                self._last_frame = candidate
                if self._frame_seq(candidate) != prev_seq:
                    return candidate

    def _controller_worker_key(self) -> str:
        return f"airdrive-{os.getpid()}-{id(self.engine)}"

    async def _prewarm_controller_worker(self, timeout_s: float = 12.0) -> bool:
        """Start the persistent controller worker ahead of the first run."""
        if self._controller_worker_warmed:
            return True
        if getattr(self.engine, "capturer", None) is None:
            return False
        config = {
            "worker_key": self._controller_worker_key(),
            "seconds": 1,
            "owner_pid": os.getpid(),
            "reset_state": False,
        }
        try:
            outcome = await script_runner.run_controller_subprocess(
                _CONTROLLER_WARM_CODE,
                config,
                timeout_s=timeout_s,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            return False
        # A failed warm run (worker unavailable) must not be cached as warm;
        # the real controller call will retry and surface its own error.
        if isinstance(outcome, dict) and outcome.get("ok"):
            self._controller_worker_warmed = True
            return True
        return False

    def _secure_scan_context(self, win: dict[str, Any] | None) -> bool:
        info = win if isinstance(win, dict) else self._foreground_info_safe()
        sig = (
            str(info.get("app") or "").strip().casefold(),
            " ".join(str(info.get("title") or "").split()).casefold(),
        )
        if sig != self._secure_ctx_sig:
            self._secure_ctx_sig = sig
            self._secure_ctx_active = False
        if self._secure_ctx_active:
            return True
        if _SECURE_CONTEXT_RE.search(self.task_text or ""):
            self._secure_ctx_active = True
            return True
        if _SECURE_CONTEXT_RE.search(f"{sig[0]} {sig[1]}"):
            self._secure_ctx_active = True
            return True
        return False

    def _secure_has_text_rows(self, ocr_res: Any) -> bool:
        if ocr_res is None or getattr(ocr_res, "empty", True):
            return False
        for line in getattr(ocr_res, "lines", ()) or ():
            try:
                text = " ".join(str(getattr(line, "text", "") or "").split())
            except Exception:
                continue
            if text and is_secure_control({"text": text, "control_type": "Text"}):
                return True
        return False

    async def _secure_rows_for_screenshot(
        self,
        frame: Any,
        *,
        ocr_res: Any = None,
        win: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Secure rows for screenshot redaction without a UIA walk on normal screens."""
        if ocr_res is None:
            try:
                ocr_res = await self.engine._read_ocr(frame)
            except asyncio.CancelledError:
                raise
            except Exception:
                ocr_res = None
        rows = self._secure_rows_from_lines(
            getattr(ocr_res, "lines", ()) if ocr_res is not None else ()
        )
        info = win if isinstance(win, dict) else self._foreground_info_safe()
        if self._secure_has_text_rows(ocr_res):
            self._secure_ctx_sig = (
                str(info.get("app") or "").strip().casefold(),
                " ".join(str(info.get("title") or "").split()).casefold(),
            )
            self._secure_ctx_active = True
        secure_ctx = self._secure_scan_context(info)
        if not secure_ctx and self._uia_known_slow:
            return rows
        if win is not None:
            disp = self._display_tuple(frame)
            try:
                fw, fh = int(frame.width), int(frame.height)
            except Exception:
                fw = fh = 0
            all_cands: list[Any] = []
            query_timeout = (
                UIA_SECURE_TIMEOUT_S if secure_ctx else UIA_PROBE_TIMEOUT_S
            )
            for query in _SECURE_QUERY_TOKENS:
                started = time.monotonic()
                try:
                    cands = await self._uia_candidates(
                        query,
                        display=disp,
                        frame_w=fw,
                        frame_h=fh,
                        timeout=query_timeout,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    cands = []
                all_cands.extend(cands or ())
                elapsed = time.monotonic() - started
                # The first query walks the UIA tree and fills the snapshot
                # cache; if it is slow, don't queue four more slow walks and
                # remember that ordinary screenshot scans should skip UIA.
                if elapsed >= query_timeout * 0.9:
                    if not secure_ctx:
                        self._uia_known_slow = True
                    self._uia_probe_done = True
                    break
                if elapsed >= UIA_SLOW_THRESHOLD_S and not secure_ctx:
                    self._uia_known_slow = True
                    self._uia_probe_done = True
                    break
                self._uia_probe_done = True
            rows.extend(self._secure_rows_from_uia(all_cands))
        else:
            if self._uia_known_slow and not secure_ctx:
                return rows
            rows.extend(
                await self._secure_rows_for_frame(frame, ocr_res=ocr_res, include_uia=True)
            )
        return rows

    @staticmethod
    def _secure_rows_from_uia(cands: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        for target in cands or ():
            if not is_secure_control(target):
                continue
            try:
                x = float(getattr(target, "x"))
                y = float(getattr(target, "y"))
                w = float(getattr(target, "w"))
                h = float(getattr(target, "h"))
            except Exception:
                continue
            text = str(getattr(target, "text", "") or "")
            key = (round(x, 1), round(y, 1), round(w, 1), round(h, 1), text)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "name": text,
                    "text": text,
                    "automation_id": str(getattr(target, "automation_id", "") or ""),
                    "control_type": str(getattr(target, "control_type", "") or ""),
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "password": bool(getattr(target, "password", False)),
                    "source": "uia",
                }
            )
        return out
    def _display_tuple(
        self, frame: Any = None
    ) -> tuple[float, float, float, float]:
        try:
            disp = getattr(self.engine, "display", None)
        except Exception:
            disp = None
        if disp is None:
            source = frame if frame is not None else getattr(self, "_last_frame", None)
            if source is not None:
                disp = getattr(source, "display", None)
        if disp is None:
            disp = self.display
        if disp is None:
            return (0.0, 0.0, 0.0, 0.0)
        try:
            return (
                float(disp.x),
                float(disp.y),
                float(disp.width_pt),
                float(disp.height_pt),
            )
        except Exception:
            return (0.0, 0.0, 0.0, 0.0)

    def _register(self, ref: ControlRef) -> ControlRef:
        self._ref_seq += 1
        ref.id = f"c{self._ref_seq}"
        self._refs[ref.id] = ref
        self._ref_order.append(ref.id)
        while len(self._ref_order) > 400:
            old = self._ref_order.pop(0)
            self._refs.pop(old, None)
        return ref

    def _from_uia(self, target, *, source: str = "uia") -> ControlRef:
        text = str(getattr(target, "text", "") or "")
        control_type = str(getattr(target, "control_type", "") or "")
        return self._register(
            ControlRef(
                id="",
                text=text,
                x=float(getattr(target, "x", 0.0)),
                y=float(getattr(target, "y", 0.0)),
                w=float(getattr(target, "w", 0.0)),
                h=float(getattr(target, "h", 0.0)),
                source=source,
                automation_id=str(getattr(target, "automation_id", "") or ""),
                control_type=control_type,
                score=float(getattr(target, "score", 0.0) or 0.0),
                password=bool(is_secure_control(target)),
            )
        )

    def _from_ocr(self, target: ocr.OcrTarget, score: float = 90.0) -> ControlRef:
        text = str(getattr(target, "text", "") or "")
        return self._register(
            ControlRef(
                id="",
                text=text,
                x=float(target.x),
                y=float(target.y),
                w=float(target.w),
                h=float(target.h),
                source="ocr",
                control_type="Text",
                score=float(score),
                password=bool(is_secure_control({"text": text, "control_type": "Text"})),
            )
        )

    def _as_details(self, ref: ControlRef) -> dict[str, Any]:
        cx, cy = ref.center
        protected = bool(getattr(ref, "password", False) or is_secure_control(ref))
        return {
            "id": ref.id,
            "source": ref.source,
            "text": ref.text,
            "control_type": ref.control_type,
            "automation_id": ref.automation_id,
            "rect": [round(ref.x, 1), round(ref.y, 1), round(ref.w, 1), round(ref.h, 1)],
            "center": [round(cx, 1), round(cy, 1)],
            "score": round(ref.score, 1),
            "password": protected,
            "secure": protected,
        }

    def _as_line(self, ref: ControlRef) -> str:
        cx, cy = ref.center
        kind = _pretty_type(ref.control_type)
        extra = f' auto_id={ref.automation_id!r}' if ref.automation_id else ""
        if ref.source == "uia":
            extra += f" score={ref.score:.0f}"
        if getattr(ref, "password", False) or is_secure_control(ref):
            extra += " [password/secure field — protected; typing refused]"
        return (
            f"[{ref.id}] {ref.source} {kind} {_short(ref.text, 70)!r} "
            f"center=({cx:.0f},{cy:.0f}) rect=({ref.x:.0f},{ref.y:.0f},{ref.w:.0f},{ref.h:.0f}){extra}"
        )

    # ---------------- grounding ----------------
    async def _uia_service_obj(self):
        ensure = getattr(self.engine, "_ensure_uia_service_async", None)
        svc = None
        try:
            if callable(ensure):
                svc = await ensure()
            else:
                fn = getattr(self.engine, "_uia_service", None)
                if callable(fn):
                    svc = fn()
        except asyncio.CancelledError:
            raise
        except Exception:
            svc = None
        return svc

    async def _uia_candidates(self, query: str, **kwargs: Any) -> list[Any]:
        svc = await self._uia_service_obj()
        if svc is None:
            fn = getattr(self.engine, "_uia_service", None)
            svc = fn() if callable(fn) else None
        if svc is None:
            return []
        kwargs.setdefault("timeout", UIA_CANDIDATE_TIMEOUT_S)
        started = time.monotonic()
        result = await svc.candidates(query, **kwargs)
        if time.monotonic() - started >= UIA_SLOW_THRESHOLD_S:
            self._uia_known_slow = True
        return result

    async def _prewarm_uia_probe(self, frame: Any = None) -> None:
        """Probe UIA speed during the first model turn; slow walks are skipped."""
        if self._uia_probe_done or self._uia_known_slow or frame is None:
            return
        self._uia_probe_done = True
        try:
            disp = self._display_tuple(frame)
            fw, fh = int(frame.width), int(frame.height)
        except Exception:
            return
        started = time.monotonic()
        try:
            await self._uia_candidates(
                "password",
                display=disp,
                frame_w=fw,
                frame_h=fh,
                timeout=UIA_PROBE_TIMEOUT_S,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            self._uia_probe_done = False
            return
        if time.monotonic() - started >= UIA_PROBE_TIMEOUT_S * 0.9:
            self._uia_known_slow = True

    async def _native_ocr(self, frame) -> ocr.OcrResult | None:
        fn = getattr(self.engine, "_read_ocr_native", None)
        if not callable(fn):
            return None
        try:
            result = await fn(frame)
        except asyncio.CancelledError:
            raise
        except Exception:
            return None
        if result is None or getattr(result, "empty", True):
            return None
        return result

    async def _revalidate(self, ref: ControlRef, frame) -> ControlRef:
        if ref.source == "coords":
            return ref
        cx, cy = ref.center
        if ref.source == "ocr":
            res = await self.engine._read_ocr(frame)
            hit = ocr.find_label(res, ref.text, near=(cx, cy), max_dist=95.0) if not res.empty else None
            if hit is None:
                native = await self._native_ocr(frame)
                if native is not None:
                    hit = ocr.find_label(native, ref.text, near=(cx, cy), max_dist=95.0)
            if hit is not None:
                return ControlRef(
                    id=ref.id,
                    text=ref.text,
                    x=float(hit.x),
                    y=float(hit.y),
                    w=float(hit.w),
                    h=float(hit.h),
                    source="ocr",
                    control_type=ref.control_type or "Text",
                    score=95.0,
                    password=bool(ref.password or is_secure_control(ref)),
                )
        else:
            query = ref.automation_id or ref.text
            cur = await self.engine._read_uia(query, frame)
            if cur is None and ref.automation_id and ref.text:
                cur = await self.engine._read_uia(ref.text, frame)
            if cur is not None:
                tcx, tcy = float(cur.x + cur.w / 2.0), float(cur.y + cur.h / 2.0)
                if math.hypot(tcx - cx, tcy - cy) <= 110.0:
                    return ControlRef(
                        id=ref.id,
                        text=ref.text or str(cur.text or ""),
                        x=float(cur.x),
                        y=float(cur.y),
                        w=float(cur.w),
                        h=float(cur.h),
                        source="uia",
                        automation_id=ref.automation_id or str(cur.automation_id or ""),
                        control_type=ref.control_type or str(cur.control_type or ""),
                        score=float(cur.score or ref.score),
                        password=bool(ref.password or is_secure_control(ref) or is_secure_control(cur)),
                    )
        raise ToolError(
            f"Control {ref.id or 'target'} ({_short(ref.text, 40)!r}) moved or is no longer visible. "
            "Call desktop_observe or desktop_find_control again."
        )

    async def _resolve_label(self, query: str, frame, *, role: str = "") -> ControlRef:
        query = query.strip()
        if not query:
            raise ToolError("Target label is empty.")
        role_norm = role.strip().lower().replace("control", "")
        allow_ocr = not role_norm or role_norm in ("text", "ocr", "label", "any")
        ocr_res: ocr.OcrResult | None = None
        if allow_ocr:
            ocr_res = await self.engine._read_ocr(frame)
            hit = ocr.find_label(ocr_res, query) if not ocr_res.empty else None
            if hit is None:
                native = await self._native_ocr(frame)
                if native is not None:
                    ocr_res = native
                    hit = ocr.find_label(native, query)
            if hit is not None:
                return self._from_ocr(hit, score=100.0)
        if not role_norm or role_norm not in ("text", "ocr", "label"):
            target = await self.engine._read_uia(query, frame)
            if target is not None:
                if not role_norm or role_norm in (target.control_type or "").lower():
                    return self._from_uia(target)
        # Ambiguity/fuzzy fallback: collect candidates and only take a clear winner.
        uia_cands = await self._uia_candidates(
            query,
            display=self._display_tuple(frame),
            frame_w=frame.width,
            frame_h=frame.height,
        )
        ocr_cands: list[tuple[float, ocr.OcrTarget]] = []
        if allow_ocr:
            ocr_cands = ocr_candidates(ocr_res, query, limit=10)
        merged: list[tuple[float, str, Any]] = []
        for t in uia_cands:
            if role_norm and role_norm not in (t.control_type or "").lower():
                continue
            merged.append((float(t.score or 0.0), "uia", t))
        for score, t in ocr_cands:
            merged.append((float(score), "ocr", t))
        merged.sort(key=lambda item: item[0], reverse=True)
        if merged:
            top_score, top_source, top_obj = merged[0]
            second = merged[1][0] if len(merged) > 1 else 0.0
            if top_score >= 85.0 and (len(merged) == 1 or top_score - second >= 10.0):
                return self._from_uia(top_obj) if top_source == "uia" else self._from_ocr(top_obj, top_score)
        raise ToolError(
            f"I couldn't uniquely locate {query!r}. Call desktop_find_control to get a control_id, "
            "or pass x/y coordinates from the current screenshot."
        )

    async def _resolve_ref(self, args: dict[str, Any], frame, *, role: str = "") -> ControlRef:
        cid = str(args.get("control_id") or "").strip()
        target = args.get("target")
        if not cid and isinstance(target, str) and re.fullmatch(r"c\d+", target.strip()):
            cid = target.strip()
        if cid:
            ref = self._refs.get(cid)
            if ref is None:
                raise ToolError(f"Unknown control_id {cid!r}. Call desktop_find_control first; ids expire with the screen.")
            return await self._revalidate(ref, frame)
        x = args.get("x")
        y = args.get("y")
        if x is not None or y is not None:
            if x is None or y is None:
                raise ToolError("Provide both x and y coordinates.")
            try:
                fx, fy = float(x), float(y)
            except (TypeError, ValueError):
                raise ToolError("x and y must be numbers.") from None
            ix, iy = int(round(fx)), int(round(fy))
            if not (0 <= ix < int(frame.width) and 0 <= iy < int(frame.height)):
                raise ToolError(f"Point ({ix},{iy}) is outside the screenshot ({frame.width}x{frame.height}).")
            return ControlRef(
                id="",
                text=f"({ix},{iy})",
                x=ix,
                y=iy,
                w=1.0,
                h=1.0,
                source="coords",
            )
        if isinstance(target, str) and target.strip():
            return await self._resolve_label(target, frame, role=role)
        raise ToolError("Provide control_id, target label, or x/y coordinates.")

    # ---------------- commands / safety ----------------
    def _parse(self, line: str, frame) -> Command:
        parsed = parse_line(line, width=int(frame.width), height=int(frame.height))
        if not isinstance(parsed, Command):
            reason = getattr(parsed, "reason", None) or getattr(parsed, "error", None)
            raise ToolError(str(reason or f"Could not parse command: {line[:120]}"))
        return parsed

    async def _gate(self, cmd: Command, frame, ref: ControlRef | None = None) -> None:
        gate = self.gate
        if gate is None:
            return
        under = ""
        if ref is not None and ref.source != "coords":
            under = f'{_pretty_type(ref.control_type)} "{ref.text}"'
        try:
            app = open_targets.foreground_app_name()
        except Exception:
            app = None
        try:
            if (not gate.confirmations) or (not self.live):
                # YOLO/dry-run never asks for confirmations, so the expensive
                # risk model cannot change the outcome. ``finalize`` still
                # re-runs the deny/close/typed-line rules through
                # ``ordered_verdict`` and asks for quit/close shortcuts in
                # live YOLO mode; deny rules remain enforced.
                from airdrive.core.safety.gate import Verdict

                verdict = await gate.finalize(cmd, Verdict("allow", "", None, 0.0, "rules-only"))
            else:
                assessed = await gate.assess(cmd, frame, self.task_text, under=under, app=app)
                verdict = await gate.finalize(cmd, assessed)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise ToolError(f"Safety check failed: {type(exc).__name__}: {exc}") from None
        if verdict.action == "deny":
            raise ToolError(f"Blocked by safety: {verdict.reason or 'not allowed'}")
        if verdict.action == "confirm" and self.live:
            raise ToolError(f"Confirmation required but not granted: {verdict.reason or 'confirmation declined'}")

    def _guard_own_pointer_command(self, cmd: Command, frame) -> None:
        """Never operate AirDrive's own windows (orb/menu/Stop) with agent input."""
        if not self.live:
            return
        verb = cmd.verb
        if verb not in ("move", "click", "double", "drag", "scroll"):
            return
        from airdrive.core.act.mapping import frame_to_screen

        disp = self._display_tuple(frame)
        try:
            fw = float(frame.width)
            fh = float(frame.height)
        except (TypeError, ValueError):
            return
        if fw <= 0 or fh <= 0:
            return
        if verb == "drag":
            points = [
                (cmd.args.get("x1"), cmd.args.get("y1"), "drag start"),
                (cmd.args.get("x2"), cmd.args.get("y2"), "drag end"),
            ]
        else:
            points = [(cmd.args.get("x"), cmd.args.get("y"), verb)]
        owner = os.getpid()
        for px, py, label in points:
            if px is None or py is None:
                continue
            try:
                screen = frame_to_screen(float(px), float(py), disp, fw, fh)
            except (TypeError, ValueError):
                continue
            if screen is None:
                continue
            if point_is_own_window(screen[0], screen[1], owner):
                raise ToolError(
                    "Refused to interact with AirDrive's own window at "
                    f"({screen[0]:.0f},{screen[1]:.0f}) during {label}; never click, move over or "
                    "press AirDrive's own menu or Stop button. Target the app window instead."
                )

    async def _execute(self, cmd: Command, frame):
        self._guard_own_pointer_command(cmd, frame)
        res = await self.executor.execute(cmd, frame)
        if res.error:
            raise ToolError(str(res.error))
        if cmd.verb == "scroll":
            try:
                dx = int(cmd.args.get("dx", 0) or 0)
                dy = int(cmd.args.get("dy", 0) or 0)
                if dx or dy:
                    self.engine._last_scroll = (time.monotonic(), dx, dy)
            except Exception:
                pass
        return res

    def _retarget_command(
        self,
        cmd: Command,
        ref: ControlRef,
        frame,
        *,
        end_ref: ControlRef | None = None,
    ) -> None:
        cx, cy = ref.center
        ix, iy = int(round(cx)), int(round(cy))
        if not (0 <= ix < int(frame.width) and 0 <= iy < int(frame.height)):
            raise ToolError(
                f"Control {ref.id or 'target'} ({_short(ref.text, 40)!r}) moved outside the screenshot; "
                "call desktop_observe or desktop_find_control again."
            )
        if cmd.verb in ("click", "double"):
            cmd.args["x"] = ix
            cmd.args["y"] = iy
            if cmd.verb == "click":
                button = str(cmd.args.get("button") or "left")
                try:
                    count = int(cmd.args.get("count") or 1)
                except (TypeError, ValueError):
                    count = 1
                raw = f"click {ix} {iy}"
                if button != "left":
                    raw += f" {button}"
                if count > 1:
                    raw += f" x{count}"
                cmd.raw = raw
            else:
                cmd.raw = f"double {ix} {iy}"
        elif cmd.verb == "drag":
            x2 = int(cmd.args.get("x2", 0))
            y2 = int(cmd.args.get("y2", 0))
            if end_ref is not None:
                ecx, ecy = end_ref.center
                ex, ey = int(round(ecx)), int(round(ecy))
                if not (0 <= ex < int(frame.width) and 0 <= ey < int(frame.height)):
                    raise ToolError(
                        f"Drag endpoint {end_ref.id or 'target'} "
                        f"({_short(end_ref.text, 40)!r}) moved outside the screenshot; "
                        "call desktop_observe or desktop_find_control again."
                    )
                x2, y2 = ex, ey
            elif not (0 <= x2 < int(frame.width) and 0 <= y2 < int(frame.height)):
                raise ToolError(
                    "Drag endpoint is outside the fresh screenshot; call desktop_observe again."
                )
            cmd.args["x1"] = ix
            cmd.args["y1"] = iy
            cmd.args["x2"] = x2
            cmd.args["y2"] = y2
            cmd.raw = f"drag {ix} {iy} {x2} {y2}"
        elif cmd.verb == "scroll":
            cmd.args["x"] = ix
            cmd.args["y"] = iy
            cmd.raw = (
                f"scroll {ix} {iy} {int(cmd.args.get('dx', 0))} {int(cmd.args.get('dy', 0))}"
            )

    async def _invalidate_uia_cache(self) -> None:
        ensure = getattr(self.engine, "_ensure_uia_service_async", None)
        svc = None
        try:
            if callable(ensure):
                svc = await ensure()
            else:
                fn = getattr(self.engine, "_uia_service", None)
                if callable(fn):
                    svc = fn()
        except Exception:
            svc = None
        invalidate = getattr(svc, "invalidate", None)
        if callable(invalidate):
            try:
                invalidate()
            except Exception:
                pass

    async def _reground_ref(self, ref: ControlRef | None, fresh):
        if ref is None:
            return None
        if ref.source != "coords":
            return await self._revalidate(ref, fresh)
        ax, ay = ref.center
        ix, iy = int(round(ax)), int(round(ay))
        if not (0 <= ix < int(fresh.width) and 0 <= iy < int(fresh.height)):
            raise ToolError(
                f"Point ({ix},{iy}) is outside the fresh screenshot "
                f"({fresh.width}x{fresh.height}). Call desktop_observe again."
            )
        return ref

    async def _mutate(
        self,
        cmd: Command,
        frame,
        ref: ControlRef | None = None,
        *,
        end_ref: ControlRef | None = None,
        focus_ref: ControlRef | None = None,
    ):
        self._check_alive()
        self._ensure_mutating()
        await self._gate(cmd, frame, ref)
        await self._wait_if_paused()
        self._check_alive()
        # A confirmation/risk check can take seconds; re-ground the target on
        # a frame captured after it and fail closed if the control moved.
        fresh = await self._fresh_frame()
        used_uia = bool(
            (ref is not None and ref.source == "uia")
            or (end_ref is not None and end_ref.source == "uia")
        )
        if used_uia:
            # Never let a cached pre-gate UIA snapshot satisfy post-gate
            # revalidation on the fast path.
            await self._invalidate_uia_cache()
        fresh_ref = await self._reground_ref(ref, fresh)
        fresh_end = await self._reground_ref(end_ref, fresh)
        if cmd.verb == "drag" and (fresh_ref is not None or fresh_end is not None):
            if fresh_ref is None:
                ecx, ecy = fresh_end.center
                ex, ey = int(round(ecx)), int(round(ecy))
                if not (0 <= ex < int(fresh.width) and 0 <= ey < int(fresh.height)):
                    raise ToolError(
                        "Drag endpoint moved outside the fresh screenshot; "
                        "call desktop_observe or desktop_find_control again."
                    )
                cmd.args["x2"] = ex
                cmd.args["y2"] = ey
                cmd.raw = (
                    f"drag {int(cmd.args.get('x1', 0))} {int(cmd.args.get('y1', 0))} {ex} {ey}"
                )
            else:
                self._retarget_command(cmd, fresh_ref, fresh, end_ref=fresh_end)
        elif fresh_ref is not None:
            self._retarget_command(cmd, fresh_ref, fresh)
        if focus_ref is not None and self.live:
            # A gate/confirmation can take time and steal focus; verify it once
            # more on the fresh frame immediately before any keyboard input.
            self._check_alive()
            ok = await self._focus_target_ok(focus_ref, fresh)
            action = {"type": "typed", "press": "pressed"}.get(cmd.verb, "sent")
            if ok is None:
                raise ToolError(
                    f"Keyboard focus cannot be re-verified for {_short(focus_ref.text, 30)!r}; "
                    f"click the field first. Nothing was {action}."
                )
            if not ok:
                raise ToolError(
                    f"Keyboard focus was lost for {_short(focus_ref.text, 30)!r}; "
                    f"click the field first. Nothing was {action}."
                )
        # Pause can be pressed while re-grounding/focus verification runs;
        # check again immediately before taking the baseline and executing.
        await self._wait_if_paused()
        self._check_alive()
        pre_state = None
        if self.live:
            # Baseline must be captured now (post gate/pause), not from the
            # grounding frame captured before a potentially long confirmation.
            pre_state = await self._capture_verify_state(
                fresh, with_ocr=(cmd.verb == "type")
            )
        self.mutated = True
        try:
            executed = await self._execute(cmd, fresh)
            return executed, pre_state
        finally:
            if used_uia:
                await self._invalidate_uia_cache()

    def _dry_text(self, text: str) -> str:
        return f"Dry-run (simulated, nothing posted): {text}" if self.dry_run else text

    @staticmethod
    def _foreground_info_safe() -> dict[str, Any]:
        try:
            info = foreground_window_info()
            return dict(info) if isinstance(info, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _lines_text(lines: Any) -> str:
        out: list[str] = []
        for line in lines or ():
            text = line if isinstance(line, str) else getattr(line, "text", "")
            if callable(text):
                try:
                    text = text()
                except Exception:
                    text = ""
            normalized = " ".join(str(text or "").split())
            if normalized:
                out.append(normalized)
        return "\n".join(out)

    async def _capture_verify_state(self, frame, *, with_ocr: bool = False) -> dict[str, Any]:
        info = self._foreground_info_safe()
        ocr_lines: list[Any] = []
        if with_ocr:
            try:
                ocr_lines = list(await self._ocr_lines_for_frame(frame))
            except asyncio.CancelledError:
                raise
            except Exception:
                ocr_lines = []
        return {
            "frame": frame,
            "info": info,
            "ocr_lines": ocr_lines,
            "ocr_text": self._lines_text(ocr_lines) if ocr_lines else "",
        }

    @staticmethod
    def _verify_state(
        frame,
        info: dict[str, Any] | None = None,
        ocr_lines: list[Any] | None = None,
    ) -> dict[str, Any]:
        lines = list(ocr_lines or [])
        return {
            "frame": frame,
            "info": dict(info or {}),
            "ocr_lines": lines,
            "ocr_text": PiToolHost._lines_text(lines) if lines else "",
        }

    async def _safe_fresh_frame(self):
        fn = getattr(self.engine, "_fresh_frame", None)
        if not callable(fn):
            return None
        try:
            frame = fn(1.0)
            if hasattr(frame, "__await__"):
                frame = await frame
            return frame
        except asyncio.CancelledError:
            raise
        except Exception:
            return None

    def _run_verify(
        self,
        tool_name: str,
        args: dict[str, Any],
        before: dict[str, Any] | None,
        after: dict[str, Any] | None,
        *,
        extra: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        merged: dict[str, Any] = dict(extra or {})
        if before is not None:
            if before.get("ocr_text") and "pre_ocr_text" not in merged:
                merged["pre_ocr_text"] = before.get("ocr_text") or ""
            if before.get("ocr_lines") and "pre_ocr_lines" not in merged:
                merged["pre_ocr_lines"] = before.get("ocr_lines") or []
        if after is not None:
            if after.get("ocr_text") and "post_ocr_text" not in merged:
                merged["post_ocr_text"] = after.get("ocr_text") or ""
            if after.get("ocr_lines") and "post_ocr_lines" not in merged:
                merged["post_ocr_lines"] = after.get("ocr_lines") or []
        return verify_action(
            tool_name,
            args,
            (before or {}).get("frame"),
            (after or {}).get("frame"),
            (before or {}).get("info") or {},
            (after or {}).get("info") or {},
            dry_run=dry_run,
            extra=merged,
        )

    async def _record_action_hook(
        self,
        tool_name: str,
        args: dict[str, Any],
        details: dict[str, Any],
        verification: dict[str, Any],
    ) -> None:
        fn = getattr(self.engine, "_record_action", None)
        if not callable(fn):
            return
        try:
            outcome = fn(
                tool_name,
                copy.deepcopy(args),
                copy.deepcopy(details),
                copy.deepcopy(verification),
            )
            if hasattr(outcome, "__await__"):
                await outcome
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    @staticmethod
    def _attach_frame_image(
        result: dict[str, Any], frame: Any, secure_rows: Any = None
    ) -> bool:
        """Attach at most one JPEG frame image (redacting secure fields) to a result."""
        if frame is None or result.get("images"):
            return False
        try:
            raw = bytes(frame.jpeg)
            if secure_rows:
                raw = PiToolHost._redact_frame_jpeg(frame, secure_rows)
            data = base64.b64encode(raw).decode("ascii")
        except Exception:
            return False
        result["images"] = [{"data": data, "mimeType": "image/jpeg"}]
        return True

    async def _finish_mutation(
        self,
        tool_name: str,
        args: dict[str, Any],
        result: dict[str, Any],
        before: dict[str, Any] | None = None,
        *,
        after: dict[str, Any] | None = None,
        ocr: bool = False,
        extra: dict[str, Any] | None = None,
        settled: bool = False,
    ) -> dict[str, Any]:
        verification: dict[str, Any]
        post_frame: Any = None
        try:
            if self.dry_run or not self.live:
                verification = self._run_verify(tool_name, args, None, None, dry_run=True)
            else:
                waited_new = False
                if after is None:
                    if not settled:
                        await asyncio.sleep(VERIFY_SETTLE_S)
                    post = await self._safe_fresh_frame()
                    if (
                        not settled
                        and post is not None
                        and getattr(self.engine, "ring", None) is not None
                        and isinstance(before, dict)
                    ):
                        before_seq = self._frame_seq(before.get("frame"))
                        if before_seq is not None and self._frame_seq(post) == before_seq:
                            # The capture loop may not have published the
                            # post-action frame yet; wait briefly for it
                            # instead of immediately spending the retry settle.
                            waited_new = True
                            newer = await self._wait_newer_frame(
                                before_seq, POST_ACTION_FRAME_WAIT_S
                            )
                            if newer is not None:
                                post = newer
                    after = await self._capture_verify_state(post, with_ocr=ocr)
                if isinstance(after, dict):
                    post_frame = after.get("frame")
                verification = self._run_verify(tool_name, args, before, after, extra=extra)
                if (
                    not settled
                    and not waited_new
                    and verification.get("status") != "verified"
                    and not verification.get("changed")
                ):
                    await asyncio.sleep(VERIFY_RETRY_SETTLE_S)
                    retry_after = await self._capture_verify_state(
                        await self._safe_fresh_frame(), with_ocr=ocr
                    )
                    if isinstance(retry_after, dict) and retry_after.get("frame") is not None:
                        post_frame = retry_after.get("frame")
                    verification = self._run_verify(
                        tool_name, args, before, retry_after, extra=extra
                    )
        except asyncio.CancelledError:
            raise
        except Exception:
            verification = {
                "status": "unverified",
                "method": "unavailable",
                "changed": False,
                "diff": 0.0,
                "hint": "verification unavailable — call desktop_verify or desktop_observe before retrying.",
            }
        try:
            if not isinstance(result.get("details"), dict):
                result["details"] = {}
            result["details"]["verification"] = verification
            if verification.get("status") != "verified":
                hint = str(
                    verification.get("hint")
                    or "no visible change detected — call desktop_verify or desktop_observe before retrying."
                )
                text = str(result.get("text") or "")
                suffix = " Verification: " + hint
                if not text.endswith(suffix):
                    result["text"] = text + suffix
        except Exception:
            pass
        try:
            await self._record_action_hook(
                tool_name, args, result.get("details") or {}, verification
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        try:
            include_image = args.get("include_image", True)
            if not isinstance(include_image, bool):
                include_image = True
            if self.live and not self.dry_run and include_image:
                secure_rows: list[dict[str, Any]] = []
                if isinstance(after, dict) and after.get("ocr_lines"):
                    secure_rows = self._secure_rows_from_lines(after.get("ocr_lines"))
                self._attach_frame_image(result, post_frame, secure_rows or None)
        except Exception:
            pass
        return result

    # ---------------- tools ----------------
    async def desktop_observe(self, args: dict[str, Any]) -> dict[str, Any]:
        frame = await self._fresh_frame()
        include_image = args.get("include_image", True)
        if not isinstance(include_image, bool):
            include_image = True
        res = await self.engine._read_ocr(frame)
        win = foreground_window_info()
        secure_rows = await self._secure_rows_for_screenshot(frame, ocr_res=res, win=win)
        ptr = self.engine._pointer_frame(frame)
        lines: list[str] = []
        seen: set[str] = set()
        for line in (res.lines if not res.empty else ()):
            text = " ".join(line.text.split())
            if not text or len(text) > 120:
                continue
            key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            x, y, w, h = line.rect
            lines.append(f'  "{text}" center=({x + w / 2.0:.0f},{y + h / 2.0:.0f})')
            if len(lines) >= 60:
                break
        total = len(res.lines) if not res.empty else 0
        head = (
            f"Frame {frame.width}x{frame.height}; active app: {win.get('app') or 'unknown'}; "
            f"window: {win.get('title') or 'unknown'}; cursor: {ptr if ptr else 'unknown'}.\n"
        )
        body = "Visible OCR lines (screenshot pixels):\n" + ("\n".join(lines) if lines else "  (none)")
        if total > len(lines):
            body += f"\n  … {total - len(lines)} more lines; use desktop_find_control for a specific target."
        body += "\nPassword/secure fields are protected: AirDrive refuses to type or press keys into them."
        details: dict[str, Any] = {
            "width": int(frame.width),
            "height": int(frame.height),
            "active_app": win.get("app"),
            "window_title": win.get("title"),
            "cursor": list(ptr) if ptr else None,
            "ocr_lines": total,
            "image": bool(include_image),
            **self._freshness(frame),
        }
        if secure_rows:
            details["secure_fields"] = len(secure_rows)
        result: dict[str, Any] = {
            "text": head + body,
            "details": details,
            "isError": False,
        }
        if include_image:
            raw = bytes(frame.jpeg)
            if secure_rows:
                raw = self._redact_frame_jpeg(frame, secure_rows)
                details["secure_redacted"] = True
            data = base64.b64encode(raw).decode("ascii")
            result["images"] = [{"data": data, "mimeType": "image/jpeg"}]
        return result

    async def desktop_verify(self, args: dict[str, Any]) -> dict[str, Any]:
        expectations: dict[str, str] = {}
        for key in ("expect_text", "expect_absent_text", "expect_app", "expect_title"):
            if key not in args or args.get(key) is None:
                continue
            value = args.get(key)
            if not isinstance(value, str):
                raise ToolError(f"{key} must be a string.")
            if not value.strip():
                raise ToolError(f"{key} must be a non-empty string.")
            expectations[key] = value
        if not expectations:
            raise ToolError(
                "Provide at least one expectation: expect_text, expect_absent_text, expect_app or expect_title."
            )
        include_image = args.get("include_image", False)
        if include_image is None:
            include_image = False
        if not isinstance(include_image, bool):
            raise ToolError("include_image must be a boolean.")
        frame = await self._fresh_frame()
        lines = await self._ocr_lines_for_frame(frame)
        win = self._foreground_info_safe()
        outcome = verify_expectations(
            ocr_lines=lines,
            ocr_text=self._lines_text(lines),
            active_app=win.get("app"),
            window_title=win.get("title"),
            ocr_count=len(lines),
            **expectations,
        )
        verified = bool(outcome.get("verified"))
        matches = list(outcome.get("matches") or [])
        missing = list(outcome.get("missing") or [])
        total = len(matches) + len(missing)
        app = win.get("app")
        title = win.get("title")
        if verified:
            text = (
                f"Verification passed ({len(matches)}/{total}): {', '.join(matches) or 'all expectations matched'}. "
                f"Active app: {app or 'unknown'}; window: {title or 'unknown'}; OCR lines: {len(lines)}."
            )
        else:
            missing_text = ", ".join(missing) if missing else "expectations"
            text = (
                f"Verification failed ({len(matches)}/{total}); missing: {missing_text}. "
                f"Active app: {app or 'unknown'}; window: {title or 'unknown'}; OCR lines: {len(lines)}. "
                "Call desktop_observe to inspect the screen before retrying."
            )
        result: dict[str, Any] = {
            "text": text,
            "details": {
                "verified": verified,
                "status": outcome.get("status"),
                "matches": matches,
                "missing": missing,
                "active_app": app,
                "window_title": title,
                "ocr_lines": len(lines),
                "freshness": self._freshness(frame),
            },
            "isError": False,
        }
        if include_image:
            data = base64.b64encode(bytes(frame.jpeg)).decode("ascii")
            result["images"] = [{"data": data, "mimeType": "image/jpeg"}]
        return result

    async def desktop_find_control(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ToolError("query is required.")
        role = str(args.get("role") or "").strip()
        try:
            limit = int(float(args.get("max_results", 8)))
        except (TypeError, ValueError):
            limit = 8
        limit = max(1, min(12, limit))
        frame = await self._fresh_frame()
        role_norm = role.lower().replace("control", "")
        ocr_allowed = not role_norm or role_norm in ("text", "ocr", "label", "any")
        # Run the slow UIA walk and fast OCR concurrently; when OCR already
        # found candidates, give UIA only a short grace period instead of
        # blocking every find on a 2s+ full accessibility tree walk.
        uia_task = asyncio.create_task(
            self._uia_candidates(
                query,
                display=self._display_tuple(frame),
                frame_w=int(frame.width),
                frame_h=int(frame.height),
                timeout=UIA_CANDIDATE_TIMEOUT_S,
            )
        )
        ocr_cands: list[tuple[float, ocr.OcrTarget]] = []
        try:
            if ocr_allowed:
                res = await self.engine._read_ocr(frame)
                ocr_cands = ocr_candidates(res, query, limit=limit * 2)
        except BaseException:
            if not uia_task.done():
                uia_task.cancel()
            raise
        uia_cands: list[Any] = []
        if ocr_allowed and ocr_cands:
            done, _ = await asyncio.wait({uia_task}, timeout=UIA_OCR_GRACE_S)
            if done:
                try:
                    uia_cands = list(uia_task.result() or [])
                except Exception:
                    uia_cands = []
            else:
                uia_task.cancel()

                def _consume(task: asyncio.Task) -> None:
                    if not task.cancelled():
                        try:
                            task.exception()
                        except Exception:
                            pass

                uia_task.add_done_callback(_consume)
        else:
            try:
                uia_cands = list(await uia_task or [])
            except asyncio.CancelledError:
                raise
            except Exception:
                uia_cands = []
        if role_norm:
            uia_cands = [t for t in uia_cands if role_norm in (t.control_type or "").lower()]

        refs: list[ControlRef] = []
        for target in uia_cands:
            refs.append(self._from_uia(target))
            if len(refs) >= limit:
                break
        for score, target in ocr_cands:
            if len(refs) >= limit:
                break
            trial = ControlRef(
                id="",
                text=str(target.text or query),
                x=float(target.x),
                y=float(target.y),
                w=float(target.w),
                h=float(target.h),
                source="ocr",
                control_type="Text",
                score=float(score),
            )
            if any(_overlaps(trial, existing) for existing in refs):
                continue
            refs.append(self._from_ocr(target, score))

        head = f"Frame {frame.width}x{frame.height}; query={query!r}; {len(refs)} candidate(s) (prefer UIA ids over OCR duplicates)."
        secure_count = sum(
            1 for ref in refs if getattr(ref, "password", False) or is_secure_control(ref)
        )
        if refs:
            text = head + "\n" + "\n".join(self._as_line(ref) for ref in refs)
            text += "\nPass a control_id to desktop_click/desktop_point/desktop_scroll/desktop_drag, or use x/y from the screenshot."
        else:
            win = foreground_window_info()
            text = (
                f"No matching controls for {query!r}. Active app: {win.get('app') or 'unknown'}, "
                f"window: {win.get('title') or 'unknown'}. Call desktop_observe and use x/y from the screenshot."
            )
        if secure_count:
            text += (
                f"\n{secure_count} password/secure candidate(s) are protected: "
                "AirDrive refuses to type or press keys into them."
            )
        else:
            text += "\nPassword/secure fields are protected: AirDrive refuses to type or press keys into them."
        details_out: dict[str, Any] = {
            "query": query,
            "role": role,
            "frame": [int(frame.width), int(frame.height)],
            "candidates": [self._as_details(ref) for ref in refs],
        }
        if secure_count:
            details_out["secure_candidates"] = secure_count
        return {
            "text": text,
            "details": details_out,
            "isError": False,
        }

    async def desktop_point(self, args: dict[str, Any]) -> dict[str, Any]:
        frame = await self._fresh_frame()
        ref = await self._resolve_ref(args, frame)
        style = str(args.get("style") or "arrow").strip().lower()
        if style not in ("arrow", "highlight", "circle", "underline"):
            raise ToolError("style must be 'arrow', 'highlight', 'circle' or 'underline'.")
        label = str(args.get("label") or "").strip()
        if len(label) > 120:
            label = label[:120]
        cx, cy = ref.center
        highlight = style == "highlight"
        target_text = ref.text if ref.source != "coords" else f"({cx:.0f},{cy:.0f})"
        prefix = {
            "highlight": "Highlight ",
            "circle": "Circle ",
            "underline": "Underline ",
        }.get(style, "Point to ")
        step_label = prefix + _short(target_text, 24)
        self.engine._step_start(step_label)
        t0 = time.monotonic()
        ok = False
        try:
            try:
                self.bridge.pointer.emit(float(cx), float(cy), int(frame.width), int(frame.height))
            except Exception:
                pass
            try:
                if hasattr(self.bridge, "agent_action"):
                    self.bridge.agent_action.emit("Point", float(cx), float(cy), int(frame.width), int(frame.height))
            except Exception:
                pass
            line: str | None = None
            if style == "underline":
                if ref.source == "coords":
                    x1 = max(0, min(int(frame.width) - 1, int(round(cx)) - 24))
                    x2v = max(0, min(int(frame.width) - 1, int(round(cx)) + 24))
                    yv = max(0, min(int(frame.height) - 1, int(round(cy)) + 10))
                else:
                    x1 = max(0, min(int(frame.width) - 1, int(round(ref.x))))
                    x2v = max(0, min(int(frame.width) - 1, int(round(ref.x + ref.w))))
                    yv = max(0, min(int(frame.height) - 1, int(round(ref.y + ref.h + 4.0))))
                if x1 == x2v:
                    x2v = min(int(frame.width) - 1, x1 + 1)
                    x1 = max(0, x2v - 1)
                line = f"underline {x1} {yv} {x2v} {yv}" + (f" {quote(label)}" if label else "")
            elif style == "circle":
                r = 24 if ref.source == "coords" else max(10, int(round(max(ref.w, ref.h) / 2.0 + 6.0)))
                line = f"circle {int(round(cx))} {int(round(cy))} {r}" + (f" {quote(label)}" if label else "")
            elif highlight:
                if ref.source == "coords":
                    # Raw points have no control rectangle: box a small area
                    # around the point so the highlight is visible.
                    box_w = min(64, int(frame.width))
                    box_h = min(40, int(frame.height))
                    x = max(0, min(int(round(cx)) - box_w // 2, int(frame.width) - box_w))
                    y = max(0, min(int(round(cy)) - box_h // 2, int(frame.height) - box_h))
                    w, h = box_w, box_h
                else:
                    x = max(0, min(int(round(ref.x)), int(frame.width) - 1))
                    y = max(0, min(int(round(ref.y)), int(frame.height) - 1))
                    w = max(1, min(int(round(ref.w)), int(frame.width) - x))
                    h = max(1, min(int(round(ref.h)), int(frame.height) - y))
                line = f"highlight {x} {y} {w} {h}" + (f" {quote(label)}" if label else "")
            else:
                # Target rects use AirDrive's edge-aware arrow; raw points get a
                # small synthetic rect so the tip lands on the point.
                arrow = self.engine._point_arrow(ref, int(frame.width), int(frame.height), label or "point")
                if not label and arrow:
                    arrow = arrow[: -len(" " + quote("point"))]
                line = arrow
                if not line:
                    r = max(10, int(round(min(max(ref.w, ref.h) / 2.0 + 8.0, 80.0))))
                    line = f"circle {int(round(cx))} {int(round(cy))} {r}" + (f" {quote(label)}" if label else "")
            cmd = self._parse(line, frame)
            res = await self.executor.execute(cmd, frame)
            if res.error:
                raise ToolError(str(res.error))
            verb_word = {"highlight": "Highlighted", "circle": "Circled", "underline": "Underlined"}.get(
                style, "Pointed to"
            )
            summary = f"{verb_word} {_short(target_text, 30)}"
            self.last_summary = summary
            ok = True
            details = {"target": self._as_details(ref), "style": style, "overlay": True}
            return {
                "text": f"{summary} (screenshot center {cx:.0f},{cy:.0f}; overlay drawn, nothing was clicked).",
                "details": details,
                "isError": False,
            }
        finally:
            self.engine._step_end(ok, time.monotonic() - t0)

    async def desktop_click(self, args: dict[str, Any]) -> dict[str, Any]:
        frame = await self._fresh_frame()
        ref = await self._resolve_ref(args, frame)
        button = str(args.get("button") or "left").strip().lower()
        if button not in ("left", "right", "middle"):
            raise ToolError("button must be 'left', 'right', or 'middle'.")
        try:
            count = int(float(args.get("count", 1)))
        except (TypeError, ValueError):
            count = 1
        if count not in (1, 2, 3):
            raise ToolError("count must be 1, 2, or 3.")
        cx, cy = ref.center
        ix, iy = int(round(cx)), int(round(cy))
        line = f"click {ix} {iy}"
        if button != "left":
            line += f" {button}"
        if count > 1:
            line += f" x{count}"
        cmd = self._parse(line, frame)
        _, pre = await self._mutate(cmd, frame, ref)
        noun = "Right-clicked" if button == "right" else ("Double-clicked" if count == 2 else "Clicked")
        target_text = ref.text if ref.source != "coords" else f"({ix},{iy})"
        summary = f"{noun} {_short(target_text, 30)}"
        self.last_summary = summary
        result = {
            "text": self._dry_text(f"{summary} at ({ix},{iy})."),
            "details": {"target": self._as_details(ref), "button": button, "count": count, "live": self.live},
            "isError": False,
        }
        return await self._finish_mutation("desktop_click", args, result, pre)

    async def desktop_drag(self, args: dict[str, Any]) -> dict[str, Any]:
        frame = await self._fresh_frame()

        def side(prefix: str) -> dict[str, Any]:
            return {
                "control_id": args.get(f"{prefix}_control_id"),
                "target": args.get(f"{prefix}_target"),
                "x": args.get(f"{prefix}_x"),
                "y": args.get(f"{prefix}_y"),
            }

        start = await self._resolve_ref(side("from"), frame)
        end = await self._resolve_ref(side("to"), frame)
        x1, y1 = start.center
        x2, y2 = end.center
        line = (
            f"drag {int(round(x1))} {int(round(y1))} "
            f"{int(round(x2))} {int(round(y2))}"
        )
        cmd = self._parse(line, frame)
        _, pre = await self._mutate(cmd, frame, start, end_ref=end)
        summary = f"Dragged from {_short(start.text, 20)} to {_short(end.text, 20)}"
        self.last_summary = summary
        result = {
            "text": self._dry_text(summary + "."),
            "details": {"from": self._as_details(start), "to": self._as_details(end), "live": self.live},
            "isError": False,
        }
        return await self._finish_mutation("desktop_drag", args, result, pre)

    async def desktop_scroll(self, args: dict[str, Any]) -> dict[str, Any]:
        self._ensure_mutating()
        frame = await self._fresh_frame()
        anchor_args: dict[str, Any] = {
            "control_id": args.get("control_id"),
            "target": args.get("target"),
            "x": args.get("x"),
            "y": args.get("y"),
        }
        has_anchor = any(v is not None and v != "" for v in anchor_args.values())
        if has_anchor:
            anchor = await self._resolve_ref(anchor_args, frame)
        else:
            ptr = self.engine._pointer_frame(frame)
            if ptr is None:
                ix, iy = int(frame.width / 2), int(frame.height / 2)
            else:
                ix, iy = int(ptr[0]), int(ptr[1])
            anchor = ControlRef(id="", text="pointer", x=ix, y=iy, w=1.0, h=1.0, source="coords")

        dx_in, dy_in = args.get("dx"), args.get("dy")
        direction = str(args.get("direction") or "").strip().lower()
        if dx_in is not None or dy_in is not None:
            try:
                dx = int(round(float(dx_in or 0)))
                dy = int(round(float(dy_in or 0)))
            except (TypeError, ValueError):
                raise ToolError("dx and dy must be numbers.") from None
        else:
            if direction not in ("up", "down", "left", "right"):
                raise ToolError("Provide direction ('up'|'down'|'left'|'right') with optional amount, or dx/dy.")
            try:
                amount = float(args.get("amount", 3))
            except (TypeError, ValueError):
                amount = 3.0
            amount = max(1.0, min(50.0, amount))
            px = int(round(amount * 40.0))
            dx, dy = {
                "down": (0, px),
                "up": (0, -px),
                "right": (px, 0),
                "left": (-px, 0),
            }[direction]
        if dx == 0 and dy == 0:
            raise ToolError("Scroll delta cannot be zero.")
        ax, ay = anchor.center
        ix, iy = int(round(ax)), int(round(ay))
        cmd = self._parse(f"scroll {ix} {iy} {dx} {dy}", frame)
        _, pre = await self._mutate(cmd, frame, None if not has_anchor else anchor)
        what = direction or f"dx={dx},dy={dy}"
        summary = f"Scrolled {what}"
        self.last_summary = summary
        result = {
            "text": self._dry_text(f"{summary} at ({ix},{iy})."),
            "details": {"anchor": self._as_details(anchor), "dx": dx, "dy": dy, "live": self.live},
            "isError": False,
        }
        return await self._finish_mutation("desktop_scroll", args, result, pre)

    # ---------------- focus / hover ----------------
    @staticmethod
    def _has_target_args(args: dict[str, Any]) -> bool:
        return any(
            args.get(key) is not None and args.get(key) != ""
            for key in ("control_id", "target", "x", "y")
        )

    @staticmethod
    def _focus_payload(ref: ControlRef) -> dict[str, Any]:
        coords = ref.source == "coords"
        return {
            "automation_id": "" if coords else ref.automation_id,
            "text": "" if coords else ref.text,
            "control_type": "" if coords else ref.control_type,
            "x": float(ref.x),
            "y": float(ref.y),
            "w": float(ref.w),
            "h": float(ref.h),
            "source": ref.source,
        }

    async def _focus_target_ok(self, ref: ControlRef, frame) -> bool | None:
        """Call the resolver's focus_target; None means unavailable."""
        svc = await self._uia_service_obj()
        focus_target = getattr(svc, "focus_target", None)
        if not callable(focus_target):
            return None
        payload = self._focus_payload(ref)
        try:
            result = focus_target(
                payload,
                display=self._display_tuple(frame),
                frame_w=int(frame.width),
                frame_h=int(frame.height),
            )
            if hasattr(result, "__await__"):
                result = await result
        except asyncio.CancelledError:
            raise
        except Exception:
            return False
        return bool(result)

    @staticmethod
    def _point_in_rect(px: float, py: float, x: float, y: float, w: float, h: float, pad: float = 0.0) -> bool:
        return x - pad <= px <= x + w + pad and y - pad <= py <= y + h + pad

    @classmethod
    def _point_over_secure_row(cls, px: float, py: float, row: Any) -> bool:
        """Whether a coordinate targets a secure row or the field beside its label."""
        try:
            x = float(row.get("x"))
            y = float(row.get("y"))
            w = float(row.get("w"))
            h = float(row.get("h"))
        except (AttributeError, TypeError, ValueError):
            return False
        if cls._point_in_rect(px, py, x, y, w, h, 10.0):
            return True
        # A credential label directly above or to the left of the field.
        if y + h <= py <= y + h + 90.0 and x - 120.0 <= px <= x + w + 120.0:
            return True
        if x + w <= px <= x + w + 240.0 and y - 20.0 <= py <= y + h + 20.0:
            return True
        return False

    @staticmethod
    def _secure_rows_from_lines(lines: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for line in lines or ():
            try:
                text = " ".join(str(getattr(line, "text", "") or "").split())
                if not text:
                    continue
                x, y, w, h = line.rect
            except Exception:
                continue
            if is_secure_control({"text": text, "control_type": "Text"}):
                out.append(
                    {
                        "name": text,
                        "text": text,
                        "x": float(x),
                        "y": float(y),
                        "w": float(w),
                        "h": float(h),
                        "source": "ocr",
                    }
                )
        return out

    async def _secure_rows_for_frame(
        self,
        frame: Any,
        *,
        ocr_res: Any = None,
        include_uia: bool = True,
    ) -> list[dict[str, Any]]:
        """Visible password/secure target rows in frame coordinates (read-only)."""
        rows: list[dict[str, Any]] = []
        if ocr_res is None:
            try:
                ocr_res = await self.engine._read_ocr(frame)
            except asyncio.CancelledError:
                raise
            except Exception:
                ocr_res = None
        if ocr_res is not None and not getattr(ocr_res, "empty", True):
            rows.extend(self._secure_rows_from_lines(getattr(ocr_res, "lines", ())))
        if include_uia:
            disp = self._display_tuple(frame)
            try:
                fw, fh = int(frame.width), int(frame.height)
            except Exception:
                fw = fh = 0
            seen: set[tuple[Any, ...]] = set()
            for query in _SECURE_QUERY_TOKENS:
                try:
                    cands = await self._uia_candidates(
                        query, display=disp, frame_w=fw, frame_h=fh
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    cands = []
                for target in cands or ():
                    if not is_secure_control(target):
                        continue
                    try:
                        x = float(getattr(target, "x"))
                        y = float(getattr(target, "y"))
                        w = float(getattr(target, "w"))
                        h = float(getattr(target, "h"))
                    except Exception:
                        continue
                    text = str(getattr(target, "text", "") or "")
                    key = (round(x, 1), round(y, 1), round(w, 1), round(h, 1), text)
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append(
                        {
                            "name": text,
                            "text": text,
                            "automation_id": str(getattr(target, "automation_id", "") or ""),
                            "control_type": str(getattr(target, "control_type", "") or ""),
                            "x": x,
                            "y": y,
                            "w": w,
                            "h": h,
                            "password": bool(getattr(target, "password", False)),
                            "source": "uia",
                        }
                    )
        return rows

    async def _coords_secure(self, px: float, py: float, frame: Any) -> bool:
        for ref in self._refs.values():
            if is_secure_control(ref) and self._point_in_rect(
                px, py, ref.x, ref.y, ref.w, ref.h, 10.0
            ):
                return True
        try:
            ocr_res = await self.engine._read_ocr(frame)
        except asyncio.CancelledError:
            raise
        except Exception:
            ocr_res = None
        ocr_rows = self._secure_rows_from_lines(
            getattr(ocr_res, "lines", ()) if ocr_res is not None else ()
        )
        if any(self._point_over_secure_row(px, py, row) for row in ocr_rows):
            return True
        rows = await self._secure_rows_for_frame(frame, ocr_res=ocr_res, include_uia=True)
        return any(self._point_over_secure_row(px, py, row) for row in rows)

    async def _ref_is_secure(self, ref: ControlRef, frame: Any) -> bool:
        if getattr(ref, "password", False) or is_secure_control(ref):
            return True
        if ref.source == "coords":
            cx, cy = ref.center
            return await self._coords_secure(cx, cy, frame)
        return False

    @staticmethod
    def _redact_frame_jpeg(frame: Any, rows: Any) -> bytes:
        try:
            import io as _io

            from PIL import Image

            data = bytes(getattr(frame, "jpeg", b"") or b"")
            if not data:
                return data
            img = Image.open(_io.BytesIO(data)).convert("RGB")
            redacted = redact_secure_controls(img, rows)
            buf = _io.BytesIO()
            redacted.save(buf, format="JPEG", quality=88)
            return buf.getvalue()
        except Exception:
            return bytes(getattr(frame, "jpeg", b"") or b"")

    async def _focus_before_input(self, args: dict[str, Any], frame, *, noun: str) -> ControlRef | None:
        """Resolve an optional field target and verify keyboard focus before input.

        Live mode requires the accessibility resolver's verified focus; if the
        resolver cannot prove focus, input is refused fail-closed. Dry-run
        still grounds the target but never touches real focus. Password/secure
        targets are always refused before any focus or typing.
        """
        if not self._has_target_args(args):
            return None
        ref = await self._resolve_ref(args, frame)
        if await self._ref_is_secure(ref, frame):
            raise ToolError(
                f"Refused: {_short(ref.text, 40)!r} is a password/secure field; "
                "password fields are protected and AirDrive never types or presses keys into them. "
                f"Nothing was {noun}."
            )
        if not self.live:
            return ref
        ok = await self._focus_target_ok(ref, frame)
        if ok is None:
            raise ToolError(
                f"Keyboard focus cannot be verified for {_short(ref.text, 30)!r}; "
                f"click the field first. Nothing was {noun}."
            )
        if not ok:
            raise ToolError(
                f"Could not verify keyboard focus on {_short(ref.text, 30)!r}; "
                f"click the field first. Nothing was {noun}."
            )
        return ref

    async def desktop_type(self, args: dict[str, Any]) -> dict[str, Any]:
        text = args.get("text")
        if not isinstance(text, str) or not text:
            raise ToolError("text is required.")
        if len(text) > 2000:
            raise ToolError("Text is too long (2000 characters max). Split it into smaller calls.")
        frame = await self._fresh_frame()
        ref = await self._focus_before_input(args, frame, noun="typed")
        cmd = self._parse(f"type {quote(text)}", frame)
        _, pre = await self._mutate(cmd, frame, None, focus_ref=ref)
        summary = f"Typed {len(text)} character{'s' if len(text) != 1 else ''}"
        self.last_summary = summary
        details: dict[str, Any] = {"length": len(text), "live": self.live}
        if ref is not None:
            details["focus_target"] = self._as_details(ref)
        result = {
            "text": self._dry_text(summary + "."),
            "details": details,
            "isError": False,
        }
        return await self._finish_mutation("desktop_type", args, result, pre, ocr=True)

    async def desktop_keys(self, args: dict[str, Any]) -> dict[str, Any]:
        raw = str(args.get("keys") or "").strip()
        keys = re.sub(r"\s+", "", raw)
        if not keys or not re.fullmatch(r"[A-Za-z0-9_+\-]+", keys):
            raise ToolError("keys must be a key or chord like 'return', 'tab', 'ctrl+l' or 'alt+tab'.")
        frame = await self._fresh_frame()
        ref = await self._focus_before_input(args, frame, noun="pressed")
        parsed = parse_line(f"press {keys}", width=int(frame.width), height=int(frame.height))
        if not isinstance(parsed, Command) and keys.lower() in ("enter", "esc"):
            keys = "return" if keys.lower() == "enter" else "escape"
            parsed = parse_line(f"press {keys}", width=int(frame.width), height=int(frame.height))
        if not isinstance(parsed, Command):
            reason = getattr(parsed, "reason", None) or f"unknown key in {raw!r}"
            raise ToolError(str(reason))
        _, pre = await self._mutate(parsed, frame, None, focus_ref=ref)
        summary = f"Pressed {keys}"
        self.last_summary = summary
        details: dict[str, Any] = {"keys": keys, "live": self.live}
        if ref is not None:
            details["focus_target"] = self._as_details(ref)
        result = {
            "text": self._dry_text(summary + "."),
            "details": details,
            "isError": False,
        }
        return await self._finish_mutation("desktop_keys", args, result, pre)

    async def _ocr_lines_for_frame(self, frame) -> list[Any]:
        res = await self.engine._read_ocr(frame)
        if res is not None and not res.empty:
            return list(res.lines)
        native = await self._native_ocr(frame)
        if native is not None:
            return list(native.lines)
        return []

    @staticmethod
    def _lines_near_point(lines: list[Any], px: float, py: float) -> list[tuple[float, str]]:
        out: list[tuple[float, str]] = []
        for line in lines:
            try:
                x, y, w, h = line.rect
                text = " ".join(str(line.text or "").split())
            except Exception:
                continue
            if not text or len(text) > 240:
                continue
            cx, cy = x + w / 2.0, y + h / 2.0
            dx, dy = cx - px, cy - py
            if abs(dx) > 260.0 or dy < -170.0 or dy > 190.0:
                continue
            out.append((math.hypot(dx, dy), text))
        out.sort(key=lambda item: item[0])
        return out

    async def desktop_hover(self, args: dict[str, Any]) -> dict[str, Any]:
        self._ensure_mutating()
        if not self.live:
            raise ToolError("desktop_hover only runs in Drive (live) mode.")
        frame = await self._fresh_frame()
        ref = await self._resolve_ref(args, frame)
        cx, cy = ref.center
        ix, iy = int(round(cx)), int(round(cy))
        if not (0 <= ix < int(frame.width) and 0 <= iy < int(frame.height)):
            raise ToolError(
                f"Target {_short(ref.text, 30)!r} is outside the screenshot; call desktop_observe again."
            )
        cmd = self._parse(f"move {ix} {iy}", frame)
        await self._gate(cmd, frame, ref)
        await self._wait_if_paused()
        self._check_alive()
        # Gate/confirmation can take seconds; take the baseline after it on a
        # fresh frame, and re-ground the hover target before moving.
        fresh = await self._fresh_frame()
        ref = await self._reground_ref(ref, fresh)
        cx, cy = ref.center
        ix, iy = int(round(cx)), int(round(cy))
        if not (0 <= ix < int(fresh.width) and 0 <= iy < int(fresh.height)):
            raise ToolError(
                f"Target {_short(ref.text, 30)!r} is outside the fresh screenshot; call desktop_observe again."
            )
        pre_lines = await self._ocr_lines_for_frame(fresh)
        pre_info = self._foreground_info_safe()
        pre_near = {text.casefold() for _, text in self._lines_near_point(pre_lines, ix, iy)}
        pre = self._verify_state(fresh, pre_info, pre_lines)
        await self._wait_if_paused()
        self._check_alive()
        cmd = self._parse(f"move {ix} {iy}", fresh)
        self._guard_own_pointer_command(cmd, fresh)
        res = await self.executor.execute(cmd, fresh)
        if res.error:
            raise ToolError(str(res.error))
        self.mutated = True
        deadline = time.monotonic() + HOVER_DWELL_S
        while True:
            self._check_alive()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            await asyncio.sleep(min(0.05, remaining))
        post_frame = await self._fresh_frame()
        post_lines = await self._ocr_lines_for_frame(post_frame)
        post_info = self._foreground_info_safe()
        new_texts: list[str] = []
        seen: set[str] = set()
        for _dist, text in self._lines_near_point(post_lines, ix, iy):
            key = text.casefold()
            if key in pre_near or key in seen:
                continue
            seen.add(key)
            new_texts.append(text)
            if len(new_texts) >= 4:
                break
        tooltip = " | ".join(new_texts)[:320]
        target_text = ref.text if ref.source != "coords" else f"({ix},{iy})"
        summary = f"Hovered over {_short(target_text, 30)}"
        self.last_summary = summary
        if tooltip:
            text = f"{summary} for {int(HOVER_DWELL_S * 1000)} ms; tooltip: {tooltip}"
        else:
            text = f"{summary} for {int(HOVER_DWELL_S * 1000)} ms; no new tooltip appeared."
        result = {
            "text": text,
            "details": {
                "target": self._as_details(ref),
                "pointer": [ix, iy],
                "dwell_ms": int(HOVER_DWELL_S * 1000),
                "tooltip": tooltip,
                "live": self.live,
            },
            "isError": False,
        }
        post = self._verify_state(post_frame, post_info, post_lines)
        return await self._finish_mutation(
            "desktop_hover",
            args,
            result,
            pre,
            after=post,
            extra={"tooltip": tooltip},
            settled=True,
        )

    def _existing_browser_for_open(self, target: str) -> tuple[Any, str] | None:
        """Return (session, validated_url) when desktop_open should reuse an open browser."""
        lowered = target.strip().lower()
        if not (lowered.startswith("http://") or lowered.startswith("https://")):
            return None
        if not self.live or self.guide:
            return None
        session = getattr(self, "_browser", None)
        if session is None:
            return None
        alive = self._browser_alive(session)
        if not alive:
            # An idle CDP socket may have dropped while the browser process is
            # still alive; session.open() reconnects before navigating.
            proc = getattr(session, "_proc", None)
            if proc is not None:
                try:
                    alive = proc.poll() is None
                except Exception:
                    alive = False
        if not alive:
            return None
        from .core import browser as browser_core

        try:
            url = browser_core.validate_url(target)
        except browser_core.BrowserError:
            return None
        return session, url

    async def _desktop_open_in_browser(
        self,
        target: str,
        url: str,
        args: dict[str, Any],
        session: Any,
    ) -> dict[str, Any]:
        """Navigate an already-open shared/owned browser instead of the OS browser."""
        from .core import browser as browser_core

        self._check_alive()
        self._ensure_mutating()
        frame = await self._fresh_frame()
        cmd = self._parse(f"open {quote(target)}", frame)
        await self._gate(cmd, frame, None)
        await self._wait_if_paused()
        self._check_alive()
        if not self._browser_alive(session):
            raise ToolError("The open browser session is no longer running.")
        fresh = await self._fresh_frame()
        pre = (
            await self._capture_verify_state(fresh, with_ocr=False)
            if self.live
            else None
        )
        self.mutated = True
        started = time.monotonic()
        try:
            snap = await asyncio.to_thread(session.open, url, include_image=False)
        except asyncio.CancelledError:
            raise
        except browser_core.BrowserError as exc:
            raise ToolError(str(exc)) from None
        except Exception:
            raise ToolError("Could not open the URL in the browser session.") from None
        brought = await self._bring_browser_to_front(session)
        shared = bool(getattr(self, "_browser_shared", False))
        session_kind = "shared" if shared else "owned"
        snap_dict = snap if isinstance(snap, dict) else {}
        title = str(snap_dict.get("title") or "")
        final_url = str(snap_dict.get("url") or url)
        extra = ""
        matched = False
        live_details: dict[str, Any] = {}
        if self.live:
            pre_info = (pre or {}).get("info") if isinstance(pre, dict) else None
            pre_app = str((pre_info or {}).get("app") or "").strip().casefold()
            deadline = time.monotonic() + OPEN_FOREGROUND_WAIT_S
            win: dict[str, Any] = {}
            while True:
                self._check_alive()
                win = self._foreground_info_safe()
                app_now = str(win.get("app") or "").strip()
                matched = _open_target_matches(target, win)
                app_changed = bool(pre_app and app_now and app_now.casefold() != pre_app)
                if matched or app_changed or brought or time.monotonic() >= deadline:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(OPEN_FOREGROUND_POLL_S, remaining))
            elapsed_s = time.monotonic() - started
            app = str(win.get("app") or "unknown")
            fg_title = str(win.get("title") or "no title")
            live_details = {
                "elapsed_ms": round(elapsed_s * 1000.0, 1),
                "foreground": {"app": win.get("app"), "title": win.get("title")},
                "matched_target": bool(matched),
                "session": session_kind,
                "url": final_url,
                "title": title,
                "brought_to_front": bool(brought),
            }
            where = "shared game browser" if shared else "open browser"
            extra = (
                f" Foreground now: {app} ({fg_title}); navigated the {where} session in "
                f"{elapsed_s * 1000.0:.0f} ms."
            )
            settled = bool(matched or app_changed or brought)
        else:
            settled = False
        summary = f"Opened {_short(target, 30)}"
        self.last_summary = summary
        where = "shared game browser" if shared else "open browser"
        result = {
            "text": f"{summary} in the {where}.{extra}",
            "details": {
                "target": target,
                "url": final_url,
                "title": title,
                "live": self.live,
                "session": session_kind,
                **live_details,
            },
            "isError": False,
        }
        return await self._finish_mutation(
            "desktop_open", args, result, pre, settled=settled
        )

    async def desktop_open(self, args: dict[str, Any]) -> dict[str, Any]:
        target = str(args.get("target") or "").strip()
        if not target:
            raise ToolError("target is required.")
        if len(target) > 200:
            raise ToolError("target is too long (200 characters max).")
        existing = self._existing_browser_for_open(target)
        if existing is not None:
            session, url = existing
            return await self._desktop_open_in_browser(target, url, args, session)
        frame = await self._fresh_frame()
        cmd = self._parse(f"open {quote(target)}", frame)
        _, pre = await self._mutate(cmd, frame, None)
        extra = ""
        matched = False
        live_details: dict[str, Any] = {}
        if self.live:
            pre_info = (pre or {}).get("info") if isinstance(pre, dict) else None
            pre_app = str((pre_info or {}).get("app") or "").strip().casefold()
            started = time.monotonic()
            deadline = started + OPEN_FOREGROUND_WAIT_S
            win: dict[str, Any] = {}
            elapsed_s = 0.0
            matched = False
            while True:
                self._check_alive()
                win = self._foreground_info_safe()
                elapsed_s = time.monotonic() - started
                app = str(win.get("app") or "").strip()
                matched = _open_target_matches(target, win)
                app_changed = bool(
                    pre_app and app and app.casefold() != pre_app
                )
                if matched or app_changed or elapsed_s >= OPEN_FOREGROUND_WAIT_S:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                await asyncio.sleep(min(OPEN_FOREGROUND_POLL_S, remaining))
            elapsed_s = time.monotonic() - started
            app = str(win.get("app") or "unknown")
            title = str(win.get("title") or "no title")
            live_details = {
                "elapsed_ms": round(elapsed_s * 1000.0, 1),
                "foreground": {"app": win.get("app"), "title": win.get("title")},
                "matched_target": bool(matched),
            }
            if matched:
                extra = f" Foreground now: {app} ({title}); target appeared in {elapsed_s * 1000.0:.0f} ms."
            else:
                extra = f" Foreground now: {app} ({title}); polled for {elapsed_s * 1000.0:.0f} ms."
        summary = f"Opened {_short(target, 30)}"
        self.last_summary = summary
        result = {
            "text": self._dry_text(summary + "." + extra),
            "details": {"target": target, "live": self.live, **live_details},
            "isError": False,
        }
        return await self._finish_mutation(
            "desktop_open", args, result, pre, settled=bool(matched)
        )

    async def desktop_draw(self, args: dict[str, Any]) -> dict[str, Any]:
        frame = await self._fresh_frame()
        kind = str(args.get("kind") or "").strip().lower()
        kinds = {
            "arrow",
            "line",
            "box",
            "highlight",
            "circle",
            "ellipse",
            "label",
            "text",
            "card",
            "answer",
            "step",
            "underline",
            "pen",
            "marker",
            "stroke",
            "erase",
            "clear",
        }
        if kind not in kinds:
            raise ToolError(f"kind must be one of: {', '.join(sorted(kinds))}.")

        ref: ControlRef | None = None
        if kind not in ("clear", "erase") and (
            args.get("control_id") or (isinstance(args.get("target"), str) and args.get("target", "").strip())
        ):
            ref = await self._resolve_ref(args, frame)

        def num(name: str, default: float | None = None) -> float | None:
            value = args.get(name)
            if value is None:
                return default
            try:
                return float(value)
            except (TypeError, ValueError):
                raise ToolError(f"{name} must be a number.") from None

        def need_num(name: str, value: float | None) -> int:
            if value is None:
                raise ToolError(f"{kind} needs {name}.")
            return int(round(value))

        label = str(args.get("label") or "").strip()
        text = str(args.get("text") or "").strip()
        if len(label) > 120:
            label = label[:120]
        if len(text) > 4000:
            raise ToolError("text is too long (4000 characters max).")

        suffix_parts: list[str] = []
        color = str(args.get("color") or "").strip()
        if color:
            if not re.fullmatch(r"[A-Za-z]+|#(?:[0-9A-Fa-f]{6}|[0-9A-Fa-f]{8})", color):
                raise ToolError("color must be a color name or #RRGGBB / #RRGGBBAA.")
            suffix_parts.append(f"color={color}")
        if args.get("keep") is True:
            suffix_parts.append("keep")
        draw_id = str(args.get("id") or "").strip()
        if draw_id:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", draw_id):
                raise ToolError("id must be 1-24 letters, digits, '_' or '-'.")
            suffix_parts.append(f"id={draw_id}")

        width_val = args.get("width")
        if width_val is not None:
            if kind not in ("line", "arrow", "underline", "stroke", "pen", "marker",
                            "box", "highlight", "circle", "ellipse"):
                raise ToolError(f"width is not allowed for {kind}.")
            try:
                iw = int(round(float(width_val)))
            except (TypeError, ValueError):
                raise ToolError("width must be a number 1-24.") from None
            if not 1 <= iw <= 24:
                raise ToolError("width must be 1-24.")
            suffix_parts.append(f"width={iw}")
        speed_val = args.get("speed")
        if speed_val is not None and speed_val != "":
            if kind not in ("stroke", "pen", "marker"):
                raise ToolError(f"speed is only allowed for stroke, pen or marker (not {kind}).")
            if isinstance(speed_val, str) and speed_val.strip().lower() in ("slow", "normal", "fast"):
                sp = speed_val.strip().lower()
            else:
                try:
                    sp_num = int(round(float(speed_val)))
                except (TypeError, ValueError):
                    raise ToolError("speed must be slow, normal, fast or 50-4000.") from None
                if not 50 <= sp_num <= 4000:
                    raise ToolError("speed must be slow, normal, fast or 50-4000.")
                sp = str(sp_num)
            suffix_parts.append(f"speed={sp}")
        if args.get("straight") is True:
            if kind != "arrow":
                raise ToolError("straight is only allowed for arrow.")
            suffix_parts.append("straight")
        icon = str(args.get("icon") or "").strip()
        if icon:
            if kind not in ("label", "card", "step", "answer"):
                raise ToolError(f"icon is only allowed for label, card, step or answer (not {kind}).")
            if not re.fullmatch(r"[a-z0-9.]{1,48}", icon):
                raise ToolError("icon must be an SF Symbol name like star.fill.")
            suffix_parts.append(f"icon={icon}")
        suffix = (" " + " ".join(suffix_parts)) if suffix_parts else ""

        x, y = num("x"), num("y")
        x2, y2 = num("x2"), num("y2")
        w, h, r = num("w"), num("h"), num("r")
        line: str

        def point_list(name: str, raw: Any, min_n: int, max_n: int) -> list[tuple[int, int]]:
            if not isinstance(raw, list) or not (min_n <= len(raw) <= max_n):
                raise ToolError(f"{kind} needs {name} with {min_n}-{max_n} points.")
            out: list[tuple[int, int]] = []
            for item in raw:
                if isinstance(item, dict):
                    px, py = item.get("x"), item.get("y")
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    px, py = item
                else:
                    raise ToolError(f"{name} entries must be [x, y] pairs or {{x, y}} objects.")
                try:
                    out.append((int(round(float(px))), int(round(float(py)))))
                except (TypeError, ValueError):
                    raise ToolError(f"{name} entries must be numbers.") from None
            return out

        if kind == "clear":
            line = "clear"
        elif kind == "erase":
            if draw_id:
                line = f"erase @{draw_id}"
            else:
                ix, iy, iw, ih = need_num("x", x), need_num("y", y), need_num("w", w), need_num("h", h)
                line = f"erase {ix} {iy} {iw} {ih}"
        elif kind == "underline":
            if ref is not None and x is None and y is None and x2 is None and y2 is None:
                x, x2 = ref.x, ref.x + ref.w
                y = y2 = min(float(frame.height) - 1.0, ref.y + ref.h + 4.0)
            ix1, iy1 = need_num("x", x), need_num("y", y)
            ix2, iy2 = need_num("x2", x2), need_num("y2", y2)
            line = f"underline {ix1} {iy1} {ix2} {iy2}" + (f" {quote(label)}" if label else "") + suffix
        elif kind == "stroke":
            if isinstance(args.get("points"), list):
                pts = point_list("points", args.get("points"), 2, 48)
            elif x is not None and y is not None and x2 is not None and y2 is not None:
                pts = [
                    (need_num("x", x), need_num("y", y)),
                    (need_num("x2", x2), need_num("y2", y2)),
                ]
            else:
                raise ToolError("stroke needs points (2-48 [x, y] pairs) or x,y,x2,y2.")
            geom = " ".join(f"{px} {py}" for px, py in pts)
            line = f"stroke {geom}" + suffix
        elif kind in ("pen", "marker"):
            raw_moves = args.get("moves")
            raw_points = args.get("points")
            start: tuple[float, float] | None = (x, y) if x is not None and y is not None else None
            if isinstance(raw_points, list):
                pts = point_list("points", raw_points, 2, 65)
                start = (pts[0][0], pts[0][1])
                moves = [(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) for i in range(1, len(pts))]
            elif isinstance(raw_moves, list):
                if start is None:
                    raise ToolError(f"{kind} needs x and y before moves.")
                moves = point_list("moves", raw_moves, 1, 64)
            else:
                raise ToolError(f"{kind} needs points (absolute [x, y] pairs) or x,y plus moves.")
            if len(moves) > 64:
                raise ToolError("moves takes at most 64 relative moves.")
            isx, isy = need_num("x", start[0]), need_num("y", start[1])
            geom = " ".join(f"{dx} {dy}" for dx, dy in moves)
            line = f"{kind} {isx} {isy} {geom}" + suffix
        elif kind in ("box", "highlight", "ellipse"):
            if ref is not None and x is None and y is None and w is None and h is None:
                x, y, w, h = ref.x, ref.y, ref.w, ref.h
            ix, iy = need_num("x", x), need_num("y", y)
            iw, ih = need_num("w", w), need_num("h", h)
            geom = f"{ix} {iy} {iw} {ih}"
            line = f"{kind} {geom}" + (f" {quote(label)}" if label else "") + suffix
        elif kind == "circle":
            if ref is not None and x is None and y is None and r is None:
                cx0, cy0 = ref.center
                x, y = cx0, cy0
                r = max(ref.w, ref.h) / 2.0 + 6.0
            ix, iy, ir = need_num("x", x), need_num("y", y), need_num("r", r)
            line = f"circle {ix} {iy} {ir}" + (f" {quote(label)}" if label else "") + suffix
        elif kind in ("arrow", "line"):
            if ref is not None and x is None and y is None and x2 is None and y2 is None:
                if kind == "arrow":
                    arrow = self.engine._point_arrow(
                        ref, int(frame.width), int(frame.height), label or _short(ref.text, 24) or "point"
                    )
                    if not arrow:
                        cx0, cy0 = ref.center
                        r0 = max(10, int(round(min(max(ref.w, ref.h) / 2.0 + 8.0, 80.0))))
                        line = f"circle {int(round(cx0))} {int(round(cy0))} {r0}" + (
                            f" {quote(label)}" if label else ""
                        ) + suffix
                    else:
                        line = arrow + suffix
                else:
                    raise ToolError("line needs x, y, x2 and y2.")
            else:
                ix, iy = need_num("x", x), need_num("y", y)
                ix2, iy2 = need_num("x2", x2), need_num("y2", y2)
                line = f"{kind} {ix} {iy} {ix2} {iy2}" + (
                    f" {quote(label)}" if label and kind != "line" else ""
                ) + suffix
        elif kind in ("label", "text", "card"):
            body = text or label
            if not body:
                raise ToolError(f"{kind} needs text.")
            if x is None or y is None:
                if ref is not None:
                    x, y = ref.x + ref.w / 2.0, ref.y + ref.h / 2.0
                else:
                    x, y = frame.width / 2.0, frame.height * 0.42
            ix, iy = need_num("x", x), need_num("y", y)
            line = f"{kind} {ix} {iy} {quote(body[:600] if kind == 'card' else body)}" + suffix
        elif kind == "answer":
            if not text:
                raise ToolError("answer needs text.")
            if x is not None and y is not None:
                ix, iy = need_num("x", x), need_num("y", y)
                line = f"answer {ix} {iy} {quote(text)}" + suffix
            else:
                line = f"answer {quote(text)}" + suffix
        else:  # step
            if x is None or y is None:
                if ref is not None:
                    x, y = ref.x + ref.w / 2.0, ref.y + ref.h / 2.0
                else:
                    raise ToolError("step needs x and y.")
            ix, iy = need_num("x", x), need_num("y", y)
            try:
                n = int(float(args.get("n", args.get("number", 1))))
            except (TypeError, ValueError):
                n = 1
            n = max(1, min(99, n))
            line = f"step {n} {ix} {iy}" + (f" {quote(label)}" if label else "") + suffix

        cmd = self._parse(line, frame)
        self._check_alive()
        res = await self.executor.execute(cmd, frame)
        if res.error:
            raise ToolError(str(res.error))
        summary = f"Drew {kind}" + (f" ({_short(text or label, 24)})" if (text or label) else "")
        self.last_summary = summary
        return {
            "text": f"{summary} on the overlay, nothing was clicked.",
            "details": {"kind": kind, "command": cmd.raw, "overlay": True},
            "isError": False,
        }

    async def desktop_answer(self, args: dict[str, Any]) -> dict[str, Any]:
        text = str(args.get("text") or "").strip()
        if not text:
            raise ToolError("text is required.")
        if len(text) > 4000:
            raise ToolError("Answer is too long (4000 characters max).")
        frame = await self._fresh_frame()
        x, y = args.get("x"), args.get("y")
        if x is not None and y is not None:
            try:
                ix, iy = int(round(float(x))), int(round(float(y)))
            except (TypeError, ValueError):
                raise ToolError("x and y must be numbers.") from None
            line = f"answer {ix} {iy} {quote(text)}"
        else:
            line = f"answer {quote(text)}"
        cmd = self._parse(line, frame)
        self.engine._step_start("Show answer")
        t0 = time.monotonic()
        ok = False
        try:
            res = await self.executor.execute(cmd, frame)
            if res.error:
                raise ToolError(str(res.error))
            ok = True
            summary = "Shown answer"
            self.last_summary = summary
            result = {
                "text": "Answer card is now visible on screen.",
                "details": {"answer_chars": len(text), "overlay": True},
                "isError": False,
            }
            if not self.guide:
                # Guide answers often need a following annotation turn; only
                # terminate in Drive/dry-run where the answer completes the request.
                result["terminate"] = True
            return result
        finally:
            self.engine._step_end(ok, time.monotonic() - t0)

    async def desktop_wait(self, args: dict[str, Any]) -> dict[str, Any]:
        try:
            ms = int(float(args.get("ms", 500)))
        except (TypeError, ValueError):
            ms = 500
        ms = max(0, min(10000, ms))
        frame = await self._fresh_frame()
        cmd = self._parse(f"wait {ms}", frame)
        res = await self.executor.execute(cmd, frame)
        if res.error:
            raise ToolError(str(res.error))
        result: dict[str, Any] = {
            "text": f"Waited {ms} ms.",
            "details": {"ms": ms},
            "isError": False,
        }
        if self.live:
            try:
                fresh = await self._fresh_frame()
            except asyncio.CancelledError:
                raise
            except Exception:
                fresh = None
            if fresh is not None:
                result["details"].update(self._freshness(fresh))
                include_image = args.get("include_image", True)
                if not isinstance(include_image, bool):
                    include_image = True
                if include_image:
                    self._attach_frame_image(result, fresh)
        return result

    async def desktop_screenshot(self, args: dict[str, Any]) -> dict[str, Any]:
        self._ensure_mutating()
        frame = await self._fresh_frame()
        cmd = self._parse(f"copy 0 0 {int(frame.width)} {int(frame.height)}", frame)
        await self._mutate(cmd, frame, None)
        summary = "Copied screenshot to clipboard"
        self.last_summary = summary
        return {
            "text": self._dry_text(summary + "."),
            "details": {"width": int(frame.width), "height": int(frame.height), "live": self.live},
            "isError": False,
        }

    async def desktop_controller(self, args: dict[str, Any]) -> dict[str, Any]:
        """Run a planner-authored local screen+input controller at capture speed.

        The controller source is AST-validated and executed in a scrubbed
        subprocess with only ``api.grab()``/``api.grab_roi()`` (latest frame
        immediately; use ``api.next_frame()``/``api.wait_change()`` to wait for
        a new frame) and ordinary keyboard/mouse input. It has no
        file/OS/network/game-internal access, and runs only in live Drive mode
        with confirmations off (YOLO).
        """
        # Clear any earlier steer latch before the first await, so a new user
        # instruction arriving during frame/shared-capture setup is not lost.
        steer_signal = getattr(self, "steer_signal", None)
        if steer_signal is not None:
            try:
                steer_signal.clear()
            except Exception:
                pass
        self._check_alive()
        self._ensure_mutating()
        if not self.live:
            raise ToolError("desktop_controller only runs in live Drive mode (not Guide or dry-run).")
        gate = self.gate
        if gate is not None and bool(getattr(gate, "confirmations", False)):
            raise ToolError(
                "desktop_controller runs rapid local input without per-action confirmations; "
                "turn confirmations off (YOLO/full Drive) or use the regular desktop tools."
            )
        code = args.get("code")
        try:
            script_runner.validate_controller_code(code)
        except script_runner.ControllerValidationError as exc:
            raise ToolError(str(exc)) from None
        seconds_raw = args.get("seconds", 20)
        try:
            seconds = float(seconds_raw)
        except (TypeError, ValueError):
            raise ToolError("seconds must be a number between 1 and 240.") from None
        if not math.isfinite(seconds) or seconds < 1.0 or seconds > 240.0:
            raise ToolError("seconds must be between 1 and 240.")
        include_image = args.get("include_image", True)
        if not isinstance(include_image, bool):
            include_image = True
        description = str(args.get("description") or "").strip()[:120]
        fg_info = self._foreground_info_safe()
        shared_pids = self._shared_browser_pids()
        preflight_error = controller_focus_preflight_error(
            fg_info,
            owner_pid=os.getpid(),
            shared_browser_pids=shared_pids,
        )
        if preflight_error:
            raise ToolError(preflight_error)
        try:
            fg_pid = int(fg_info.get("pid") or 0)
        except (TypeError, ValueError):
            fg_pid = 0
        # Bind this controller run to its target process(es). For game/shared
        # browser runs that is the shared browser PID; for ordinary desktop
        # work it is the app that was foreground when the controller started.
        # The worker aborts if the target closes or focus leaves it instead of
        # typing/clicking whatever app happens to be on screen later.
        active_brain = getattr(self.engine, "_active_brain", None)
        game_ctx = getattr(active_brain, "game_context", None) if active_brain is not None else None
        if not isinstance(game_ctx, dict):
            game_ctx = None
        shared_game = bool(shared_pids) and (
            bool(getattr(self, "_browser_shared", False)) or game_ctx is not None
        )
        if shared_game:
            target_pids = list(shared_pids)
            if fg_pid not in target_pids and fg_pid != os.getpid():
                fg_dialog = _foreground_dialog_kind(fg_info)
                if fg_dialog and fg_dialog[0] == "security":
                    raise ToolError(
                        f"Security dialog is in focus ({fg_dialog[1]}); refusing to "
                        "run a game controller over it."
                    )
                # Recover from a shell flyout (notifications/start/search) or
                # another stray window by dismissing shell UI and raising the
                # shared game browser, then verifying focus. Never click into
                # the other window; only our own shared browser is focused.
                session = getattr(self, "_browser", None) or getattr(
                    self.engine, "_shared_game_browser", None
                )
                for _attempt in range(2):
                    if _is_shell_overlay(fg_info):
                        _dismiss_shell_overlay_escape()
                        await asyncio.sleep(0.15)
                    if session is not None:
                        try:
                            await self._bring_browser_to_front(session)
                        except Exception:
                            pass
                        await asyncio.sleep(0.18)
                    fg_info = self._foreground_info_safe()
                    try:
                        fg_pid = int(fg_info.get("pid") or 0)
                    except (TypeError, ValueError):
                        fg_pid = 0
                    if fg_pid in target_pids:
                        break
                if fg_pid not in target_pids:
                    app = str(fg_info.get("app") or "unknown")
                    raise ToolError(
                        "The shared game browser is not focused "
                        f"(foreground is {app!r}). AirDrive tried to bring the game "
                        "window to the front but focus did not return; dismiss the "
                        "dialog/flyout and retry."
                    )
        else:
            target_pids = [fg_pid] if fg_pid and fg_pid != os.getpid() else []
        target_app = str(fg_info.get("app") or "")
        target_title = str(fg_info.get("title") or "")
        frame = await self._fresh_frame()
        disp = getattr(self.engine, "display", None) or getattr(frame, "display", None)
        if disp is not None:
            display_cfg = {
                "display_id": int(getattr(disp, "display_id", 1) or 1),
                "x": float(getattr(disp, "x", 0.0) or 0.0),
                "y": float(getattr(disp, "y", 0.0) or 0.0),
                "width_pt": float(getattr(disp, "width_pt", frame.width) or frame.width),
                "height_pt": float(getattr(disp, "height_pt", frame.height) or frame.height),
                "scale": float(getattr(disp, "scale", 1.0) or 1.0),
                "is_main": bool(getattr(disp, "is_main", True)),
            }
        else:
            dx, dy, dw, dh = self._display_tuple(frame)
            display_cfg = {
                "display_id": 1,
                "x": dx,
                "y": dy,
                "width_pt": dw or float(frame.width),
                "height_pt": dh or float(frame.height),
                "scale": 1.0,
                "is_main": True,
            }
        config = {
            "frame_width": int(frame.width),
            "frame_height": int(frame.height),
            "display": display_cfg,
            "seconds": seconds,
            "owner_pid": os.getpid(),
            "worker_key": self._controller_worker_key(),
            "reset_state": self._controller_runs == 0,
            "target_pids": target_pids,
            "target_app": target_app,
            "target_title": target_title,
            "require_target_focus": bool(target_pids),
            # Game tasks get transparent menu recovery in the controller:
            # when an active board disappears behind a Play/start menu the
            # controller API can re-click the primary button so generated
            # scripts do not get stuck on a game-over screen.
            "auto_game_menu": bool(game_ctx is not None),
        }

        # Use the main capturer's high-fps shared frame channel when the
        # engine supports it. This avoids a second DXGI/dxcam consumer and
        # its MSS fallback, keeping controller screen reads at capture speed.
        self._check_alive()
        prewarm_task: asyncio.Task | None = None
        if (
            not self._controller_worker_warmed
            and getattr(self.engine, "capturer", None) is not None
        ):
            prewarm_task = asyncio.create_task(
                self._prewarm_controller_worker(), name="airdrive-controller-prewarm"
            )
        shared_token = None
        begin_shared = getattr(self.engine, "begin_controller_capture", None)
        if callable(begin_shared):
            try:
                shared = begin_shared()
                if hasattr(shared, "__await__"):
                    shared = await shared
                if isinstance(shared, dict) and shared.get("name"):
                    config["shared_frame_name"] = str(shared["name"])
                    shared_token = shared
            except asyncio.CancelledError:
                if prewarm_task is not None and not prewarm_task.done():
                    prewarm_task.cancel()
                raise
            except Exception:
                shared_token = None
        try:
            self._check_alive()
        except BaseException:
            if prewarm_task is not None and not prewarm_task.done():
                prewarm_task.cancel()
            end_now = getattr(self.engine, "end_controller_capture", None)
            if callable(end_now) and shared_token is not None:
                try:
                    ended = end_now(shared_token)
                    if hasattr(ended, "__await__"):
                        await ended
                except Exception:
                    pass
            raise
        if prewarm_task is not None:
            try:
                await prewarm_task
            except asyncio.CancelledError:
                end_now = getattr(self.engine, "end_controller_capture", None)
                if callable(end_now) and shared_token is not None:
                    try:
                        ended = end_now(shared_token)
                        if hasattr(ended, "__await__"):
                            await ended
                    except Exception:
                        pass
                raise
            except Exception:
                pass
        step_label = f"Controller: {_short(description, 30)}" if description else "Running local controller"
        step_started = False
        t0 = time.monotonic()
        try:
            self.engine._step_start(step_label)
            step_started = True
        except Exception:
            pass
        last_ui = 0.0
        streamed_logs: deque[str] = deque(maxlen=40)
        salvaged: dict[str, Any] | None = None

        def progress_cb(event: dict[str, Any]) -> None:
            nonlocal last_ui, salvaged
            if not isinstance(event, dict):
                return
            kind = str(event.get("type") or "")
            if kind == "log":
                line = str(event.get("line") or "").strip()
                if line:
                    streamed_logs.append(line)
            elif kind == "progress":
                now = time.monotonic()
                if now - last_ui < 0.3:
                    return
                last_ui = now
                try:
                    fps_v = float(event.get("fps") or 0.0)
                except (TypeError, ValueError):
                    fps_v = 0.0
                try:
                    keys_v = int(event.get("keys") or 0) + int(event.get("mouse") or 0)
                except (TypeError, ValueError):
                    keys_v = 0
                try:
                    elapsed_v = float(event.get("elapsed_s") or 0.0)
                except (TypeError, ValueError):
                    elapsed_v = 0.0
                detail = f"Controller {elapsed_v:.1f}s · {fps_v:.0f} fps · {keys_v} inputs"
                if streamed_logs:
                    detail += f" · {_short(streamed_logs[-1], 32)}"
                try:
                    self.engine._set_state("working", detail)
                except Exception:
                    pass
            elif kind == "salvage":
                if isinstance(event.get("result"), dict):
                    salvaged = event["result"]

        ok = False
        outcome: dict[str, Any] = {}
        self._controller_runs += 1
        try:
            outcome = await script_runner.run_controller_subprocess(
                code,
                config,
                timeout_s=seconds + 8.0,
                progress_cb=progress_cb,
                cancel_event=_ControllerCancel(steer_signal, self.killswitch, self.engine),
            )
            ok = bool(outcome.get("ok"))
            if isinstance(outcome, dict):
                self._controller_worker_warmed = True
        except asyncio.CancelledError:
            if salvaged:
                try:
                    self.engine._log(
                        "controller aborted; salvage: "
                        + json.dumps(
                            {
                                "logs": list(salvaged.get("logs") or [])[-8:],
                                "counts": salvaged.get("counts") or {},
                                "stats": salvaged.get("stats") or {},
                            },
                            ensure_ascii=False,
                        )[:1500]
                    )
                except Exception:
                    pass
            raise
        finally:
            if step_started:
                try:
                    self.engine._step_end(ok, time.monotonic() - t0)
                except Exception:
                    pass
            end_shared = getattr(self.engine, "end_controller_capture", None)
            if callable(end_shared):
                try:
                    ended = end_shared(shared_token)
                    if hasattr(ended, "__await__"):
                        await ended
                except Exception:
                    pass
        self.mutated = True
        status = str(outcome.get("status") or ("done" if ok else "error"))
        counts = outcome.get("counts") if isinstance(outcome.get("counts"), dict) else {}
        stats = outcome.get("stats") if isinstance(outcome.get("stats"), dict) else {}
        try:
            duration_s = max(0.0, float(outcome.get("duration_ms") or 0.0) / 1000.0)
        except (TypeError, ValueError):
            duration_s = 0.0
        explicit_success = bool(
            outcome.get("result_success") is True
            and ok
            and not bool(outcome.get("timed_out"))
            and status in ("finished", "done")
        )
        try:
            avg_fps = float(stats.get("fps") or 0.0)
        except (TypeError, ValueError):
            avg_fps = 0.0
        if not math.isfinite(avg_fps) or avg_fps < 0.0:
            avg_fps = 0.0
        if avg_fps <= 0.0 and duration_s > 0.0:
            try:
                frames_v = float(counts.get("frames") or 0)
            except (TypeError, ValueError):
                frames_v = 0.0
            if frames_v > 0.0:
                avg_fps = frames_v / duration_s
        head = f"Controller {status} in {duration_s:.2f}s"
        if description:
            head += f" ({description})"
        head += (
            f": frames={int(counts.get('frames', 0) or 0)}, "
            f"keys={int(counts.get('keys', 0) or 0)}, "
            f"mouse={int(counts.get('mouse', 0) or 0)}, "
            f"typed_chars={int(counts.get('typed_chars', 0) or 0)}, "
            f"scrolls={int(counts.get('scrolls', 0) or 0)}."
        )
        lines = [head]
        if stats:
            lines.append(
                "Telemetry: "
                f"fps={stats.get('fps', 0)}, "
                f"grab_p50={stats.get('grab_ms_p50', 0)}ms, "
                f"grab_p95={stats.get('grab_ms_p95', 0)}ms, "
                f"backend={stats.get('backend', '?')}, "
                f"screen_changes={stats.get('screen_changes', '?')}."
            )
        snapshot_text, snapshot_detail = state_snapshot_view(outcome.get("state_snapshot"))
        if snapshot_text:
            lines.append("State snapshot: " + snapshot_text)
        checkpoints_text, checkpoints_detail = checkpoints_view(outcome.get("checkpoints"))
        if checkpoints_text:
            lines.append("Checkpoints: " + checkpoints_text)
        result_text = str(outcome.get("result") or "").strip()
        if result_text:
            lines.append("Result: " + result_text[:2_000])
        if explicit_success:
            lines.append("Success: controller verified the goal (success=True).")
        error_text = str(outcome.get("error") or "").strip()
        if error_text:
            lines.append("Error:\n" + error_text[-3_000:])
        visible_text = [
            str(line)[:80]
            for line in (outcome.get("visible_text") or [])
            if str(line).strip()
        ][:12]
        target_lost = bool(outcome.get("target_lost"))
        if target_lost:
            lines.append(
                "Target lost: the controller's target window/browser closed or lost focus; "
                "no further input was sent to other windows."
            )
        if visible_text:
            lines.append("Visible text at stop: " + " | ".join(visible_text)[:900])
        logs = [str(line) for line in (outcome.get("logs") or []) if str(line).strip()]
        if logs:
            tail = "\n".join(logs[-40:])
            if len(tail) > 4_000:
                tail = tail[-4_000:]
            lines.append("Logs:\n" + tail)
        events = outcome.get("input_events")
        if isinstance(events, list) and events:
            timeline = ", ".join(
                f"{e.get('t')}s {e.get('kind')}({e.get('detail')})"
                for e in events[-12:]
                if isinstance(e, dict)
            )
            if timeline:
                lines.append("Inputs (last 12): " + timeline[:1_500])
        stdout = str(outcome.get("stdout") or "").strip()
        if not logs and stdout:
            lines.append("Output:\n" + stdout[-2_000:])
        stderr = str(outcome.get("stderr") or "").strip()
        if not ok and stderr and stderr not in error_text:
            lines.append("Stderr:\n" + stderr[-1_500:])
        inputs = (
            int(counts.get("keys", 0) or 0)
            + int(counts.get("mouse", 0) or 0)
            + int(counts.get("scrolls", 0) or 0)
            + int(counts.get("typed_chars", 0) or 0)
        )
        steered = status == "steered"
        if steered:
            lines.append(
                "Controller stopped early because the user sent a new instruction. Do not retry it; "
                "process the latest URGENT USER UPDATE next."
            )
        if not steered and duration_s >= 15.0 and inputs <= 3:
            lines.append(
                f"Hint: only {inputs} input event(s) were sent in {duration_s:.0f}s. The controller "
                "likely stalled, failed to recognize the live screen, or the target app/game was on "
                "a start/menu/game-over prompt. Inspect the final screenshot, handle that state first, "
                "add early-exit logging, and validate a short 10-20s run before retrying."
            )
        if not steered and ("stalled" in error_text.lower() or status == "stopped"):
            lines.append(
                "Hint: early-exit diagnostic - inspect Logs/Result/final screenshot, fix the expected "
                "screen state (start/play/continue/game-over prompt, region, color) or exit early with "
                "api.finish(...) instead of looping. Reuse your previous controller shape with small changes."
            )
        result: dict[str, Any] = {
            "text": "\n".join(lines),
            "details": {
                "ok": ok,
                "status": status,
                "seconds": seconds,
                "duration_ms": outcome.get("duration_ms"),
                "elapsed_s": round(duration_s, 2),
                "fps": round(float(avg_fps), 1),
                "avg_fps": round(float(avg_fps), 1),
                "success": explicit_success,
                "counts": counts,
                "stats": stats,
                "input_events": events if isinstance(events, list) else [],
                "state_keys": list(outcome.get("state_keys") or []),
                "state_snapshot": snapshot_detail,
                "checkpoints": checkpoints_detail,
                "exit_code": outcome.get("exit_code"),
                "timed_out": bool(outcome.get("timed_out")),
                "description": description,
                "visible_text": visible_text,
                "target_lost": target_lost,
            },
            "isError": not ok,
        }
        if explicit_success:
            result["terminate"] = True
        if include_image:
            try:
                prev_seq = self._frame_seq(frame)
                if prev_seq is not None:
                    fresh = await self._wait_frame_after(
                        prev_seq, POST_CONTROLLER_FRAME_WAIT_S
                    )
                else:
                    fresh = await self._fresh_frame()
                data = base64.b64encode(bytes(fresh.jpeg)).decode("ascii")
                result["images"] = [{"data": data, "mimeType": "image/jpeg"}]
                result["text"] += "\nFinal screenshot attached."
            except Exception:
                pass
        self.last_summary = f"Ran local controller ({status})"
        return result

    # ---------------- isolated browser (CDP) ----------------
    @staticmethod
    def _browser_alive(session: Any) -> bool:
        if session is None:
            return False
        running = getattr(session, "running", False)
        if callable(running):
            try:
                running = running()
            except Exception:
                return False
        return bool(running)

    def _close_owned_browser(self, session: Any) -> None:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass

    def _close_browser_sync(self) -> None:
        session = getattr(self, "_browser", None)
        shared = bool(getattr(self, "_browser_shared", False))
        self._browser = None
        self._browser_shared = False
        if not shared:
            self._close_owned_browser(session)

    def close_browser_sync(self) -> None:
        """Public synchronous cleanup hook (engine/app shutdown)."""
        self._close_browser_sync()

    async def close_browser(self) -> None:
        """Detach a shared browser session, or close a task-owned one (idempotent)."""
        session = getattr(self, "_browser", None)
        shared = bool(getattr(self, "_browser_shared", False))
        self._browser = None
        self._browser_shared = False
        if session is not None and not shared:
            try:
                await asyncio.to_thread(session.close)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

    def _shared_browser_pids(self) -> tuple[int, ...]:
        """PIDs of any shared game browser this host may legitimately be focused on."""
        pids: list[int] = []
        candidates = [getattr(self, "_browser", None)]
        try:
            candidates.append(getattr(self.engine, "_shared_game_browser", None))
        except Exception:
            pass
        for session in candidates:
            if session is None:
                continue
            try:
                raw = getattr(session, "pid", None)
                if callable(raw):
                    raw = raw()
            except Exception:
                raw = None
            try:
                pid = int(raw or 0)
            except (TypeError, ValueError):
                pid = 0
            if pid > 0 and pid not in pids:
                pids.append(pid)
        return tuple(pids)

    @staticmethod
    async def _bring_browser_to_front(session: Any) -> bool:
        fn = getattr(session, "bring_to_front", None)
        if not callable(fn):
            return False
        try:
            result = await asyncio.to_thread(fn)
            if hasattr(result, "__await__"):
                result = await result
        except asyncio.CancelledError:
            raise
        except Exception:
            return False
        return bool(result) if result is not None else True

    @staticmethod
    def _browser_number(value: Any, name: str) -> float:
        if isinstance(value, bool) or value is None:
            raise ToolError(f"{name} must be a number.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ToolError(f"{name} must be a number.") from None
        if not math.isfinite(number):
            raise ToolError(f"{name} must be finite.")
        return number

    def _browser_plan(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        """Validate browser action arguments and build its safety-gate Command."""
        from .core import browser as browser_core

        plan: dict[str, Any] = {"action": action}
        if action == "open":
            raw = args.get("url")
            url = None
            if raw is not None and raw != "":
                url = browser_core.validate_url(raw)
            plan["url"] = url
            target = url or "about:blank"
            plan["gate"] = Command("open", {"text": target}, f"open {quote(target)}", 0)
            plan["summary"] = "Would open an isolated browser" + (f" at {url}" if url else "")
        elif action == "navigate":
            raw = args.get("url")
            url = browser_core.validate_url(raw if raw is not None else "")
            plan["url"] = url
            plan["gate"] = Command("open", {"text": url}, f"open {quote(url)}", 0)
            plan["summary"] = f"Would navigate to {url}"
        elif action == "click":
            ref = args.get("ref")
            if isinstance(ref, str) and ref.strip():
                key = ref.strip().lower()
                plan["ref"] = key
                plan["x"] = None
                plan["y"] = None
                plan["gate"] = Command(
                    "click", {"x": 0, "y": 0, "button": "left", "count": 1}, "click 0 0", 0
                )
                plan["summary"] = f"Would click [{key}] in the isolated browser"
            else:
                if args.get("x") is None or args.get("y") is None:
                    raise ToolError("click needs a ref or both x and y.")
                x = self._browser_number(args.get("x"), "x")
                y = self._browser_number(args.get("y"), "y")
                if x < 0 or y < 0:
                    raise ToolError("x and y must be non-negative viewport pixels.")
                if x > 100000 or y > 100000:
                    raise ToolError("x and y are too large.")
                cmd = parse_line(f"click {int(round(x))} {int(round(y))}", width=None, height=None)
                if not isinstance(cmd, Command):
                    raise ToolError(str(getattr(cmd, "reason", None) or "Invalid click coordinates."))
                plan["ref"] = None
                plan["x"] = x
                plan["y"] = y
                plan["gate"] = cmd
                plan["summary"] = f"Would click at ({x:.0f},{y:.0f}) in the isolated browser"
        elif action == "type_text":
            ref = args.get("ref")
            if not isinstance(ref, str) or not ref.strip():
                raise ToolError("type_text needs a ref from observe.")
            text = args.get("text")
            if not isinstance(text, str) or not text:
                raise ToolError("text is required.")
            if len(text) > 2000:
                raise ToolError("Text is too long (2000 characters max). Split it into smaller calls.")
            for ch in text:
                if (ord(ch) < 32 and ch not in "\n\r\t") or ord(ch) == 127:
                    raise ToolError("text must not contain control characters.")
            cmd = parse_line(f"type {quote(text)}", width=None, height=None)
            if not isinstance(cmd, Command):
                raise ToolError(str(getattr(cmd, "reason", None) or "Could not validate typed text."))
            key = ref.strip().lower()
            plan.update(
                ref=key,
                text=text,
                gate=cmd,
                summary=f"Would type {len(text)} character{'s' if len(text) != 1 else ''} into [{key}]",
            )
        elif action == "key":
            spec = browser_core.parse_key_spec(args.get("keys"))
            cmd = parse_line(spec["gate"], width=None, height=None)
            if not isinstance(cmd, Command):
                raise ToolError(str(getattr(cmd, "reason", None) or "Invalid key chord."))
            plan.update(
                spec=spec,
                keys=args.get("keys"),
                gate=cmd,
                summary=f"Would press {spec['display']} in the isolated browser",
            )
        elif action == "scroll":
            dy = args.get("dy")
            pages = args.get("pages")
            if dy is None and pages is None:
                raise ToolError("scroll needs dy (pixels) or pages.")
            if dy is not None and pages is not None:
                raise ToolError("Provide either dy or pages, not both.")
            if dy is not None:
                val = self._browser_number(dy, "dy")
                if abs(val) > 10000:
                    raise ToolError("dy is too large (max 10000 pixels per call).")
                total = val
                plan.update(dy=val, pages=None, summary=f"Would scroll {val:+.0f} px vertically")
            else:
                val = self._browser_number(pages, "pages")
                if abs(val) > 10:
                    raise ToolError("pages is too large (max 10 pages per call).")
                total = val * 680.0
                plan.update(dy=None, pages=val, summary=f"Would scroll {val:+g} page(s) vertically")
            cmd = parse_line(f"scroll 640 400 0 {int(round(total))}", width=None, height=None)
            if not isinstance(cmd, Command):
                raise ToolError(str(getattr(cmd, "reason", None) or "Invalid scroll delta."))
            plan["gate"] = cmd
        elif action == "close":
            plan["gate"] = parse_line("press escape", width=None, height=None)
            plan["summary"] = "Would close the isolated browser and clear its temporary profile"
        elif action == "observe":
            plan["summary"] = "Would observe the isolated browser"
        elif action == "screenshot":
            plan["summary"] = "Would capture an isolated browser screenshot"
        elif action == "status":
            plan["summary"] = "Would report isolated browser status (no browser is running)"
        return plan

    def _browser_simulated(self, action: str, summary: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        details: dict[str, Any] = {
            "ok": True,
            "action": action,
            "dry_run": True,
            "simulated": True,
        }
        if extra:
            details.update(extra)
        return {
            "text": self._dry_text(summary + "."),
            "details": details,
            "isError": False,
        }

    def _browser_result(self, action: str, snap: Any, include_image: bool) -> dict[str, Any]:
        from .core import browser as browser_core

        snap = dict(snap) if isinstance(snap, dict) else {}
        jpeg = snap.pop("jpeg", None)
        summary = str(snap.get("summary") or "").strip()
        text = browser_core.format_snapshot(snap)
        if summary:
            text = f"{summary}.\n{text}"
        details: dict[str, Any] = {"ok": True, "action": action}
        details.update(browser_core.snapshot_details(snap))
        if summary:
            details["summary"] = summary
        result: dict[str, Any] = {"text": text, "details": details, "isError": False}
        if include_image and isinstance(jpeg, (bytes, bytearray)) and jpeg:
            try:
                result["images"] = [
                    {"data": base64.b64encode(bytes(jpeg)).decode("ascii"), "mimeType": "image/jpeg"}
                ]
            except Exception:
                pass
        return result

    async def desktop_browser(self, args: dict[str, Any]) -> dict[str, Any]:
        from .core import browser as browser_core

        action = str(args.get("action") or "").strip().lower()
        if action not in _BROWSER_ACTIONS:
            raise ToolError(
                "action must be one of: open, navigate, observe, click, type_text, key, scroll, "
                "screenshot, close, status."
            )
        if self.guide:
            raise ToolError(
                "Guide mode only observes, answers and annotates; desktop_browser never opens or "
                "controls a browser."
            )
        include_image = args.get("include_image", True)
        if not isinstance(include_image, bool):
            include_image = True
        try:
            plan = self._browser_plan(action, args)
        except browser_core.BrowserError as exc:
            raise ToolError(str(exc)) from None

        if action in _BROWSER_READ_ONLY:
            if self.dry_run:
                extra = {"running": False} if action == "status" else {}
                return self._browser_simulated(action, str(plan.get("summary") or action), extra)
            if not self.live:
                raise ToolError("desktop_browser only runs in live Drive mode (not Guide or dry-run).")
            self._check_alive()
            session = self._browser
            if action == "status":
                if session is None:
                    stat: dict[str, Any] = {"running": False}
                else:
                    try:
                        stat = await asyncio.to_thread(session.status)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        raise ToolError("Could not read browser status.") from None
                if not isinstance(stat, dict):
                    stat = {"running": False}
                running = bool(stat.get("running"))
                if running:
                    text = (
                        f'Browser running ({stat.get("browser") or "browser"}): '
                        f'"{_short(stat.get("title") or "", 120)}" — {stat.get("url") or ""} '
                        f'({int(stat.get("elements") or 0)} element(s) in the last snapshot).'
                    )
                else:
                    text = "No browser is open."
                details: dict[str, Any] = {"ok": True, "action": "status", "running": running}
                for key in ("browser", "url", "title", "elements", "popups_closed"):
                    if key in stat:
                        details[key] = stat[key]
                return {"text": text, "details": details, "isError": False}
            if session is None or not self._browser_alive(session):
                raise ToolError("No browser is open. Call desktop_browser with action 'open' first.")
            try:
                if action == "observe":
                    snap = await asyncio.to_thread(session.observe, include_image=include_image)
                else:
                    snap = await asyncio.to_thread(session.screenshot, include_image=include_image)
            except asyncio.CancelledError:
                raise
            except browser_core.BrowserError as exc:
                raise ToolError(str(exc)) from None
            except Exception:
                raise ToolError("Browser operation failed.") from None
            self._check_alive()
            return self._browser_result(action, snap, include_image)

        # Mutating actions: dry-run simulates; live Drive passes safety, pause and limit checks.
        if self.dry_run:
            gate_cmd = plan.get("gate")
            if gate_cmd is not None and self.gate is not None:
                await self._gate(gate_cmd, None)
            extra: dict[str, Any] = {}
            if action in ("open", "navigate"):
                extra["url"] = plan.get("url") or ""
            return self._browser_simulated(action, str(plan.get("summary") or action), extra)
        if not self.live:
            raise ToolError("desktop_browser only runs in live Drive mode (not Guide or dry-run).")

        session = self._browser
        target_ref: ControlRef | None = None
        if action in ("click", "type_text") and plan.get("ref") and session is not None:
            peek = None
            peek_fn = getattr(session, "peek_ref", None)
            if callable(peek_fn):
                try:
                    peek = peek_fn(plan["ref"])
                except Exception:
                    peek = None
            if isinstance(peek, dict):
                target_ref = ControlRef(
                    id=str(peek.get("ref") or plan["ref"]),
                    text=str(peek.get("text") or ""),
                    x=0.0,
                    y=0.0,
                    w=0.0,
                    h=0.0,
                    source="browser",
                    control_type=str(peek.get("type") or ""),
                )
        frame = await self._fresh_frame() if self.gate is not None else None
        await self._gate(plan["gate"], frame, target_ref)
        await self._wait_if_paused()
        self._check_alive()
        if action not in ("open", "close") and not self._browser_alive(session):
            raise ToolError("No browser is open. Call desktop_browser with action 'open' first.")
        self.mutated = True

        if action == "close":
            session = self._browser
            shared = bool(getattr(self, "_browser_shared", False))
            self._browser = None
            self._browser_shared = False
            if session is None:
                return {
                    "text": "No browser was open; nothing to close.",
                    "details": {"ok": True, "action": "close", "running": False, "closed": False},
                    "isError": False,
                }
            if shared:
                running = self._browser_alive(session)
                self.last_summary = "Detached from the shared game browser"
                return {
                    "text": "Detached from the shared game browser; the window was left running.",
                    "details": {
                        "ok": True,
                        "action": "close",
                        "running": running,
                        "closed": False,
                        "detached": True,
                    },
                    "isError": False,
                }
            try:
                await asyncio.to_thread(session.close)
            except asyncio.CancelledError:
                raise
            except Exception:
                raise ToolError("Could not close the browser cleanly.") from None
            self.last_summary = "Closed the isolated browser"
            return {
                "text": "Closed the isolated browser and cleared its temporary profile.",
                "details": {"ok": True, "action": "close", "running": False, "closed": True},
                "isError": False,
            }

        try:
            if action == "open":
                if session is None:
                    session = _new_browser_session()
                    self._browser = session
                    self._browser_shared = False
                snap = await asyncio.to_thread(
                    session.open, plan.get("url"), include_image=include_image
                )
                await self._bring_browser_to_front(session)
            elif action == "navigate":
                snap = await asyncio.to_thread(
                    session.navigate, plan.get("url"), include_image=include_image
                )
            elif action == "click":
                snap = await asyncio.to_thread(
                    session.click,
                    ref=plan.get("ref"),
                    x=plan.get("x"),
                    y=plan.get("y"),
                    include_image=include_image,
                )
            elif action == "type_text":
                snap = await asyncio.to_thread(
                    session.type_text,
                    plan.get("ref"),
                    plan.get("text"),
                    include_image=include_image,
                )
            elif action == "key":
                snap = await asyncio.to_thread(
                    session.key, plan.get("keys"), include_image=include_image
                )
            elif action == "scroll":
                snap = await asyncio.to_thread(
                    session.scroll,
                    dy=plan.get("dy"),
                    pages=plan.get("pages"),
                    include_image=include_image,
                )
            else:
                raise ToolError(f"Unknown browser action: {action}")
        except ToolError:
            raise
        except asyncio.CancelledError:
            raise
        except browser_core.BrowserError as exc:
            if (
                self._browser is session
                and not getattr(self, "_browser_shared", False)
                and not self._browser_alive(session)
            ):
                self._browser = None
            raise ToolError(str(exc)) from None
        except Exception:
            raise ToolError("Browser operation failed.") from None
        self._check_alive()
        if isinstance(snap, dict) and snap.get("summary"):
            self.last_summary = str(snap.get("summary"))
        return self._browser_result(action, snap, include_image)

    def _is_mutating_tool(self, tool: str, args: Any) -> bool:
        name = str(tool or "").strip()
        if name in _SPECULATIVE_ALLOWED:
            return False
        if name == "desktop_browser":
            action = str(args.get("action") or "").strip().lower() if isinstance(args, dict) else ""
            return action not in _BROWSER_READ_ONLY
        return True

    def _takeover_monitor(self):
        for owner in (getattr(self, "engine", None), getattr(self, "executor", None)):
            if owner is None:
                continue
            for attr in ("_active_monitor", "monitor"):
                try:
                    obj = getattr(owner, attr, None)
                except Exception:
                    obj = None
                if obj is not None:
                    return obj
        return None

    def _takeover_state(self) -> dict[str, Any]:
        """Read-only snapshot of physical user input / interrupt state."""
        monitor = self._takeover_monitor()
        events = 0
        last: Any = None
        if monitor is not None:
            try:
                value = getattr(monitor, "user_events", None)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    events = int(value)
            except Exception:
                pass
            try:
                last = getattr(monitor, "last_user_input", None)
            except Exception:
                last = None
        else:
            fn = getattr(getattr(self, "executor", None), "user_event_count", None)
            if callable(fn):
                try:
                    value = fn()
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        events = int(value)
                except Exception:
                    pass
        brain = getattr(self.engine, "_active_brain", None)
        brain_takeovers = 0
        interrupted = False
        if brain is not None:
            try:
                value = getattr(brain, "takeovers", 0)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    brain_takeovers = int(value)
            except Exception:
                pass
            try:
                flag = getattr(brain, "interrupted", None)
                interrupted = bool(flag.is_set()) if hasattr(flag, "is_set") else bool(flag)
            except Exception:
                interrupted = False
        return {
            "events": events,
            "last": last,
            "brain": brain_takeovers,
            "interrupted": interrupted,
        }

    def _takeover_reason(self, mark: dict[str, Any]) -> str | None:
        now = self._takeover_state()
        if now["interrupted"] and not mark.get("interrupted"):
            return "user took over (interrupt set)"
        if now["brain"] > mark.get("brain", 0):
            return "user took over (physical input detected since the sequence started)"
        if now["events"] > mark.get("events", 0):
            return "user took over (physical input detected since the sequence started)"
        last_now, last_mark = now["last"], mark.get("last")
        if last_now is not None and last_now != last_mark:
            if last_mark is None:
                return "user took over (physical input detected since the sequence started)"
            try:
                if float(last_now) > float(last_mark):
                    return "user took over (physical input detected since the sequence started)"
            except (TypeError, ValueError):
                pass
        return None

    def _foreground_state(self) -> dict[str, Any]:
        info = self._foreground_info_safe()
        try:
            pid = info.get("pid")
        except Exception:
            pid = None
        if pid is None:
            try:
                pid = _foreground_pid_safe()
            except Exception:
                pid = 0
        own = bool(info.get("own") or info.get("is_own") or info.get("own_window"))
        if not own:
            try:
                own = int(pid or 0) == os.getpid()
            except (TypeError, ValueError):
                own = False
        sig = (
            str(info.get("app") or "").strip().casefold(),
            " ".join(str(info.get("title") or "").split()).casefold(),
        )
        return {
            "info": info,
            "own": own,
            "kind": _foreground_dialog_kind(info),
            "sig": sig,
        }

    def _foreground_halt_reason(
        self, state: dict[str, Any], expected: dict[str, Any] | None
    ) -> str | None:
        if state.get("own"):
            return "unexpected dialog: AirDrive's own window has focus"
        kind = state.get("kind")
        if not kind:
            return None
        category, label = kind
        if category == "security":
            return (
                f"unexpected dialog: permission/UAC/security dialog ({label}); "
                "never approve security dialogs"
            )
        if expected is None or state.get("sig") != expected.get("sig"):
            return f"unexpected dialog: Open/Save dialog ({label}) appeared"
        return None

    async def desktop_sequence(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_steps = args.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ToolError("steps must be a non-empty list of {tool, args} objects.")
        if len(raw_steps) > 20:
            raise ToolError("desktop_sequence takes at most 20 steps.")
        stop_on_error = args.get("stop_on_error", True)
        if not isinstance(stop_on_error, bool):
            stop_on_error = True
        plan: list[tuple[str, dict[str, Any]]] = []
        for i, step in enumerate(raw_steps, 1):
            if not isinstance(step, dict):
                raise ToolError(f"step {i} must be an object with tool and args.")
            tool = str(step.get("tool") or "").strip()
            if not tool:
                raise ToolError(f"step {i} is missing tool.")
            if tool == "desktop_sequence":
                raise ToolError(f"step {i}: nested desktop_sequence is not allowed.")
            if tool not in self._dispatch:
                raise ToolError(f"step {i}: Unknown tool: {tool}")
            raw_args = step.get("args")
            if raw_args is not None and not isinstance(raw_args, dict):
                raise ToolError(f"step {i} ({tool}): args must be an object.")
            extras = {
                key: value
                for key, value in step.items()
                if key not in ("tool", "args")
            }
            step_args: dict[str, Any] = (
                copy.deepcopy(raw_args) if isinstance(raw_args, dict) else {}
            )
            for key, value in extras.items():
                if key in step_args:
                    raise ToolError(
                        f"step {i} ({tool}): argument {key!r} is provided both in 'args' and "
                        "as a flattened step field; keep it in only one place."
                    )
                step_args[key] = copy.deepcopy(value)
            try:
                _validate_step_refs(step_args, step_index=i)
            except ToolError as exc:
                raise ToolError(f"step {i} ({tool}): {exc}") from None
            plan.append((tool, step_args))

        if self.speculative:
            blocked = [
                tool for tool, step_args in plan if not self._speculative_allows(tool, step_args)
            ]
            if blocked:
                raise ToolError(
                    f"Speculative run cannot run desktop_sequence: step {blocked[0]!r} has side effects; "
                    "wait for the final request."
                )

        records: list[dict[str, Any]] = []
        lines: list[str] = []
        retained: dict[int, dict[str, Any]] = {}
        ok = True
        stopped = False
        denied = False
        halted_reason: str | None = None
        halted_at = 0
        halted_tool = ""
        takeover_mark = self._takeover_state()
        fg_expected: dict[str, Any] | None = self._foreground_state()
        confirm_plan = [
            {"tool": tool, "args": copy.deepcopy(step_args)} for tool, step_args in plan
        ]
        use_seq_confirm = bool(
            self.live
            and self.gate is not None
            and hasattr(self.gate, "confirm")
            and callable(getattr(self.engine, "_confirm_sequence", None))
        )
        original_confirm: Any = None
        confirm_wrapped = False
        if use_seq_confirm:
            original_confirm = getattr(self.gate, "confirm", None)
            decided: dict[str, bool | None] = {"ok": None}

            async def _sequence_confirm(step_cmd, verdict) -> bool:
                nonlocal denied, takeover_mark, fg_expected
                cached = decided["ok"]
                if cached is not None:
                    return cached
                reason = str(getattr(verdict, "reason", "") or "")
                try:
                    outcome = self.engine._confirm_sequence(confirm_plan, step_cmd, reason)
                    if hasattr(outcome, "__await__"):
                        outcome = await outcome
                    granted = bool(outcome)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    granted = False
                decided["ok"] = granted
                if not granted:
                    denied = True
                # The user's physical click on the approval dialog is not a
                # takeover: re-baseline after the confirmation closes.
                try:
                    takeover_mark = self._takeover_state()
                    fg_expected = self._foreground_state()
                except Exception:
                    pass
                return granted

            try:
                setattr(self.gate, "confirm", _sequence_confirm)
                confirm_wrapped = True
            except Exception:
                use_seq_confirm = False
                confirm_wrapped = False

        try:
            for i, (tool, step_args) in enumerate(plan, 1):
                self._check_alive()
                if denied:
                    stopped = True
                    break
                try:
                    resolved_args = _resolve_step_refs(step_args, step_index=i, retained=retained)
                    if not isinstance(resolved_args, dict):
                        raise ToolError(f"step {i} ({tool}): resolved args must be an object.")
                except ToolError as exc:
                    res = {
                        "text": f"Error: {exc}",
                        "details": {"ok": False, "error": str(exc)},
                        "isError": True,
                    }
                else:
                    if self._is_mutating_tool(tool, resolved_args):
                        reason = self._takeover_reason(takeover_mark)
                        if reason is None:
                            try:
                                fg_state = self._foreground_state()
                            except Exception:
                                fg_state = {"own": False, "kind": None, "sig": None}
                            reason = self._foreground_halt_reason(fg_state, fg_expected)
                        if reason:
                            halted_reason = reason
                            halted_at = i
                            halted_tool = tool
                            ok = False
                            stopped = True
                            break
                    res = await self.call(tool, resolved_args, f"seq-{i}")
                retained[i] = {key: val for key, val in res.items() if key != "images"}
                step_ok = not bool(res.get("isError"))
                if step_ok and tool == "desktop_open":
                    try:
                        fg_expected = self._foreground_state()
                    except Exception:
                        pass
                text = str(res.get("text") or "")
                step_details = res.get("details")
                verification = (
                    copy.deepcopy(step_details["verification"])
                    if isinstance(step_details, dict)
                    and isinstance(step_details.get("verification"), dict)
                    else None
                )
                rec: dict[str, Any] = {"index": i, "tool": tool, "ok": step_ok, "text": text}
                is_final = i == len(plan)
                unverified = bool(
                    step_ok
                    and self.live
                    and not self.dry_run
                    and isinstance(verification, dict)
                    and verification.get("status") == "unverified"
                    and verification.get("method") != "dry-run"
                )
                if verification is not None:
                    rec["verification"] = verification
                if not step_ok:
                    err = (res.get("details") or {}).get("error")
                    if err:
                        rec["error"] = str(err)
                elif unverified:
                    hint = str(
                        verification.get("hint")
                        or "action outcome unverified — call desktop_verify or desktop_observe to confirm."
                    )
                    rec["unverified"] = True
                    if stop_on_error and not is_final:
                        # Never continue a sequence into the next mutating step when
                        # the previous action's outcome could not be confirmed.
                        step_ok = False
                        rec["ok"] = False
                        rec["error"] = hint
                    else:
                        # Nothing remains after an unverified final step, so report
                        # it as a warning instead of failing the whole sequence.
                        rec["warning"] = hint
                if res.get("images"):
                    rec["images_omitted"] = len(res.get("images") or [])
                records.append(rec)
                clipped = text if len(text) <= 400 else text[:399] + "…"
                status_label = (
                    "ok (unverified)" if step_ok and rec.get("unverified") else ("ok" if step_ok else "ERROR")
                )
                lines.append(f"{i}. {tool}: {status_label} — {clipped}")
                if not step_ok:
                    ok = False
                    if denied:
                        stopped = True
                        break
                    if stop_on_error:
                        stopped = True
                        break
        finally:
            if confirm_wrapped and self.gate is not None:
                try:
                    setattr(self.gate, "confirm", original_confirm)
                except Exception:
                    pass

        if halted_reason:
            if halted_tool:
                lines.append(f"{halted_at}. {halted_tool}: HALTED — halted: {halted_reason}")
            head = (
                f"Sequence halted at step {halted_at} of {len(plan)}: "
                f"halted: {halted_reason}; remaining steps aborted."
            )
        elif ok:
            head = f"Sequence completed: {len(records)}/{len(plan)} step(s) succeeded."
        elif stopped and denied:
            last = records[-1]["index"] if records else 0
            head = (
                f"Sequence stopped at step {last} of {len(plan)}: "
                "confirmation declined; remaining steps aborted."
            )
        elif stopped:
            last_rec = records[-1] if records else {}
            why = "outcome unverified" if last_rec.get("unverified") else "failed"
            head = (
                f"Sequence stopped at step {last_rec.get('index', 0)} of {len(plan)}: "
                f"{last_rec.get('tool', 'step')} {why}."
            )
        else:
            failed = sum(1 for r in records if not r["ok"])
            head = f"Sequence finished with {failed} failed step(s) out of {len(plan)}."
        details_seq: dict[str, Any] = {
            "ok": ok,
            "stopped": stopped,
            "stop_on_error": stop_on_error,
            "steps": records,
        }
        if halted_reason:
            details_seq["halted"] = True
            details_seq["halt_reason"] = halted_reason
            details_seq["halted_at_step"] = halted_at
            if halted_tool:
                details_seq["halted_tool"] = halted_tool
        result: dict[str, Any] = {
            "text": head + "\n" + "\n".join(lines),
            "details": details_seq,
            "isError": not ok,
        }
        password_refused = any(
            "password/secure field" in str(rec.get("text") or "").lower()
            for rec in records
        )
        if self.live and records and not halted_reason and not password_refused:
            include_image = args.get("include_image", True)
            if not isinstance(include_image, bool):
                include_image = True
            if include_image:
                try:
                    fresh = await self._fresh_frame()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    fresh = None
                if fresh is not None:
                    secure_rows: list[dict[str, Any]] = []
                    try:
                        win = self._foreground_info_safe()
                        secure_rows = await self._secure_rows_for_screenshot(
                            fresh, win=win
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        secure_rows = []
                    self._attach_frame_image(result, fresh, secure_rows or None)
        return result

    # ---------------- skills / memory ----------------
    @staticmethod
    def _format_memory_snapshot(snapshot: Any) -> str:
        lines: list[str] = []
        pinned = list(getattr(snapshot, "pinned", []) or [])
        entries = list(getattr(snapshot, "entries", []) or [])
        if pinned:
            lines.append("Pinned anchors:")
            for i, item in enumerate(pinned):
                lines.append(f"  [{i}] {item}")
        if entries:
            lines.append("Memory entries:")
            for i, item in enumerate(entries):
                lines.append(f"  [{i}] {item}")
        if not lines:
            lines.append("Memory is empty.")
        lines.append(f"Revision: {int(getattr(snapshot, 'revision', 0) or 0)}")
        return "\n".join(lines)

    async def desktop_skill(self, args: dict[str, Any]) -> dict[str, Any]:
        from . import skills as skills_mod

        name = str(args.get("name") or "").strip()
        try:
            if not name:
                listing = skills_mod.list_skills()
                lines = [f"- {item['name']}: {item['description']}" for item in listing]
                text = (
                    "Available skills (load one with desktop_skill(name=...)):\n" + "\n".join(lines)
                    if lines
                    else "No skills are installed."
                )
                return {
                    "text": text,
                    "details": {"ok": True, "skills": [item["name"] for item in listing]},
                    "isError": False,
                }
            body = skills_mod.load_skill(name)
        except Exception as exc:
            raise ToolError(f"Could not load skill: {exc}") from None
        if body is None:
            raise ToolError(f"Unknown skill {name!r}. Call desktop_skill with no name to list installed skills.")
        return {
            "text": f"Skill {name}:\n\n{body}",
            "details": {"ok": True, "name": name, "chars": len(body)},
            "isError": False,
        }

    async def desktop_memory(self, args: dict[str, Any]) -> dict[str, Any]:
        from . import user_memory as memory_mod

        action = str(args.get("action") or "list").strip().lower()
        if action not in ("list", "add", "forget"):
            raise ToolError("action must be list, add or forget.")
        if self.guide and action != "list":
            raise ToolError("Guide mode can only list memory; it never changes it.")
        if action == "list":
            try:
                snapshot = memory_mod.load_memory()
            except memory_mod.UserMemoryError as exc:
                raise ToolError(str(exc)) from None
            return {
                "text": self._format_memory_snapshot(snapshot),
                "details": {"ok": True, **snapshot.as_dict()},
                "isError": False,
            }
        pinned = bool(args.get("pinned"))
        if self.dry_run or not self.live:
            summary = (
                "Would add a pinned anchor" if action == "add" and pinned
                else "Would add a memory entry" if action == "add"
                else "Would forget a memory entry"
            )
            return {
                "text": self._dry_text(summary + "."),
                "details": {"ok": True, "dry_run": True, "action": action, "pinned": pinned},
                "isError": False,
            }
        try:
            if action == "add":
                text_value = str(args.get("text") or "").strip()
                if not text_value:
                    raise ToolError("text is required for action 'add'.")
                if len(text_value) > 500:
                    raise ToolError("memory text is too long (max 500 characters per entry).")
                snapshot = memory_mod.add_memory(text_value, pinned=pinned)
                summary = "Added pinned anchor" if pinned else "Added memory entry"
            else:
                if "target" not in args or args.get("target") is None:
                    raise ToolError("target (index or text) is required for action 'forget'.")
                target = args.get("target")
                if isinstance(target, bool) or not isinstance(target, (int, str)):
                    raise ToolError("target must be an entry index or text.")
                if isinstance(target, str) and len(target) > 500:
                    raise ToolError("target text is too long.")
                snapshot = memory_mod.forget_memory(target, pinned=pinned)
                summary = "Forgot memory entry"
        except memory_mod.UserMemoryError as exc:
            raise ToolError(str(exc)) from None
        self.mutated = True
        return {
            "text": f"{summary}. {self._format_memory_snapshot(snapshot)}",
            "details": {"ok": True, **snapshot.as_dict()},
            "isError": False,
        }
