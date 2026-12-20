"""Local real-time controller runtime for AirDrive's ``desktop_controller`` tool.

The planner writes a small Python controller (``def run(api): ...``) for fast,
repetitive or real-time desktop interaction. AirDrive runs it in a subprocess
at capture speed, so cloud-model turn latency stays out of the per-action loop.

No game/app-specific behavior lives here. A controller can only:
  * observe the live screen via ``api.grab()`` (RGB numpy array, same pixel
    space as ``desktop_observe``), and
  * send ordinary keyboard/mouse input via ``api.press/click/drag/scroll/...``.

Source is AST-checked and runs with a restricted builtin/import set: no files,
OS, network, window handles or app/game internals. It is therefore a general
"eyes + hands" loop, not a cheat path.
"""
from __future__ import annotations

import argparse
import ast
import builtins
import json
import math
import os
import subprocess
import symtable
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from .core.act.self_window import point_is_own_window

MAX_CODE_BYTES = 80_000
MAX_CODE_LINES = 1_500
MAX_AST_NODES = 30_000
MAX_LOGS = 250
MAX_LOG_CHARS = 2_000
MAX_TYPED_CHARS = 1_000
MAX_HOLD_MS = 2_000
MAX_DRAG_MS = 5_000
DEFAULT_HOLD_MS = 30
# A long controller call that has already sent input and then goes this long
# without any new input is almost always stuck on an unrecognized screen
# (start/menu/game-over prompt) or a broken detection loop. Stop it early so
# the planner gets the final frame + diagnostics instead of waiting out 90s.
NO_INPUT_STALL_SECONDS = 30.0

ALLOWED_IMPORTS = frozenset(
    {
        "__future__",
        "collections",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "numpy",
        "PIL",
        "PIL.Image",
        "PIL.ImageChops",
        "PIL.ImageDraw",
        "PIL.ImageFilter",
        "PIL.ImageOps",
        "PIL.ImageStat",
        "random",
        "statistics",
        "time",
        "typing",
    }
)
BLOCKED_NAMES = frozenset(
    {
        "__builtins__",
        "__import__",
        "breakpoint",
        "compile",
        "ctypes",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "help",
        "input",
        "locals",
        "memoryview",
        "object",
        "open",
        "os",
        "pathlib",
        "property",
        "setattr",
        "shutil",
        "socket",
        "subprocess",
        "super",
        "sys",
        "tempfile",
        "threading",
        "type",
        "vars",
    }
)
BLOCKED_ATTRS = frozenset(
    {
        "chmod",
        "chown",
        "connect",
        "ctypes",
        "eval",
        "exec",
        "fromfile",
        "load",
        "open",
        "popen",
        "read_text",
        "remove",
        "rename",
        "replace",
        "rmdir",
        "save",
        "sendall",
        "socket",
        "spawn",
        "system",
        "tofile",
        "unlink",
        "urlopen",
        "write_text",
    }
)


class ControllerValidationError(ValueError):
    """The submitted controller source is invalid or uses a blocked feature."""


class ControllerStopped(RuntimeError):
    """User stop, kill switch or controller time limit was reached."""


class ControllerFinished(RuntimeError):
    """The controller called ``api.finish(...)``."""


def _module_bound_names(tree: ast.AST) -> tuple[set[str], bool]:
    """Names bound at module scope; also report a star import (conservative)."""
    names: set[str] = set()
    has_star = False

    def scan(node: ast.AST) -> None:
        nonlocal has_star
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            # Decorators/defaults can reference names but cannot bind module
            # names; skip function/class bodies (their locals are not globals).
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".", 1)[0])
            return
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    has_star = True
                else:
                    names.add(alias.asname or alias.name)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
            return
        if isinstance(node, ast.ExceptHandler) and node.name:
            names.add(str(node.name))
        for child in ast.iter_child_nodes(node):
            scan(child)

    scan(tree)
    return names, has_star


def _undefined_global_names(code: str, tree: ast.AST) -> dict[str, int]:
    """Find referenced global names with no module binding or allowed builtin.

    This catches common controller-authoring mistakes (forgetting
    ``import numpy as np``, a stray helper reference) immediately, before a
    subprocess is spawned and screen capture warms up.
    """
    bound, has_star = _module_bound_names(tree)
    if has_star:
        return {}
    allowed_builtins = set(_safe_builtins(lambda *a, **k: None).keys())
    allowed = bound | allowed_builtins
    try:
        table = symtable.symtable(code, "<controller>", "exec")
    except (SyntaxError, ValueError):
        return {}
    missing: set[str] = set()

    def visit(tbl) -> None:
        for sym in tbl.get_symbols():
            name = sym.get_name()
            if (
                sym.is_referenced()
                and sym.is_global()
                and not sym.is_assigned()
                and not sym.is_imported()
                and name not in allowed
            ):
                missing.add(name)
        for child in tbl.get_children():
            visit(child)

    visit(table)
    if not missing:
        return {}
    lines: dict[str, int] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in missing
            and node.id not in lines
        ):
            lines[node.id] = int(getattr(node, "lineno", 0) or 0)
    return lines


def validate_controller_code(code: Any) -> str:
    """Validate source with a strict AST allowlist; return it unchanged."""
    if not isinstance(code, str):
        raise ControllerValidationError("code must be a string")
    if not code.strip():
        raise ControllerValidationError("code is empty; define def run(api): ...")
    encoded = code.encode("utf-8", "replace")
    if len(encoded) > MAX_CODE_BYTES:
        raise ControllerValidationError(f"code is too large ({len(encoded)} bytes; max {MAX_CODE_BYTES})")
    if code.count("\n") + 1 > MAX_CODE_LINES:
        raise ControllerValidationError(f"code has too many lines (max {MAX_CODE_LINES})")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ControllerValidationError(f"SyntaxError at line {exc.lineno}: {exc.msg}") from None
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise ControllerValidationError(f"code is too complex ({len(nodes)} AST nodes; max {MAX_AST_NODES})")

    for node in nodes:
        line = getattr(node, "lineno", 0)
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if alias.name not in ALLOWED_IMPORTS and root not in ALLOWED_IMPORTS:
                    raise ControllerValidationError(
                        f"line {line}: import {alias.name!r} is not allowed; only screen/input + math/imaging imports are available"
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise ControllerValidationError(f"line {line}: relative imports are not allowed")
            mod = str(node.module or "")
            root = mod.split(".", 1)[0]
            if mod not in ALLOWED_IMPORTS and root not in ALLOWED_IMPORTS:
                raise ControllerValidationError(
                    f"line {line}: import from {mod!r} is not allowed; only screen/input + math/imaging imports are available"
                )
        elif isinstance(node, ast.AsyncFunctionDef):
            raise ControllerValidationError(
                f"line {line}: async functions are not supported; define a synchronous def run(api):"
            )
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if str(node.name).startswith("__"):
                raise ControllerValidationError(f"line {line}: dunder name {node.name!r} is not allowed")
        elif isinstance(node, ast.Attribute):
            attr = str(node.attr)
            if attr.startswith("__") or attr in BLOCKED_ATTRS:
                raise ControllerValidationError(f"line {line}: attribute {attr!r} is not allowed")
        elif isinstance(node, ast.Name):
            name = str(node.id)
            if name.startswith("__") or name in BLOCKED_NAMES:
                raise ControllerValidationError(f"line {line}: name {name!r} is not allowed")
    try:
        compile(tree, "<controller>", "exec")
    except SyntaxError as exc:
        raise ControllerValidationError(
            f"SyntaxError at line {exc.lineno or 0}: {exc.msg}"
        ) from None
    except ValueError as exc:
        raise ControllerValidationError(f"invalid controller code: {exc}") from None
    missing = _undefined_global_names(code, tree)
    if missing:
        names = sorted(missing)
        first = names[0]
        line = missing.get(first, 0)
        label = "name" if len(names) == 1 else "names"
        listed = ", ".join(repr(name) for name in names[:4])
        raise ControllerValidationError(
            f"NameError at line {line}: undefined {label} {listed}. "
            "Import the module (for example `import numpy as np`) or define the helper before use."
        )
    return code


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    root = str(name or "").split(".", 1)[0]
    if level != 0 or (name not in ALLOWED_IMPORTS and root not in ALLOWED_IMPORTS):
        raise ImportError(f"import {name!r} is not allowed in an AirDrive controller")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _safe_builtins(print_fn) -> dict[str, Any]:
    allowed = (
        "ArithmeticError",
        "AssertionError",
        "Exception",
        "IndexError",
        "KeyError",
        "MemoryError",
        "OverflowError",
        "RuntimeError",
        "StopIteration",
        "TypeError",
        "ValueError",
        "ZeroDivisionError",
        "abs",
        "all",
        "any",
        "bool",
        "bytes",
        "callable",
        "chr",
        "dict",
        "divmod",
        "enumerate",
        "filter",
        "float",
        "format",
        "frozenset",
        "hash",
        "hex",
        "int",
        "isinstance",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "oct",
        "ord",
        "pow",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
    )
    out: dict[str, Any] = {name: getattr(builtins, name) for name in allowed}
    out.update(
        {
            "__build_class__": builtins.__build_class__,
            "__import__": _safe_import,
            "print": print_fn,
            "True": True,
            "False": False,
            "None": None,
        }
    )
    return out


def _foreground_pid() -> int:
    """Foreground window PID (0 when unavailable), matching the app's guard."""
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
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)
    except Exception:
        return 0


def _display_geometry(config: dict[str, Any]):
    from .core.types import DisplayGeometry

    raw = config.get("display") or {}
    return DisplayGeometry(
        display_id=int(raw.get("display_id", 1) or 1),
        x=float(raw.get("x", 0.0) or 0.0),
        y=float(raw.get("y", 0.0) or 0.0),
        width_pt=float(raw.get("width_pt", 0.0) or 0.0),
        height_pt=float(raw.get("height_pt", 0.0) or 0.0),
        scale=float(raw.get("scale", 1.0) or 1.0),
        is_main=bool(raw.get("is_main", True)),
    )


class ControllerAPI:
    """The complete surface exposed to planner-authored controller scripts."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        backend: Any = None,
        capture: Any = None,
        clock=time.monotonic,
    ) -> None:
        self.frame_width = int(config.get("frame_width", 1280) or 1280)
        self.frame_height = int(config.get("frame_height", 720) or 720)
        self.seconds = float(config.get("seconds", 20.0) or 20.0)
        self._display = _display_geometry(config)
        stop_raw = config.get("stop_file") or ""
        self._stop_file = Path(str(stop_raw)) if stop_raw else None
        self._clock = clock
        self._start = float(clock())
        try:
            self._owner_pid = int(config.get("owner_pid") or 0)
        except (TypeError, ValueError):
            self._owner_pid = 0
        self._backend = backend
        self._capture = capture
        self._capture_created_here = False
        self.logs: list[str] = []
        self.result: str = ""
        self.finished_message: str = ""
        self._inputs_sent = 0
        self._last_input_at = self._start
        self.counts: dict[str, int] = {
            "frames": 0,
            "keys": 0,
            "mouse": 0,
            "typed_chars": 0,
            "scrolls": 0,
        }

    # -------------------------------------------------------------- lifecycle
    def _mark_input(self) -> None:
        self._inputs_sent += 1
        self._last_input_at = float(self._clock())

    def check_stop(self) -> None:
        if self._stop_file is not None:
            try:
                if self._stop_file.exists():
                    raise ControllerStopped("stopped by user")
            except OSError:
                pass
        now = float(self._clock())
        elapsed = now - self._start
        if self.seconds > 0 and elapsed >= self.seconds:
            raise ControllerStopped(f"controller time limit ({self.seconds:g}s) reached")
        if (
            self._inputs_sent > 0
            and self.seconds > NO_INPUT_STALL_SECONDS
            and elapsed >= NO_INPUT_STALL_SECONDS
            and (now - self._last_input_at) >= NO_INPUT_STALL_SECONDS
        ):
            idle = now - self._last_input_at
            raise ControllerStopped(
                f"controller stalled: no keyboard/mouse input for {idle:.0f}s after "
                f"{self._inputs_sent} earlier input action(s). The app/game may not be active "
                "(start/menu/game-over prompt?) or the controller got stuck on an unchanged "
                "screen. Handle that state or exit early with api.finish(...) instead of looping."
            )

    @property
    def stop_requested(self) -> bool:
        if self._stop_file is not None:
            try:
                if self._stop_file.exists():
                    return True
            except OSError:
                pass
        return self.seconds > 0 and (float(self._clock()) - self._start) >= self.seconds

    @property
    def elapsed_s(self) -> float:
        return max(0.0, float(self._clock()) - self._start)

    def _check_keyboard_focus(self) -> None:
        if self._owner_pid and _foreground_pid() == self._owner_pid:
            raise RuntimeError(
                "AirDrive's own window has keyboard focus; skipped controller keyboard input "
                "so it does not type into itself. Focus the target app and retry."
            )

    def _check_not_own_window(self, gx: float, gy: float, action: str = "input") -> None:
        if self._owner_pid and point_is_own_window(gx, gy, self._owner_pid):
            raise RuntimeError(
                f"Refused {action} at screen ({gx:.0f},{gy:.0f}): that point is over "
                "AirDrive's own window/controls. Pick the target app instead; never press "
                "AirDrive's Stop/menu buttons."
            )

    def _get_backend(self):
        if self._backend is None:
            from .core.act.backend import make_input_backend

            self._backend = make_input_backend(live=True)
        return self._backend

    def _get_capture(self):
        if self._capture is None:
            from .core.capture.backends import make_backend

            self._capture = make_backend("auto")
            self._capture_created_here = True
        return self._capture

    def close(self) -> None:
        cap = self._capture
        if cap is not None and self._capture_created_here:
            try:
                cap.close()
            except Exception:
                pass
            self._capture = None

    # --------------------------------------------------------------- controls
    def _to_global(self, x: Any, y: Any) -> tuple[float, float]:
        from .core.act.mapping import frame_to_screen

        point = frame_to_screen(
            float(x),
            float(y),
            self._display,
            float(self.frame_width),
            float(self.frame_height),
        )
        if point is None:
            raise ValueError(
                f"coordinates ({x!r}, {y!r}) are outside the controller frame "
                f"({self.frame_width}x{self.frame_height}) or display geometry is invalid"
            )
        return point

    def _keys_for_press(self, key: Any) -> str:
        from .core.act.keys import parse_combo

        raw = str(key or "").strip().lower()
        if not raw:
            raise ValueError("key is empty")
        keys = parse_combo(raw)
        if not keys:
            raise ValueError(f"unknown key {key!r}")
        if len(keys) == 1:
            return keys[0]
        if len(keys) == 2 and keys[0] == "shift":
            return "+".join(keys)
        raise ValueError("only a single key or shift+key is allowed in controller scripts")

    def press(self, key: str, hold_ms: float = DEFAULT_HOLD_MS) -> None:
        """Press a key (or shift+key) for hold_ms milliseconds."""
        self.check_stop()
        from .core.act.events import HeldState, plan_events
        from .core.commands import Command

        combo = self._keys_for_press(key)
        try:
            hold = float(hold_ms)
        except (TypeError, ValueError):
            raise ValueError("hold_ms must be a number") from None
        if not math.isfinite(hold) or hold < 0 or hold > MAX_HOLD_MS:
            raise ValueError(f"hold_ms must be between 0 and {MAX_HOLD_MS}")
        self._check_keyboard_focus()
        held = HeldState()
        events = plan_events(Command("press", {"keys": combo.split("+")}, f"press {combo}"), None, held)
        downs = [ev for ev in events if ev.kind == "key_down"]
        ups = [ev for ev in events if ev.kind == "key_up"]
        backend = self._get_backend()
        posted_any = False
        try:
            for ev in downs:
                backend.post(ev)
                posted_any = True
            if hold > 0:
                self.sleep(hold)
        finally:
            if posted_any:
                for ev in ups:
                    try:
                        backend.post(ev)
                    except Exception:
                        pass
        self.counts["keys"] += 1
        self._mark_input()

    def sleep(self, ms: float) -> None:
        """Sleep up to 5000 ms while remaining responsive to stop requests."""
        try:
            value = float(ms)
        except (TypeError, ValueError):
            raise ValueError("ms must be a number") from None
        if not math.isfinite(value) or value < 0 or value > 5_000:
            raise ValueError("ms must be between 0 and 5000")
        deadline = time.monotonic() + value / 1000.0
        while True:
            self.check_stop()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(remaining, 0.05))

    def move(self, x: float, y: float) -> None:
        self.check_stop()
        from .core.act.events import OSEvent

        gx, gy = self._to_global(x, y)
        self._check_not_own_window(gx, gy, "mouse move")
        self._get_backend().post(OSEvent("mouse_move", x=gx, y=gy))
        self.counts["mouse"] += 1
        self._mark_input()

    def click(
        self,
        x: float,
        y: float,
        button: str = "left",
        count: int = 1,
    ) -> None:
        self.check_stop()
        from .core.act.events import OSEvent

        btn = str(button or "left").strip().lower()
        if btn not in ("left", "right", "middle"):
            raise ValueError("button must be left, right or middle")
        try:
            n = int(count)
        except (TypeError, ValueError):
            raise ValueError("count must be 1..3") from None
        if n < 1 or n > 3:
            raise ValueError("count must be 1..3")
        gx, gy = self._to_global(x, y)
        self._check_not_own_window(gx, gy, "click")
        backend = self._get_backend()
        for k in range(n):
            self.check_stop()
            backend.post(OSEvent("mouse_down", x=gx, y=gy, button=btn))
            backend.post(OSEvent("mouse_up", x=gx, y=gy, button=btn))
            self.counts["mouse"] += 1
            self._mark_input()
            if k + 1 < n:
                self.sleep(40)

    def drag(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration_ms: float = 150,
        button: str = "left",
    ) -> None:
        self.check_stop()
        from .core.act.events import OSEvent

        btn = str(button or "left").strip().lower()
        if btn not in ("left", "right", "middle"):
            raise ValueError("button must be left, right or middle")
        try:
            duration = float(duration_ms)
        except (TypeError, ValueError):
            raise ValueError("duration_ms must be a number") from None
        if not math.isfinite(duration) or duration < 0 or duration > MAX_DRAG_MS:
            raise ValueError(f"duration_ms must be between 0 and {MAX_DRAG_MS}")
        sx, sy = self._to_global(x1, y1)
        ex, ey = self._to_global(x2, y2)
        self._check_not_own_window(sx, sy, "drag start")
        self._check_not_own_window(ex, ey, "drag end")
        backend = self._get_backend()
        backend.post(OSEvent("mouse_move", x=sx, y=sy))
        backend.post(OSEvent("mouse_down", x=sx, y=sy, button=btn))
        try:
            steps = max(1, min(80, int(round(max(40.0, duration) / 16.0))))
            step_s = (duration / 1000.0) / steps
            for i in range(1, steps + 1):
                self.check_stop()
                if step_s > 0:
                    time.sleep(step_s)
                t = i / steps
                backend.post(
                    OSEvent(
                        "mouse_drag",
                        x=sx + (ex - sx) * t,
                        y=sy + (ey - sy) * t,
                        button=btn,
                    )
                )
        finally:
            try:
                backend.post(OSEvent("mouse_up", x=ex, y=ey, button=btn))
            except Exception:
                pass
        self.counts["mouse"] += 1
        self._mark_input()

    def scroll(
        self,
        x: float,
        y: float,
        dy_lines: float = 0,
        dx_lines: float = 0,
    ) -> None:
        """Scroll at (x, y). Positive dy_lines scrolls down, positive dx_lines right."""
        self.check_stop()
        from .core.act.events import OSEvent

        gx, gy = self._to_global(x, y)
        self._check_not_own_window(gx, gy, "scroll")
        try:
            dy = float(dy_lines)
            dx = float(dx_lines)
        except (TypeError, ValueError):
            raise ValueError("scroll deltas must be numbers") from None
        if not (math.isfinite(dy) and math.isfinite(dx)):
            raise ValueError("scroll deltas must be finite")
        # OSEvent scroll uses CGEvent-style line units: negative dy = down,
        # negative dx = right.
        self._get_backend().post(
            OSEvent(
                "scroll",
                x=gx,
                y=gy,
                dx=-int(round(dx)),
                dy=-int(round(dy)),
            )
        )
        self.counts["scrolls"] += 1
        self._mark_input()

    def type_text(self, text: str) -> None:
        """Type literal text via Unicode keyboard input."""
        self.check_stop()
        from .core.act.events import OSEvent

        if not isinstance(text, str):
            raise ValueError("text must be a string")
        value = text.replace("\r\n", "\n").replace("\r", "\n")
        if len(value) > MAX_TYPED_CHARS:
            raise ValueError(f"text is too long ({len(value)} characters; max {MAX_TYPED_CHARS} per call)")
        self._check_keyboard_focus()
        backend = self._get_backend()
        for i in range(0, len(value), 20):
            self.check_stop()
            backend.post(OSEvent("unicode", text=value[i : i + 20]))
        self.counts["typed_chars"] += len(value)
        if value:
            self._mark_input()

    # ------------------------------------------------------------- perception
    def grab(self):
        """Return the current screen as an RGB numpy array (frame_height, frame_width, 3)."""
        self.check_stop()
        import numpy as np
        from PIL import Image

        cap = self._get_capture()
        img = cap.grab_fresh(self._display, max_edge=max(self.frame_width, self.frame_height))
        if img is None:
            raise RuntimeError("screen capture returned no frame")
        if getattr(img, "mode", "") != "RGB":
            img = img.convert("RGB")
        if img.size != (self.frame_width, self.frame_height):
            img = img.resize((self.frame_width, self.frame_height), Image.Resampling.BILINEAR)
        self.counts["frames"] += 1
        return np.array(img, dtype=np.uint8, copy=True)

    # --------------------------------------------------------------- reporting
    def log(self, *args: Any) -> None:
        text = " ".join(str(a) for a in args)
        if len(text) > MAX_LOG_CHARS:
            text = text[: MAX_LOG_CHARS - 1] + "…"
        self.logs.append(text)
        if len(self.logs) > MAX_LOGS:
            del self.logs[: MAX_LOGS // 2]
        try:
            print(text, flush=True)
        except Exception:
            pass

    def finish(self, message: str = "") -> None:
        self.finished_message = str(message or "")[:2_000]
        raise ControllerFinished(self.finished_message)

    def read_screen(self):
        """Alias for grab() for readability in controller code."""
        return self.grab()


def _controller_env() -> dict[str, str]:
    """Minimal child environment with no API keys or provider secrets."""
    keep = (
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "PATH",
        "PATHEXT",
        "COMSPEC",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "ALLUSERSPROFILE",
        "PUBLIC",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "COMMONPROGRAMFILES",
        "COMMONPROGRAMFILES(X86)",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "OS",
        "USERNAME",
        "USERDOMAIN",
        "COMPUTERNAME",
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "TMPDIR",
        "TZ",
        "LANG",
        "LANGUAGE",
        "XDG_RUNTIME_DIR",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
    )
    env = {k: os.environ[k] for k in keep if k in os.environ}
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = repo_root + (os.pathsep + existing if existing else "")
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _read_result(result_path: Path) -> dict[str, Any]:
    try:
        data = json.loads(result_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _hidden_process_options() -> dict[str, Any]:
    """Keep controller subprocesses completely windowless on Windows.

    ``python.exe`` is used so redirected stdin/stdout pipes are reliable in
    pythonw-launched AirDrive builds. Without CREATE_NO_WINDOW each call opens
    a visible console, steals focus from the target app and covers the screen
    (the controller's own ``api.grab()`` then sees the console instead of the
    game/app). CREATE_NO_WINDOW prevents any console from being attached; the
    SW_HIDE startup hint covers wrappers that ignore it.
    """
    if sys.platform != "win32":
        return {}
    opts: dict[str, Any] = {
        "creationflags": int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)),
    }
    try:
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= int(getattr(subprocess, "STARTF_USESHOWWINDOW", 1))
        startup.wShowWindow = int(getattr(subprocess, "SW_HIDE", 0))
        opts["startupinfo"] = startup
    except Exception:
        pass
    return opts


def _python_exe() -> str:
    exe = sys.executable
    try:
        path = Path(exe)
        if path.name.lower() == "pythonw.exe":
            alt = path.with_name("python.exe")
            if alt.is_file():
                return str(alt)
    except Exception:
        pass
    return exe


async def run_controller_subprocess(
    code: str,
    config: dict[str, Any],
    *,
    timeout_s: float | None = None,
    script_path: Path | None = None,
    result_path: Path | None = None,
    stop_file: Path | None = None,
) -> dict[str, Any]:
    """Run validated controller source in an isolated subprocess.

    Returns a result dict with ok/status/error/result/logs/counts/stdout/
    stderr/exit_code/duration_ms/timed_out. On task cancellation the child is
    asked to stop and then killed if it does not exit promptly.
    """
    import asyncio
    import shutil
    import tempfile

    validate_controller_code(code)
    work = script_path.parent if script_path is not None else Path(tempfile.mkdtemp(prefix="airdrive-controller-"))
    owns_work = script_path is None
    work.mkdir(parents=True, exist_ok=True)
    script_file = script_path or (work / "controller.py")
    result_file = result_path or (work / "result.json")
    stop_marker = stop_file or (work / "stop")
    config_file = work / "config.json"
    script_file.write_text(code, encoding="utf-8")
    runtime_cfg = dict(config)
    runtime_cfg["stop_file"] = str(stop_marker)
    config_file.write_text(json.dumps(runtime_cfg), encoding="utf-8")
    try:
        stop_marker.unlink()
    except OSError:
        pass

    limit = float(timeout_s if timeout_s is not None else float(config.get("seconds", 20.0)) + 10.0)
    args = [
        _python_exe(),
        "-m",
        "airdrive.script_runner",
        "--script",
        str(script_file),
        "--config",
        str(config_file),
        "--result",
        str(result_file),
    ]
    started = time.monotonic()
    proc = None
    comm_task = None
    out = b""
    err = b""
    timed_out = False
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(Path(__file__).resolve().parent.parent),
            env=_controller_env(),
            **_hidden_process_options(),
        )
        comm_task = asyncio.create_task(proc.communicate())
        try:
            out, err = await asyncio.wait_for(asyncio.shield(comm_task), timeout=limit)
        except asyncio.TimeoutError:
            timed_out = True
            try:
                stop_marker.write_text("timeout", encoding="utf-8")
            except OSError:
                pass
            done, _ = await asyncio.wait({comm_task}, timeout=1.0)
            if done:
                try:
                    out, err = comm_task.result()
                except Exception:
                    out, err = b"", b""
            else:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                except Exception:
                    pass
                try:
                    out, err = await asyncio.wait_for(comm_task, timeout=1.0)
                except Exception:
                    out, err = b"", b""
        except asyncio.CancelledError:
            try:
                stop_marker.write_text("cancelled", encoding="utf-8")
            except OSError:
                pass
            if comm_task is not None:
                done, _ = await asyncio.wait({comm_task}, timeout=0.8)
                if not done:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except Exception:
                pass
            raise
    finally:
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except Exception:
                pass
        if comm_task is not None and not comm_task.done():
            comm_task.cancel()
        duration_ms = round((time.monotonic() - started) * 1000.0, 1)
        data = _read_result(result_file)
        if owns_work:
            try:
                shutil.rmtree(work, ignore_errors=True)
            except Exception:
                pass
    exit_code = getattr(proc, "returncode", None)
    status = str(data.get("status") or "")
    if timed_out:
        status = "timeout"
    elif not status:
        status = "done" if exit_code == 0 else "error"
    ok = bool(data.get("ok")) if data else (exit_code == 0 and not timed_out)
    if timed_out:
        ok = False
    return {
        "ok": ok,
        "status": status,
        "result": str(data.get("result") or ""),
        "error": str(data.get("error") or ""),
        "logs": list(data.get("logs") or []),
        "counts": dict(data.get("counts") or {}),
        "stdout": (out or b"").decode("utf-8", "replace"),
        "stderr": (err or b"").decode("utf-8", "replace"),
        "exit_code": exit_code,
        "duration_ms": float(data.get("duration_ms") or duration_ms),
        "timed_out": timed_out,
    }


def _run_script(
    code: str,
    config: dict[str, Any],
    *,
    script_name: str = "<controller>",
    api: ControllerAPI | None = None,
) -> dict[str, Any]:
    validate_controller_code(code)
    own_api = api is None
    if api is None:
        api = ControllerAPI(config)
    started = time.monotonic()

    def print_fn(*args, sep=" ", end="\n", **_kwargs):
        text = sep.join(str(a) for a in args)
        if end and end != "\n":
            text += str(end)
        try:
            builtins.print(text, end="\n", flush=True)
        except Exception:
            pass
        api.logs.append(text.rstrip("\n"))
        if len(api.logs) > MAX_LOGS:
            del api.logs[: MAX_LOGS // 2]

    safe_builtins = _safe_builtins(print_fn)
    namespace: dict[str, Any] = {"__builtins__": safe_builtins, "__name__": "airdrive_controller"}
    status = "done"
    result_text = ""
    error_text = ""
    ok = False
    try:
        compiled = compile(code, script_name, "exec")
        exec(compiled, namespace, namespace)  # noqa: S102 - AST validated, sandboxed API
        run = namespace.get("run")
        if not callable(run):
            raise ControllerValidationError("controller source must define def run(api):")
        returned = run(api)
        if returned is not None:
            result_text = str(returned)[:2_000]
        ok = True
    except ControllerFinished as exc:
        ok = True
        status = "finished"
        result_text = api.finished_message or str(exc) or result_text
    except ControllerStopped as exc:
        ok = False
        status = "stopped"
        error_text = str(exc)
    except ControllerValidationError as exc:
        ok = False
        status = "error"
        error_text = str(exc)
    except Exception:
        ok = False
        status = "error"
        error_text = traceback.format_exc(limit=12)
    finally:
        elapsed_ms = round((time.monotonic() - started) * 1000.0, 1)
        if own_api:
            api.close()
    return {
        "ok": ok,
        "status": status,
        "result": result_text,
        "error": error_text[:4_000],
        "logs": list(api.logs[-80:]),
        "counts": dict(api.counts),
        "elapsed_ms": elapsed_ms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run an AirDrive local controller")
    parser.add_argument("--script", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--result", required=True)
    ns = parser.parse_args(argv)
    result_file = Path(ns.result)
    payload: dict[str, Any] = {
        "ok": False,
        "status": "error",
        "result": "",
        "error": "",
        "logs": [],
        "counts": {},
        "duration_ms": 0.0,
    }
    try:
        config = json.loads(Path(ns.config).read_text(encoding="utf-8"))
        code = Path(ns.script).read_text(encoding="utf-8")
        if sys.platform == "win32":
            from .core._win32 import ensure_dpi_aware

            ensure_dpi_aware()
        payload = _run_script(code, config, script_name=str(Path(ns.script)))
    except Exception as exc:
        payload["ok"] = False
        payload["status"] = "error"
        payload["error"] = f"{type(exc).__name__}: {exc}"
    try:
        result_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass
    if payload.get("error"):
        try:
            sys.stderr.write(str(payload.get("error")) + "\n")
            sys.stderr.flush()
        except Exception:
            pass
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
