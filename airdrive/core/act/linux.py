"""Live input injection on Linux X11 via XTEST and python-xlib.

Mouse motion, buttons, wheel and key chords use the X server's XTEST
extension. Typed text uses keymap lookups (including Shift) for characters
already present in the active layout and a temporary spare-keycode remap for
everything else, so Unicode text works without an external typing helper.

AirDrive's Linux target is an X11/Xorg session. Native Wayland limits global
input injection, so Linux live mode requires an X11 display.
"""

from __future__ import annotations

import os
import threading
import time

from .events import OSEvent

# Pure key-name table (usable by tests without python-xlib installed).
X11_KEYSYM_NAMES: dict[str, str] = {
    "return": "Return",
    "tab": "Tab",
    "space": "space",
    "delete": "BackSpace",
    "forwarddelete": "Delete",
    "escape": "Escape",
    "home": "Home",
    "end": "End",
    "pageup": "Prior",
    "pagedown": "Next",
    "left": "Left",
    "right": "Right",
    "up": "Up",
    "down": "Down",
    "help": "Help",
    "capslock": "Caps_Lock",
    "cmd": "Super_L",
    "rightcmd": "Super_R",
    "shift": "Shift_L",
    "rightshift": "Shift_R",
    "option": "Alt_L",
    "rightoption": "Alt_R",
    "control": "Control_L",
    "rightcontrol": "Control_R",
    "volumeup": "XF86AudioRaiseVolume",
    "volumedown": "XF86AudioLowerVolume",
    "mute": "XF86AudioMute",
    "f1": "F1",
    "f2": "F2",
    "f3": "F3",
    "f4": "F4",
    "f5": "F5",
    "f6": "F6",
    "f7": "F7",
    "f8": "F8",
    "f9": "F9",
    "f10": "F10",
    "f11": "F11",
    "f12": "F12",
}

_MODIFIER_SHIFT = "shift"
_BUTTONS = {"left": 1, "middle": 2, "right": 3}
_WHEEL_UP, _WHEEL_DOWN, _WHEEL_LEFT, _WHEEL_RIGHT = 4, 5, 6, 7

_LAST_POST = 0.0

# Synthetic input state shared with the X11 input monitor. XTEST events are
# indistinguishable from physical input in the keymap, so the monitor reads
# this state while it polls to ignore only our own edges.
_SYNTH_LOCK = threading.RLock()
_SYNTH_KEYS_DOWN: set[int] = set()
_SYNTH_BUTTONS_DOWN: set[int] = set()
_SYNTH_POINTER: tuple[int, int] | None = None


def synthetic_guard() -> threading.RLock:
    """Lock LinuxBackend holds while posting/syncing synthetic input.

    The monitor holds it around its X11 poll so the keymap/pointer state and
    `synthetic_snapshot()` are one consistent observation.
    """
    return _SYNTH_LOCK


def synthetic_snapshot() -> tuple[frozenset[int], frozenset[int], tuple[int, int] | None]:
    """(held synthetic keycodes, held synthetic buttons, last synthetic pointer)."""
    with _SYNTH_LOCK:
        return frozenset(_SYNTH_KEYS_DOWN), frozenset(_SYNTH_BUTTONS_DOWN), _SYNTH_POINTER


def clear_synthetic_pointer(expected: tuple[int, int] | None = None) -> None:
    """Forget the recorded synthetic pointer target (optionally only if unchanged)."""
    global _SYNTH_POINTER
    with _SYNTH_LOCK:
        if expected is None or _SYNTH_POINTER == expected:
            _SYNTH_POINTER = None


def _add_synthetic_key(code: int) -> None:
    with _SYNTH_LOCK:
        _SYNTH_KEYS_DOWN.add(int(code))


def _remove_synthetic_key(code: int) -> None:
    with _SYNTH_LOCK:
        _SYNTH_KEYS_DOWN.discard(int(code))


def _add_synthetic_button(button: int) -> None:
    with _SYNTH_LOCK:
        _SYNTH_BUTTONS_DOWN.add(int(button))


def _remove_synthetic_button(button: int) -> None:
    with _SYNTH_LOCK:
        _SYNTH_BUTTONS_DOWN.discard(int(button))


def _set_synthetic_pointer(x: int, y: int) -> None:
    global _SYNTH_POINTER
    with _SYNTH_LOCK:
        _SYNTH_POINTER = (int(x), int(y))


def _clear_synthetic_state() -> None:
    global _SYNTH_POINTER
    with _SYNTH_LOCK:
        _SYNTH_KEYS_DOWN.clear()
        _SYNTH_BUTTONS_DOWN.clear()
        _SYNTH_POINTER = None


def x11_keysym_name(key: str) -> str | None:
    """Canonical AirDrive key name -> X11 keysym name, or None if single-char."""
    name = str(key or "").strip().lower()
    if len(name) == 1:
        # Printable ASCII/Latin-1 keysyms use their code point directly.
        return name if 0x20 <= ord(name) <= 0xFF else None
    return X11_KEYSYM_NAMES.get(name)


def last_injection_at() -> float:
    return _LAST_POST


def is_recent_injection(window: float = 0.25) -> bool:
    """True while XTEST events we just posted may still be arriving.

    Used by the Linux hotkey loop to ignore AirDrive's own synthetic input
    (XTEST events are indistinguishable from physical input to X11 state
    polling). The input monitor instead compares against `synthetic_snapshot`.
    """
    return bool(_LAST_POST) and (time.monotonic() - _LAST_POST) < float(window)


class LinuxBackend:
    """XTEST input backend for X11. Only used in live mode."""

    name = "xtest"

    def __init__(self) -> None:
        if not os.environ.get("DISPLAY"):
            raise RuntimeError(
                "Linux live input requires an X11/Xorg session (DISPLAY is not set; "
                "native Wayland is not supported yet)."
            )
        try:
            from Xlib import X, XK, display
            from Xlib.ext import xtest
        except Exception as exc:  # pragma: no cover - dependency installed by installer
            raise RuntimeError("python-xlib is required for Linux input") from exc
        self._X = X
        self._XK = XK
        self._xtest = xtest
        self._display_mod = display
        try:
            self.display = display.Display()
        except Exception as exc:
            raise RuntimeError(f"Could not open X11 display {os.environ.get('DISPLAY')!r}: {exc}") from exc
        self.screen = self.display.screen()
        self.root = self.screen.root
        self._keycodes: dict[str, int] = {}
        self._keysyms: dict[str, int] = {}
        self._mapping_cache: dict[int, tuple[int, ...]] = {}
        self._spare_keycode: int | None = None
        self._spare_original: tuple[int, ...] | None = None
        self._shift_keycode: int | None = None
        self._keymap_at = time.monotonic()
        self._closed = False

    # -- helpers -----------------------------------------------------------
    def _touch(self) -> None:
        global _LAST_POST
        with _SYNTH_LOCK:
            _LAST_POST = time.monotonic()

    # Keyboard layouts can change while AirDrive runs (xkb switch, user adds a
    # layout). Cached keycodes/mappings are short-lived so stale entries are
    # rebuilt instead of sending the wrong key forever.
    _KEYMAP_TTL_S = 2.0

    def invalidate_keymap(self) -> None:
        """Drop cached keycodes and keymap rows (call after a layout change)."""
        self._keycodes.clear()
        self._mapping_cache.clear()
        self._spare_keycode = None
        self._spare_original = None
        self._shift_keycode = None
        self._keymap_at = time.monotonic()

    def _refresh_keymap(self) -> None:
        now = time.monotonic()
        last = getattr(self, "_keymap_at", 0.0)
        if last and now - last < self._KEYMAP_TTL_S:
            return
        self._keycodes = getattr(self, "_keycodes", {})
        self._mapping_cache = getattr(self, "_mapping_cache", {})
        self._keycodes.clear()
        self._mapping_cache.clear()
        self._spare_keycode = None
        self._spare_original = None
        self._shift_keycode = None
        self._keymap_at = now

    def _sync(self) -> None:
        try:
            self.display.sync()
        except Exception:
            pass

    def _sym_for_key(self, key: str | None) -> int:
        k = str(key or "").strip().lower()
        if not k:
            raise ValueError("key event has no key name")
        if len(k) == 1:
            code = ord(k)
            return code if 0x20 <= code <= 0xFF else (0x01000000 | code)
        name = X11_KEYSYM_NAMES.get(k)
        if not name:
            raise ValueError(f"unavailable key on X11: {key!r}")
        sym = self._XK.string_to_keysym(name)
        if not sym:
            raise ValueError(f"unavailable key on X11: {key!r}")
        return int(sym)

    def _keycode_for_name(self, key: str | None) -> int:
        k = str(key or "").strip().lower()
        self._refresh_keymap()
        if k in self._keycodes:
            return self._keycodes[k]
        sym = self._sym_for_key(k)
        code = int(self.display.keysym_to_keycode(sym) or 0)
        if not code:
            raise ValueError(f"key {key!r} is not mapped in the active X11 keyboard layout")
        self._keycodes[k] = code
        return code

    def _mapping(self, code: int) -> tuple[int, ...]:
        self._refresh_keymap()
        if code not in self._mapping_cache:
            maps = self.display.get_keyboard_mapping(int(code), 1)
            first = maps[0] if maps else ()
            self._mapping_cache[code] = tuple(int(x or 0) for x in first)
        return self._mapping_cache[code]

    def _shift_code(self) -> int | None:
        if self._shift_keycode is None:
            try:
                self._shift_keycode = self._keycode_for_name("shift")
            except Exception:
                self._shift_keycode = 0
        return self._shift_keycode or None

    def _find_spare_keycode(self) -> int:
        if self._spare_keycode is not None:
            return self._spare_keycode
        inner = getattr(self.display, "display", self.display)
        info = getattr(inner, "info", None)
        lo = int(getattr(info, "min_keycode", 8) or 8)
        hi = int(getattr(info, "max_keycode", 255) or 255)
        spare = 0
        original: tuple[int, ...] = ()
        for code in range(hi, lo - 1, -1):
            try:
                mapping = self._mapping(code)
            except Exception:
                continue
            if mapping and not any(mapping):
                spare, original = code, mapping
                break
        if not spare:
            spare = hi
            original = self._mapping(spare)
        self._spare_keycode = spare
        self._spare_original = original
        return spare

    def _fake_key(self, code: int, press: bool) -> None:
        code = int(code)
        self._xtest.fake_input(
            self.display, self._X.KeyPress if press else self._X.KeyRelease, code
        )
        if press:
            _add_synthetic_key(code)
        else:
            _remove_synthetic_key(code)

    def _fake_button(self, button: int, press: bool) -> None:
        button = int(button)
        self._xtest.fake_input(
            self.display, self._X.ButtonPress if press else self._X.ButtonRelease, button
        )
        if press:
            _add_synthetic_button(button)
        else:
            _remove_synthetic_button(button)

    def _tap_keycode(self, code: int, *, shift: bool = False) -> None:
        shift_code = self._shift_code() if shift else None
        with _SYNTH_LOCK:
            shift_down = False
            try:
                if shift and shift_code:
                    self._fake_key(shift_code, True)
                    shift_down = True
                self._fake_key(int(code), True)
                self._fake_key(int(code), False)
            finally:
                if shift_down:
                    self._fake_key(shift_code, False)
            self._sync()

    def _direct_keycode(self, keysym: int) -> tuple[int, bool] | None:
        try:
            code = int(self.display.keysym_to_keycode(keysym) or 0)
        except Exception:
            code = 0
        if not code:
            return None
        try:
            mapping = self._mapping(code)
        except Exception:
            return None
        if not mapping:
            return None
        if mapping[0] == keysym:
            return code, False
        if len(mapping) > 1 and mapping[1] == keysym:
            return code, True
        return None

    def _type_char(self, ch: str) -> None:
        if ch == "\n":
            self._tap_keycode(self._keycode_for_name("return"))
            time.sleep(0.004)
            return
        if ch == "\t":
            self._tap_keycode(self._keycode_for_name("tab"))
            time.sleep(0.004)
            return
        cp = ord(ch)
        keysym = cp if 0x20 <= cp <= 0xFF else (0x01000000 | cp)
        direct = self._direct_keycode(keysym)
        if direct is not None:
            code, shift = direct
            self._tap_keycode(code, shift=shift)
            time.sleep(0.006)
            return
        # Fallback for characters outside the active layout: map a spare
        # keycode to this Unicode keysym for one key press, then restore it.
        spare = self._find_spare_keycode()
        original = self._spare_original or ()
        with _SYNTH_LOCK:
            try:
                self.display.change_keyboard_mapping(spare, [(keysym, keysym)])
                self._sync()
                time.sleep(0.006)
                self._fake_key(spare, True)
                self._fake_key(spare, False)
                self._sync()
                time.sleep(0.016)
            finally:
                try:
                    self.display.change_keyboard_mapping(spare, [original])
                    self._sync()
                    # The temporary remap must not leave a stale keymap row.
                    self._mapping_cache[spare] = tuple(original)
                except Exception:
                    self._mapping_cache.pop(spare, None)
                _remove_synthetic_key(spare)
                time.sleep(0.003)

    def _type_text(self, text: str) -> None:
        # Normalize line endings here too: callers may post OSEvent directly
        # (not only through plan_events), and CRLF must type one Return.
        normalized = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
        for ch in normalized:
            self._type_char(ch)
            self._touch()

    def _motion(self, x: float, y: float) -> None:
        xi = int(round(float(x)))
        yi = int(round(float(y)))
        with _SYNTH_LOCK:
            self._xtest.fake_input(
                self.display,
                self._X.MotionNotify,
                root=self.root,
                x=xi,
                y=yi,
            )
            self._sync()
            _set_synthetic_pointer(xi, yi)

    def _relative_motion(self, dx: float, dy: float) -> None:
        # XTEST FakeInput detail=1 is XTestFakeRelativeMotionEvent: rootX/rootY
        # are deltas from the current pointer, not absolute coordinates.
        xi = int(round(float(dx)))
        yi = int(round(float(dy)))
        if xi == 0 and yi == 0:
            return
        with _SYNTH_LOCK:
            self._xtest.fake_input(
                self.display,
                self._X.MotionNotify,
                detail=1,
                x=xi,
                y=yi,
            )
            self._sync()

    def _button(self, name: str, press: bool, *, move_to: tuple[float, float] | None = None) -> None:
        with _SYNTH_LOCK:
            if move_to is not None:
                self._motion(move_to[0], move_to[1])
            number = _BUTTONS.get(str(name or "left").lower(), 1)
            self._fake_button(number, press)
            self._sync()

    def _scroll(self, dx: int, dy: int) -> None:
        with _SYNTH_LOCK:
            for _ in range(min(abs(int(dy)), 120)):
                num = _WHEEL_DOWN if dy < 0 else _WHEEL_UP
                self._fake_button(num, True)
                self._fake_button(num, False)
            for _ in range(min(abs(int(dx)), 120)):
                num = _WHEEL_RIGHT if dx < 0 else _WHEEL_LEFT
                self._fake_button(num, True)
                self._fake_button(num, False)
            self._sync()

    # -- public API --------------------------------------------------------
    def post(self, e: OSEvent) -> None:
        if self._closed:
            raise RuntimeError("Linux input backend is closed")
        self._touch()
        kind = e.kind
        if kind == "sleep":
            time.sleep(max(0, int(e.ms)) / 1000.0)
            return
        if kind == "mouse_move":
            if e.x is not None and e.y is not None:
                self._motion(e.x, e.y)
            return
        if kind == "mouse_relative":
            self._relative_motion(float(e.dx or 0), float(e.dy or 0))
            return
        if kind == "mouse_drag":
            if e.x is not None and e.y is not None:
                self._motion(e.x, e.y)
            return
        if kind == "mouse_down":
            where = (e.x, e.y) if e.x is not None and e.y is not None else None
            self._button(e.button, True, move_to=where)
            if e.click_state > 1:
                time.sleep(0.012)
            return
        if kind == "mouse_up":
            where = (e.x, e.y) if e.x is not None and e.y is not None else None
            self._button(e.button, False, move_to=where)
            return
        if kind in {"key_down", "key_up"}:
            code = self._keycode_for_name(e.key)
            with _SYNTH_LOCK:
                self._fake_key(code, kind == "key_down")
                self._sync()
            return
        if kind == "unicode":
            self._type_text(e.text or "")
            return
        if kind == "scroll":
            if e.x is not None and e.y is not None:
                self._motion(e.x, e.y)
            self._scroll(int(e.dx or 0), int(e.dy or 0))
            return
        raise ValueError(f"unknown event kind {kind}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _clear_synthetic_state()
        try:
            self.display.close()
        except Exception:
            pass


class DryRunBackend:
    """Compatibility placeholder; prefer `act.quartz.DryRunBackend`."""

    name = "dry-run"

    def __init__(self) -> None:
        self.posted: list[OSEvent] = []

    def post(self, e: OSEvent) -> None:
        self.posted.append(e)
