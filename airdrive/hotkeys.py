"""Global hotkeys for AirDrive (Win32 RegisterHotKey; pynput on Linux X11).

Ctrl+Space toggles the ask panel (falls back to Ctrl+Shift+Space when
Ctrl+Space is already taken by another app); Ctrl+D toggles the voice/typing
mode; holding Ctrl+Alt+Space is the push-to-talk key (polled with
GetAsyncKeyState, since RegisterHotKey has no key-up notification).
Registration happens on daemon threads; the resulting Qt signals are emitted
thread-safely.
"""
from __future__ import annotations

import ctypes
import sys
import threading

from PySide6.QtCore import QObject, Signal

WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
PM_NOREMOVE = 0x0000

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

VK_CONTROL = 0x11
VK_MENU = 0x12
VK_SPACE = 0x20
VK_D = 0x44
PTT_MODS_LABEL = "Ctrl+Alt+Space"

HOTKEY_PANEL_ID = 9501
HOTKEY_VOICE_ID = 9502
HOTKEY_PTT_ID = 9503


if sys.platform == "win32":
    from ctypes import wintypes

    class _MSG(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("message", wintypes.UINT),
            ("wParam", wintypes.WPARAM),
            ("lParam", wintypes.LPARAM),
            ("time", wintypes.DWORD),
            ("pt", wintypes.POINT),
            ("lPrivate", wintypes.DWORD),
        ]


class GlobalHotkeys(QObject):
    """Registers Ctrl+Space (panel) and Ctrl+D (voice/typing) on Windows.

    Signals are emitted from the hotkey thread; Qt queues them onto the
    receiving object's thread automatically (AutoConnection).
    """

    toggle_panel = Signal()
    toggle_voice_mode = Signal()
    ptt_changed = Signal(bool)  # True while Ctrl+Alt+Space is held

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        # Human-readable list of the shortcuts that actually registered,
        # e.g. ["Ctrl+Space", "Ctrl+D"] or ["Ctrl+Shift+Space", "Ctrl+D"].
        self.available: list[str] = []
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._ptt_thread: threading.Thread | None = None
        self._ptt_hotkey_ok = False
        self._ptt_enabled = False
        self._ptt_active = False
        self._linux_listener = None
        self._linux_wake_w: int | None = None
        self.error: str | None = None
        self._stop_event = threading.Event()
        self._ready = threading.Event()
        self._lock = threading.Lock()
        self._user32 = None
        self.start()

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        """Start the hotkey daemon thread (no-op if already running)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self.available = []
            self._ready.clear()
            self._stop_event.clear()
            if sys.platform == "win32":
                target = self._run
                name = "airdrive-hotkeys"
            elif sys.platform.startswith("linux"):
                target = self._run_linux
                name = "airdrive-hotkeys-linux"
            else:
                self._ready.set()
                return
            self._thread = threading.Thread(
                target=target, name=name, daemon=True
            )
            self._thread.start()
        # Wait briefly so ``available`` is populated before the caller reads it.
        self._ready.wait(2.0)
        # Push-to-talk polling (Ctrl+Alt+Space held). Runs alongside the
        # hotkey message pump; harmless when the app is in auto-talk mode.
        if sys.platform == "win32":
            ptt = self._ptt_thread
            if ptt is None or not ptt.is_alive():
                self._ptt_thread = threading.Thread(
                    target=self._run_ptt, name="airdrive-ptt", daemon=True
                )
                self._ptt_thread.start()

    def stop(self) -> None:
        """Unregister both hotkeys and stop the message pump."""
        self._stop_event.set()
        if sys.platform.startswith("linux"):
            self._wake_linux()
            listener = self._linux_listener
            if listener is not None:
                try:
                    listener.stop()
                except Exception:
                    pass
        try:
            if self._ptt_hotkey_ok and sys.platform == "win32":
                user32 = ctypes.WinDLL("user32", use_last_error=True)
                user32.UnregisterHotKey.argtypes = [ctypes.c_void_p, ctypes.c_int]
                user32.UnregisterHotKey.restype = ctypes.c_bool
                user32.UnregisterHotKey(None, HOTKEY_PTT_ID)
        except Exception:
            pass
        self._ptt_hotkey_ok = False
        with self._lock:
            thread = self._thread
            tid = self._thread_id
        if sys.platform == "win32" and tid:
            try:
                user32 = self._user32 or ctypes.WinDLL("user32", use_last_error=True)
                user32.PostThreadMessageW(ctypes.c_ulong(tid), WM_QUIT, 0, 0)
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        ptt = self._ptt_thread
        if ptt is not None and ptt.is_alive():
            ptt.join(timeout=1.0)
        self._ptt_thread = None
        with self._lock:
            self._thread = None
            self._thread_id = 0

    @property
    def running(self) -> bool:
        t = self._thread
        return bool(t is not None and t.is_alive())

    @property
    def ptt_hotkey_registered(self) -> bool:
        return bool(self._ptt_hotkey_ok)

    def set_ptt_enabled(self, enabled: bool) -> None:
        """Register/unregister Ctrl+Alt+Space as a real Win32 hotkey.

        RegisterHotKey makes Windows swallow the Space key so push-to-talk
        never types a space into the focused app (AirDrive's own prompt
        included). Key press/release timing still comes from the polling
        thread (RegisterHotKey has no key-up notification). Call from the
        same thread as stop() (the Qt main thread in AirDrive).
        """
        if sys.platform.startswith("linux"):
            self._ptt_enabled = bool(enabled)
            if not self._ptt_enabled and self._ptt_active:
                self._ptt_active = False
                try:
                    self.ptt_changed.emit(False)
                except Exception:
                    pass
            self._wake_linux()
            return
        if sys.platform != "win32":
            return
        want = bool(enabled)
        if want == self._ptt_hotkey_ok:
            return
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.RegisterHotKey.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_uint]
            user32.RegisterHotKey.restype = ctypes.c_bool
            user32.UnregisterHotKey.argtypes = [ctypes.c_void_p, ctypes.c_int]
            user32.UnregisterHotKey.restype = ctypes.c_bool
            if want:
                ok = bool(user32.RegisterHotKey(
                    None, HOTKEY_PTT_ID, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_SPACE
                ))
                self._ptt_hotkey_ok = ok
            else:
                user32.UnregisterHotKey(None, HOTKEY_PTT_ID)
                self._ptt_hotkey_ok = False
        except Exception:
            self._ptt_hotkey_ok = False

    def __del__(self) -> None:  # pragma: no cover - interpreter shutdown best effort
        try:
            self.stop()
        except Exception:
            pass

    # -- Linux (active X11 grabs) ------------------------------------------
    def _wake_linux(self) -> None:
        fd = getattr(self, "_linux_wake_w", None)
        if fd is None:
            return
        try:
            import os
            os.write(fd, b"x")
        except Exception:
            pass

    @staticmethod
    def _emit_linux(sig, *args) -> None:
        try:
            sig.emit(*args)
        except Exception:
            pass

    @staticmethod
    def _linux_injected() -> bool:
        try:
            from .core.act import linux as linux_act
            return linux_act.is_recent_injection()
        except Exception:
            return False

    @staticmethod
    def _x11_numlock_mask(disp, X, XK) -> int:
        try:
            key = int(disp.keysym_to_keycode(XK.string_to_keysym("Num_Lock")) or 0)
            if not key:
                return 0
            for index, keycodes in enumerate(disp.get_modifier_mapping()):
                if key in tuple(keycodes):
                    return 1 << index
        except Exception:
            pass
        return 0

    def _run_linux(self) -> None:
        """Grab hotkeys with XGrabKey on X11 so the focused app never sees them.

        Falls back to the passive pynput listener if X11 grabs cannot be set up.
        Ctrl+Alt+Space is grabbed only while push-to-talk mode is enabled.
        """
        import os
        import select
        import time as _time

        try:
            from Xlib import X, XK
            from Xlib import display as xdisplay
        except Exception:
            self._run_linux_pynput()
            return
        try:
            disp = xdisplay.Display()
        except Exception:
            self._run_linux_pynput()
            return

        root = disp.screen().root
        lock_mask = int(X.LockMask)
        numlock_mask = self._x11_numlock_mask(disp, X, XK)
        variants = tuple(dict.fromkeys((0, lock_mask, numlock_mask, lock_mask | numlock_mask)))
        try:
            space_code = int(disp.keysym_to_keycode(XK.string_to_keysym("space")) or 0)
            d_code = int(disp.keysym_to_keycode(XK.string_to_keysym("d")) or 0)
        except Exception:
            space_code = d_code = 0
        if not space_code or not d_code:
            try:
                disp.close()
            except Exception:
                pass
            self._run_linux_pynput()
            return

        grabs: dict[tuple[int, int], str] = {}
        bound: dict[str, list[tuple[int, int]]] = {}

        def grab(action: str, keycode: int, base: int) -> bool:
            done: list[tuple[int, int]] = []
            for extra in variants:
                mask = int(base) | int(extra)
                errs: list[object] = []
                try:
                    root.grab_key(
                        keycode,
                        mask,
                        False,
                        X.GrabModeAsync,
                        X.GrabModeAsync,
                        onerror=lambda err, req, e=errs: e.append(err),
                    )
                    disp.sync()
                except Exception:
                    errs.append(True)
                if errs:
                    for kc, m in done:
                        try:
                            root.ungrab_key(kc, m)
                            disp.sync()
                        except Exception:
                            pass
                    return False
                done.append((keycode, mask))
            grabs[(int(keycode), int(base))] = action
            bound[action] = done
            return True

        def ungrab(action: str) -> None:
            for kc, mask in bound.pop(action, []):
                try:
                    root.ungrab_key(kc, mask)
                except Exception:
                    pass
            for key in [k for k, v in grabs.items() if v == action]:
                grabs.pop(key, None)
            try:
                disp.sync()
            except Exception:
                pass

        panel_ok = grab("toggle_panel", space_code, X.ControlMask)
        panel_label = "Ctrl+Space"
        if not panel_ok:
            panel_ok = grab("toggle_panel", space_code, X.ControlMask | X.ShiftMask)
            panel_label = "Ctrl+Shift+Space"
        voice_ok = grab("toggle_voice", d_code, X.ControlMask)
        if not panel_ok and not voice_ok:
            try:
                disp.close()
            except Exception:
                pass
            self._run_linux_pynput()
            return

        try:
            root.change_attributes(event_mask=X.KeyPressMask | X.KeyReleaseMask)
            disp.sync()
        except Exception:
            for action in list(bound):
                ungrab(action)
            try:
                disp.close()
            except Exception:
                pass
            self._run_linux_pynput()
            return

        wake_r: int | None = None
        wake_w: int | None = None
        try:
            wake_r, wake_w = os.pipe()
            os.set_blocking(wake_r, False)
            os.set_blocking(wake_w, False)
        except Exception:
            wake_r = wake_w = None
        self._linux_wake_w = wake_w
        self.available = [n for ok, n in ((panel_ok, panel_label), (voice_ok, "Ctrl+D")) if ok]
        self.error = None
        self._ready.set()

        active: dict[int, str] = {}
        pending_release: dict[int, tuple[str, float]] = {}
        ptt_grabbed = False
        ptt_last: bool | None = None

        def finalize_releases(force: bool = False) -> None:
            now = _time.monotonic()
            for kc in list(pending_release):
                action, at = pending_release[kc]
                if not force and now - at < 0.035:
                    continue
                pending_release.pop(kc, None)
                if active.get(kc) == action:
                    active.pop(kc, None)
                if action == "ptt" and self._ptt_active:
                    self._ptt_active = False
                    self._emit_linux(self.ptt_changed, False)

        try:
            while not self._stop_event.is_set():
                want = bool(self._ptt_enabled)
                if want != ptt_last:
                    ptt_last = want
                    if want and not ptt_grabbed:
                        ptt_grabbed = grab("ptt", space_code, X.ControlMask | X.Mod1Mask)
                    elif not want and ptt_grabbed:
                        ungrab("ptt")
                        ptt_grabbed = False
                    if not want:
                        for kc in [k for k, v in active.items() if v == "ptt"]:
                            active.pop(kc, None)
                            pending_release.pop(kc, None)
                    self._ptt_hotkey_ok = bool(ptt_grabbed and want)

                finalize_releases()
                fds = [disp.fileno()]
                if wake_r is not None:
                    fds.append(wake_r)
                wait = 0.03 if pending_release else 0.25
                try:
                    ready, _, _ = select.select(fds, [], [], wait)
                except Exception:
                    _time.sleep(0.05)
                    continue
                if wake_r is not None and wake_r in ready:
                    try:
                        while os.read(wake_r, 64):
                            pass
                    except Exception:
                        pass
                    if not disp.pending_events():
                        continue
                if disp.fileno() not in ready and not disp.pending_events():
                    continue
                while disp.pending_events():
                    ev = disp.next_event()
                    if ev.type == X.MappingNotify:
                        try:
                            disp.refresh_keyboard_mapping(ev)
                        except Exception:
                            pass
                        continue
                    if ev.type not in (X.KeyPress, X.KeyRelease):
                        continue
                    if self._linux_injected():
                        continue
                    keycode = int(getattr(ev, "detail", 0) or 0)
                    state = int(getattr(ev, "state", 0) or 0) & ~(lock_mask | numlock_mask)
                    if ev.type == X.KeyPress:
                        if keycode in pending_release:
                            # X11 auto-repeat sends Release+Press: keep the
                            # action held and do not fire it again.
                            pending_release.pop(keycode, None)
                            continue
                        if keycode in active:
                            continue
                        action = grabs.get((keycode, state))
                        if action is None:
                            continue
                        active[keycode] = action
                        if action == "toggle_panel":
                            self._emit_linux(self.toggle_panel)
                        elif action == "toggle_voice":
                            self._emit_linux(self.toggle_voice_mode)
                        elif action == "ptt" and self._ptt_enabled:
                            self._ptt_active = True
                            self._emit_linux(self.ptt_changed, True)
                    else:
                        if keycode in active:
                            pending_release[keycode] = (active[keycode], _time.monotonic())
        except Exception as exc:
            self.error = f"Linux X11 hotkey loop failed: {exc}"
            self._ready.set()
        finally:
            self._ptt_hotkey_ok = False
            if self._ptt_active:
                self._ptt_active = False
                self._emit_linux(self.ptt_changed, False)
            for action in list(bound):
                ungrab(action)
            self._linux_wake_w = None
            for fd in (wake_r, wake_w):
                if fd is not None:
                    try:
                        os.close(fd)
                    except Exception:
                        pass
            try:
                disp.close()
            except Exception:
                pass
            self._ready.set()

    # -- Linux fallback (pynput passive listener) --------------------------
    def _run_linux_pynput(self) -> None:
        """Fallback: watch X11 global keys passively via pynput."""
        try:
            from pynput import keyboard
        except Exception as exc:
            self.error = f"pynput unavailable: {exc}"
            self._ready.set()
            return

        mod_map = {}
        for attr, name in (
            ("ctrl", "ctrl"),
            ("ctrl_l", "ctrl"),
            ("ctrl_r", "ctrl"),
            ("alt", "alt"),
            ("alt_l", "alt"),
            ("alt_r", "alt"),
            ("alt_gr", "alt"),
            ("cmd", "cmd"),
            ("cmd_l", "cmd"),
            ("cmd_r", "cmd"),
            ("shift", "shift"),
            ("shift_l", "shift"),
            ("shift_r", "shift"),
            ("space", "space"),
        ):
            key = getattr(keyboard.Key, attr, None)
            if key is not None:
                mod_map[key] = name

        state: set[str] = set()

        def norm(key) -> str | None:
            if key in mod_map:
                return mod_map[key]
            ch = getattr(key, "char", None)
            if isinstance(ch, str) and ch:
                return ch.lower()
            name = getattr(key, "name", None)
            return name.lower() if isinstance(name, str) and name else None

        def emit(sig, *args) -> None:
            try:
                sig.emit(*args)
            except Exception:
                pass

        def on_press(key) -> None:
            try:
                k = norm(key)
                if not k:
                    return
                before = set(state)
                state.add(k)
                if "ctrl" in state and "d" in state and "d" not in before:
                    emit(self.toggle_voice_mode)
                if (
                    "ctrl" in state
                    and "space" in state
                    and "space" not in before
                    and "alt" not in state
                    and "shift" not in state
                ):
                    emit(self.toggle_panel)
                held = "ctrl" in state and "alt" in state and "space" in state
                if held and self._ptt_enabled and not self._ptt_active:
                    self._ptt_active = True
                    emit(self.ptt_changed, True)
            except Exception:
                pass

        def on_release(key) -> None:
            try:
                k = norm(key)
                if k:
                    state.discard(k)
                if self._ptt_active and not ("ctrl" in state and "alt" in state and "space" in state):
                    self._ptt_active = False
                    emit(self.ptt_changed, False)
            except Exception:
                pass

        listener = None
        try:
            listener = keyboard.Listener(on_press=on_press, on_release=on_release)
            listener.start()
            self._linux_listener = listener
            self._ptt_hotkey_ok = True
            self.available = ["Ctrl+Space", "Ctrl+D"]
            self._ready.set()
            self._stop_event.wait()
        except Exception as exc:
            self.error = f"Linux global hotkeys unavailable: {exc}"
            self._ready.set()
        finally:
            self._ptt_hotkey_ok = False
            if self._ptt_active:
                self._ptt_active = False
                try:
                    self.ptt_changed.emit(False)
                except Exception:
                    pass
            if listener is not None:
                try:
                    listener.stop()
                except Exception:
                    pass
            if self._linux_listener is listener:
                self._linux_listener = None

    # -- Win32 worker ------------------------------------------------------
    def _run(self) -> None:
        user32 = None
        registered: list[tuple[int, str]] = []
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            self._user32 = user32
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

            user32.RegisterHotKey.argtypes = [
                wintypes.HWND,
                ctypes.c_int,
                wintypes.UINT,
                wintypes.UINT,
            ]
            user32.RegisterHotKey.restype = wintypes.BOOL
            user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.UnregisterHotKey.restype = wintypes.BOOL
            user32.PeekMessageW.argtypes = [
                ctypes.POINTER(_MSG),
                wintypes.HWND,
                wintypes.UINT,
                wintypes.UINT,
                wintypes.UINT,
            ]
            user32.PeekMessageW.restype = wintypes.BOOL
            user32.GetMessageW.argtypes = [
                ctypes.POINTER(_MSG),
                wintypes.HWND,
                wintypes.UINT,
                wintypes.UINT,
            ]
            user32.GetMessageW.restype = ctypes.c_int
            user32.PostThreadMessageW.argtypes = [
                wintypes.DWORD,
                wintypes.UINT,
                wintypes.WPARAM,
                wintypes.LPARAM,
            ]
            user32.PostThreadMessageW.restype = wintypes.BOOL
            kernel32.GetCurrentThreadId.restype = wintypes.DWORD

            tid = int(kernel32.GetCurrentThreadId())
            with self._lock:
                self._thread_id = tid

            msg = _MSG()
            # Make sure this thread has a message queue before registering.
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_NOREMOVE)

            def register(hotkey_id: int, mods: int, vk: int) -> bool:
                try:
                    return bool(user32.RegisterHotKey(None, hotkey_id, mods, vk))
                except Exception:
                    return False

            # Panel hotkey: Ctrl+Space, falling back to Ctrl+Shift+Space.
            if register(
                HOTKEY_PANEL_ID, MOD_CONTROL | MOD_NOREPEAT, VK_SPACE
            ):
                registered.append((HOTKEY_PANEL_ID, "Ctrl+Space"))
            elif register(
                HOTKEY_PANEL_ID, MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT, VK_SPACE
            ):
                registered.append((HOTKEY_PANEL_ID, "Ctrl+Shift+Space"))

            # Voice/typing toggle: Ctrl+D.
            if register(HOTKEY_VOICE_ID, MOD_CONTROL | MOD_NOREPEAT, VK_D):
                registered.append((HOTKEY_VOICE_ID, "Ctrl+D"))

            self.available = [name for _, name in registered]
            self._ready.set()

            if self._stop_event.is_set():
                return

            while True:
                ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if ret <= 0:
                    break
                if msg.message != WM_HOTKEY:
                    continue
                hotkey_id = int(msg.wParam)
                if hotkey_id == HOTKEY_PANEL_ID:
                    # Ctrl+Alt+Space is push-to-talk, not the panel toggle:
                    # ignore the panel hotkey while Alt is held.
                    try:
                        alt_down = bool(user32.GetAsyncKeyState(VK_MENU) & 0x8000)
                    except Exception:
                        alt_down = False
                    if not alt_down:
                        self.toggle_panel.emit()
                elif hotkey_id == HOTKEY_VOICE_ID:
                    self.toggle_voice_mode.emit()
                if self._stop_event.is_set():
                    break
        except Exception:
            # Hotkeys are a convenience: never crash the app if registration
            # or the message pump fails.
            self._ready.set()
        finally:
            if user32 is not None:
                for hotkey_id, _name in registered:
                    try:
                        user32.UnregisterHotKey(None, hotkey_id)
                    except Exception:
                        pass
            with self._lock:
                self._thread_id = 0
            self._ready.set()

    # -- push-to-talk polling ---------------------------------------------
    def _run_ptt(self) -> None:
        """Emit ptt_changed(True/False) while Ctrl+Alt+Space is held/released."""
        if sys.platform != "win32":
            return
        down = False
        try:
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
            user32.GetAsyncKeyState.restype = ctypes.c_short
            while not self._stop_event.is_set():
                ctrl = bool(user32.GetAsyncKeyState(VK_CONTROL) & 0x8000)
                alt = bool(user32.GetAsyncKeyState(VK_MENU) & 0x8000)
                space = bool(user32.GetAsyncKeyState(VK_SPACE) & 0x8000)
                now = ctrl and alt and space
                if now != down:
                    down = now
                    try:
                        self.ptt_changed.emit(down)
                    except Exception:
                        pass
                self._stop_event.wait(0.02)
            if down:
                try:
                    self.ptt_changed.emit(False)
                except Exception:
                    pass
        except Exception:
            return


__all__ = ["GlobalHotkeys", "HOTKEY_PANEL_ID", "HOTKEY_VOICE_ID", "HOTKEY_PTT_ID", "PTT_MODS_LABEL"]
