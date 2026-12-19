"""Listen-only OS input monitor: real user input interrupts the agent, Esc x2 kills.

macOS uses a CGEvent tap (kCGEventTapOptionListenOnly); Windows uses
WH_KEYBOARD_LL / WH_MOUSE_LL hooks; Linux X11 uses pynput listeners. None of
them modify or block events. Agent-injected events are ignored (tagged on
macOS/Windows; recent XTEST timestamps are ignored on Linux). On macOS the
tap needs Input Monitoring permission; without it the tap cannot be created
and we warn instead.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Callable

from ..safety.killswitch import KillSwitch
from .quartz import OUR_TAG

ESC_KEYCODE = 0x1B if (sys.platform == "win32" or sys.platform.startswith("linux")) else 53


class UserInputMonitor:
    def __init__(
        self,
        killswitch: KillSwitch,
        # (kind, keycode, at): `at` is the event's time.monotonic.
        on_user_input: Callable[[str, int | None, float], None] | None = None,
        on_kill: Callable[[], None] | None = None,
    ):
        self.killswitch = killswitch
        self.on_user_input = on_user_input
        self.on_kill = on_kill
        self.last_user_input: float | None = None  # time.monotonic
        self.user_events = 0
        self.error: str | None = None
        self._loop = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._linux_listeners: list = []
        self._linux_stop = threading.Event()

    # Exposed for tests: feed a synthetic event description.
    def handle(self, kind: str, keycode: int | None, tagged: bool, now: float | None = None) -> None:
        if tagged:
            return
        now = time.monotonic() if now is None else now
        if kind == "key_down" and keycode == ESC_KEYCODE:
            if self.killswitch.on_escape(now) and self.on_kill:
                self.on_kill()
                return
        self.last_user_input = now
        self.user_events += 1
        if self.on_user_input:
            # The event's own time, not when its callback runs: the brain
            # judges a confirmation's answer keys by it (Brain._answers_prompt).
            self.on_user_input(kind, keycode, now)

    def idle_for(self) -> float:
        if self.last_user_input is None:
            return float("inf")
        return time.monotonic() - self.last_user_input

    def _run(self) -> None:
        if sys.platform == "win32":
            try:
                from .interrupt_win import run_hook

                run_hook(self)
            except Exception as exc:
                self.error = f"Windows input monitor failed: {exc}"
                if self._ready.is_set():
                    self.killswitch.trigger(self.error)
                self._ready.set()
            return
        if sys.platform.startswith("linux"):
            self._run_linux()
            return
        self._run_quartz()

    def _run_linux(self) -> None:
        """Listen on X11 through pynput; ignore our own recent XTEST events."""
        try:
            from pynput import keyboard, mouse
            from . import linux as linux_act
        except Exception as exc:
            self.error = f"pynput unavailable for Linux input monitoring: {exc}"
            self._ready.set()
            return

        last_move = [0.0]

        def injected() -> bool:
            try:
                return linux_act.is_recent_injection()
            except Exception:
                return False

        def on_press(key) -> None:
            if injected():
                return
            try:
                if key == keyboard.Key.esc:
                    self.handle("key_down", ESC_KEYCODE, False)
                else:
                    self.handle("key_down", None, False)
            except Exception:
                pass

        def on_move(_x, _y) -> None:
            if injected():
                return
            now = time.monotonic()
            if now - last_move[0] < 0.05:
                return
            last_move[0] = now
            try:
                self.handle("mouse_move", None, False)
            except Exception:
                pass

        def on_click(_x, _y, _button, pressed) -> None:
            if not pressed or injected():
                return
            try:
                self.handle("mouse_down", None, False)
            except Exception:
                pass

        def on_scroll(_x, _y, _dx, _dy) -> None:
            if injected():
                return
            try:
                self.handle("scroll", None, False)
            except Exception:
                pass

        try:
            kb = keyboard.Listener(on_press=on_press)
            ms = mouse.Listener(on_move=on_move, on_click=on_click, on_scroll=on_scroll)
            kb.start()
            ms.start()
            self._linux_listeners = [kb, ms]
            self._ready.set()
            self._linux_stop.wait()
        except Exception as exc:
            self.error = f"Linux input monitor failed: {exc}"
            if self._ready.is_set():
                self.killswitch.trigger(self.error)
            self._ready.set()
        finally:
            for listener in list(self._linux_listeners):
                try:
                    listener.stop()
                except Exception:
                    pass
            self._linux_listeners = []

    def _run_quartz(self) -> None:
        try:
            import Quartz as Q
        except Exception as exc:
            self.error = f"pyobjc Quartz unavailable: {exc}"
            self._ready.set()
            return
        kinds = {
            Q.kCGEventKeyDown: "key_down",
            Q.kCGEventLeftMouseDown: "mouse_down",
            Q.kCGEventRightMouseDown: "mouse_down",
            Q.kCGEventOtherMouseDown: "mouse_down",
            Q.kCGEventScrollWheel: "scroll",
            Q.kCGEventMouseMoved: "mouse_move",
            Q.kCGEventLeftMouseDragged: "mouse_drag",
        }
        mask = 0
        for t in kinds:
            mask |= Q.CGEventMaskBit(t)
        holder: dict = {}

        def callback(proxy, etype, event, refcon):
            if etype in (Q.kCGEventTapDisabledByTimeout, Q.kCGEventTapDisabledByUserInput):
                if holder.get("tap") is not None:
                    Q.CGEventTapEnable(holder["tap"], True)
                return event
            kind = kinds.get(etype)
            if kind:
                tagged = Q.CGEventGetIntegerValueField(event, Q.kCGEventSourceUserData) == OUR_TAG
                keycode = (
                    Q.CGEventGetIntegerValueField(event, Q.kCGKeyboardEventKeycode) if kind == "key_down" else None
                )
                try:
                    self.handle(kind, keycode, tagged)
                except Exception:
                    pass
            return event

        tap = Q.CGEventTapCreate(
            Q.kCGSessionEventTap, Q.kCGHeadInsertEventTap, Q.kCGEventTapOptionListenOnly, mask, callback, None
        )
        if tap is None:
            self.error = "could not create event tap (grant Input Monitoring to your terminal app)"
            self._ready.set()
            return
        holder["tap"] = tap
        src = Q.CFMachPortCreateRunLoopSource(None, tap, 0)
        self._loop = Q.CFRunLoopGetCurrent()
        Q.CFRunLoopAddSource(self._loop, src, Q.kCFRunLoopCommonModes)
        Q.CGEventTapEnable(tap, True)
        self._ready.set()
        Q.CFRunLoopRun()

    def start(self) -> "UserInputMonitor":
        self._thread = threading.Thread(target=self._run, name="airdrive-input-tap", daemon=True)
        self._thread.start()
        if not self._ready.wait(2.0):
            self.error = "input monitor startup timed out"
        return self

    def stop(self) -> None:
        if sys.platform == "win32":
            from .interrupt_win import stop_hook

            stop_hook(self)
            return
        if sys.platform.startswith("linux"):
            self._linux_stop.set()
            for listener in list(self._linux_listeners):
                try:
                    listener.stop()
                except Exception:
                    pass
            t = self._thread
            if t is not None and t.is_alive():
                t.join(timeout=1.5)
            return
        if self._loop is not None:
            import Quartz as Q

            Q.CFRunLoopStop(self._loop)
            self._loop = None
