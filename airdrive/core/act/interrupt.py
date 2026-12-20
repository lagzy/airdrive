"""Listen-only OS input monitor: real user input interrupts the agent, Esc x2 kills.

macOS uses a CGEvent tap (kCGEventTapOptionListenOnly); Windows uses
WH_KEYBOARD_LL / WH_MOUSE_LL hooks; Linux X11 polls the keyboard/pointer state
with python-xlib. None of them modify or block physical events. Agent-injected
events are ignored (tagged on macOS/Windows; synthetic keycodes, buttons and
pointer targets are tracked on Linux). On macOS the tap needs Input Monitoring
permission; without it the tap cannot be created and we warn instead.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Callable

from ..safety.killswitch import KillSwitch
from .quartz import OUR_TAG

ESC_KEYCODE = 0x1B if (sys.platform == "win32" or sys.platform.startswith("linux")) else 53

# A listener loop must prove it is still running at least this often. Windows
# pauses its message wait, Linux polls every 20 ms and Quartz uses a run-loop
# timer, so this only catches a wedged or dead listener, not an idle desktop.
HEARTBEAT_TIMEOUT = 2.0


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
        self._linux_stop = threading.Event()
        self._stopping = threading.Event()
        self._started = False
        self._heartbeat: float | None = None
        self._heartbeat_timeout = HEARTBEAT_TIMEOUT

    def _beat(self) -> None:
        self._heartbeat = time.monotonic()

    def _fail(self, reason: str) -> None:
        """Record a monitor failure. Failures after startup stop everything."""
        if not self.error:
            self.error = reason
        ready = self._ready.is_set()
        if ready and not self._stopping.is_set():
            try:
                self.killswitch.trigger(self.error)
            except Exception:
                pass
        self._ready.set()

    def is_healthy(self) -> bool:
        if self.error:
            return False
        if not self._ready.is_set():
            return False
        if self._stopping.is_set():
            return False
        if self._started:
            thread = self._thread
            if thread is not None and not thread.is_alive():
                return False
            heartbeat = self._heartbeat
            if heartbeat is None or (time.monotonic() - heartbeat) > self._heartbeat_timeout:
                return False
        return True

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
        prefix = (
            "Windows"
            if sys.platform == "win32"
            else ("Linux" if sys.platform.startswith("linux") else "macOS")
        )
        try:
            if sys.platform == "win32":
                from .interrupt_win import run_hook

                run_hook(self)
                return
            if sys.platform.startswith("linux"):
                self._run_linux()
                return
            self._run_quartz()
        except Exception as exc:
            self._fail(f"{prefix} input monitor failed: {exc}")
        finally:
            if not self._stopping.is_set() and not self.error:
                self._fail("input monitor stopped unexpectedly")

    def _run_linux(self) -> None:
        """Poll X11 keyboard/pointer state; ignore only synthetic edges."""
        try:
            from Xlib import XK
            from Xlib import display as xdisplay
            from . import linux as linux_act

            disp = xdisplay.Display()
        except Exception as exc:
            self._fail(f"Linux X11 input monitor unavailable: {exc}")
            return

        button_mask = 0x1F00  # Button1Mask..Button5Mask
        prev_keys: set[int] = set()
        prev_buttons = 0
        last_pos: tuple[int, int] | None = None
        last_move = 0.0
        last_ok = time.monotonic()
        try:
            root = disp.screen().root
            esc_code = int(disp.keysym_to_keycode(XK.string_to_keysym("Escape")) or 0)
            self._beat()
            self._ready.set()
            while (
                not self._linux_stop.is_set()
                and not self._stopping.is_set()
                and not self.error
            ):
                try:
                    # The snapshot and X state must be one consistent observation:
                    # LinuxBackend holds the same lock while posting and syncing.
                    with linux_act.synthetic_guard():
                        keymap = disp.query_keymap()
                        pointer = root.query_pointer()
                        pos = (int(pointer.root_x), int(pointer.root_y))
                        buttons = int(pointer.mask or 0) & button_mask
                        synth_keys, synth_buttons, synth_ptr = linux_act.synthetic_snapshot()
                    current: set[int] = set()
                    for byte_index, byte in enumerate(keymap or ()):
                        value = int(byte or 0)
                        if not value:
                            continue
                        for bit in range(8):
                            if value & (1 << bit):
                                current.add(8 + byte_index * 8 + bit)
                except Exception:
                    if time.monotonic() - last_ok > self._heartbeat_timeout:
                        self._fail("Linux input monitor stopped responding")
                        break
                    self._linux_stop.wait(0.05)
                    continue

                now = time.monotonic()
                last_ok = now
                pressed = current - prev_keys
                # Only edges caused by our own key/button state are ignored;
                # a real key (including Escape) during synthetic typing or a
                # drag is still delivered.
                real_pressed = pressed - synth_keys
                if real_pressed:
                    if esc_code and esc_code in real_pressed:
                        try:
                            self.handle("key_down", ESC_KEYCODE, False, now)
                        except Exception:
                            pass
                    if any(code != esc_code for code in real_pressed):
                        try:
                            self.handle("key_down", None, False, now)
                        except Exception:
                            pass

                synth_buttons_mask = 0
                for number in synth_buttons:
                    if 1 <= int(number) <= 5:
                        synth_buttons_mask |= 1 << (7 + int(number))
                if (buttons & ~prev_buttons) & ~synth_buttons_mask:
                    try:
                        self.handle("mouse_down", None, False, now)
                    except Exception:
                        pass

                if pos != last_pos:
                    if synth_ptr is not None and pos == synth_ptr:
                        try:
                            linux_act.clear_synthetic_pointer(synth_ptr)
                        except Exception:
                            pass
                    else:
                        if synth_ptr is not None:
                            try:
                                linux_act.clear_synthetic_pointer(synth_ptr)
                            except Exception:
                                pass
                        if last_pos is not None and now - last_move >= 0.05:
                            last_move = now
                            try:
                                self.handle("mouse_move", None, False, now)
                            except Exception:
                                pass
                    last_pos = pos

                prev_keys = current
                prev_buttons = buttons
                self._beat()
                self._linux_stop.wait(0.02)
        except Exception as exc:
            self._fail(f"Linux input monitor failed: {exc}")
        finally:
            try:
                disp.close()
            except Exception:
                pass

    def _run_quartz(self) -> None:
        try:
            import Quartz as Q
        except Exception as exc:
            self._fail(f"pyobjc Quartz unavailable: {exc}")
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
            self._beat()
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
            self._fail("could not create event tap (grant Input Monitoring to your terminal app)")
            return
        holder["tap"] = tap
        src = Q.CFMachPortCreateRunLoopSource(None, tap, 0)
        self._loop = Q.CFRunLoopGetCurrent()
        Q.CFRunLoopAddSource(self._loop, src, Q.kCFRunLoopCommonModes)

        # The tap is event-driven; a run-loop timer keeps the heartbeat fresh
        # while the desktop is idle. Fall back to a tiny thread if the timer
        # cannot be created on this PyObjC build.
        timer = None
        try:
            timer = Q.CFRunLoopTimerCreate(
                None, Q.CFAbsoluteTimeGetCurrent(), 0.25, 0, 0, lambda _timer: self._beat(), None
            )
            if timer is not None:
                Q.CFRunLoopAddTimer(self._loop, timer, Q.kCFRunLoopCommonModes)
        except Exception:
            timer = None
        beat_stop = threading.Event()
        beat_thread: threading.Thread | None = None
        if timer is None:
            def _beat_loop() -> None:
                while not beat_stop.is_set():
                    self._beat()
                    beat_stop.wait(0.25)

            beat_thread = threading.Thread(target=_beat_loop, name="airdrive-input-heartbeat", daemon=True)
            beat_thread.start()
        Q.CGEventTapEnable(tap, True)
        self._beat()
        self._ready.set()
        if self.error:
            return
        try:
            Q.CFRunLoopRun()
        finally:
            beat_stop.set()
            if timer is not None:
                try:
                    Q.CFRunLoopTimerInvalidate(timer)
                except Exception:
                    pass
            if beat_thread is not None:
                beat_thread.join(timeout=0.5)
            self._loop = None

    def start(self) -> "UserInputMonitor":
        self._stopping.clear()
        self._linux_stop.clear()
        self._started = True
        self._beat()
        self._thread = threading.Thread(target=self._run, name="airdrive-input-tap", daemon=True)
        self._thread.start()
        if not self._ready.wait(2.0):
            if not self.error:
                self.error = "input monitor startup timed out"
            self._stopping.set()
            self._ready.set()
        return self

    def stop(self) -> None:
        self._stopping.set()
        if sys.platform == "win32":
            from .interrupt_win import stop_hook

            stop_hook(self)
        elif sys.platform.startswith("linux"):
            self._linux_stop.set()
            t = self._thread
            if t is not None and t.is_alive():
                t.join(timeout=1.5)
        elif self._loop is not None:
            import Quartz as Q

            Q.CFRunLoopStop(self._loop)
            self._loop = None
        self._started = False
