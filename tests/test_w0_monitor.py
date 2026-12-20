"""Wave 0 R3 monitor health, Linux synthetic Esc handling and executor liveness."""
from __future__ import annotations

import asyncio
import sys
import threading
import time
import types
from dataclasses import dataclass

import pytest

from airdrive.core.act import interrupt
from airdrive.core.act import linux as linux_act
from airdrive.core.act.events import OSEvent
from airdrive.core.act.executor import Executor
from airdrive.core.act.interrupt import UserInputMonitor
from airdrive.core.clock import SessionClock
from airdrive.core.commands import Command
from airdrive.core.safety.killswitch import KillSwitch


@pytest.fixture(autouse=True)
def _reset_linux_synthetic(monkeypatch):
    linux_act._clear_synthetic_state()
    monkeypatch.setattr(linux_act, "_LAST_POST", 0.0)
    yield
    linux_act._clear_synthetic_state()


class _FakeThread:
    def __init__(self, alive: bool = True):
        self.alive = alive

    def is_alive(self) -> bool:
        return self.alive


def test_health_requires_ready_fresh_heartbeat_and_live_thread():
    monitor = UserInputMonitor(KillSwitch())
    assert monitor.is_healthy() is False  # not ready yet
    monitor._ready.set()
    assert monitor.is_healthy() is True
    monitor.error = "boom"
    assert monitor.is_healthy() is False
    monitor.error = None

    monitor._started = True
    monitor._heartbeat = time.monotonic()
    monitor._thread = _FakeThread(True)
    assert monitor.is_healthy() is True
    monitor._thread = _FakeThread(False)
    assert monitor.is_healthy() is False
    monitor._thread = _FakeThread(True)
    monitor._heartbeat = time.monotonic() - 60.0
    assert monitor.is_healthy() is False
    monitor._heartbeat_timeout = 1000.0
    assert monitor.is_healthy() is True
    monitor._stopping.set()
    assert monitor.is_healthy() is False


def test_startup_failure_sets_error_without_killswitch_but_post_ready_failure_stops_all():
    ks = KillSwitch()
    killed: list[bool] = []
    monitor = UserInputMonitor(ks, on_kill=lambda: killed.append(True))
    monitor._fail("startup failed")
    assert monitor.error == "startup failed"
    assert monitor._ready.is_set() is True
    assert monitor.is_healthy() is False
    assert ks.stopped is False
    assert killed == []

    monitor2 = UserInputMonitor(ks)
    monitor2._ready.set()
    monitor2._fail("listener crashed")
    assert monitor2.error == "listener crashed"
    assert ks.stopped is True
    assert ks.reason == "listener crashed"
    assert monitor2.is_healthy() is False


def test_run_wrapper_triggers_killswitch_when_listener_crashes_mid_run(monkeypatch):
    ks = KillSwitch()
    monitor = UserInputMonitor(ks)
    monitor._ready.set()

    def crash():
        raise RuntimeError("x11 gone")

    monkeypatch.setattr(interrupt.sys, "platform", "linux")
    monkeypatch.setattr(monitor, "_run_linux", crash)
    monitor._run()
    assert "Linux input monitor failed" in (monitor.error or "")
    assert "x11 gone" in (monitor.error or "")
    assert ks.stopped is True
    assert monitor.is_healthy() is False


class _FakePointer:
    def __init__(self, display):
        self._display = display
        self.root_x = 0
        self.root_y = 0
        self.mask = 0


class _FakeRoot:
    def __init__(self, display):
        self._display = display

    def query_pointer(self):
        return self._display.pointer()


class _FakeDisplay:
    def __init__(self):
        self._lock = threading.Lock()
        self._keys: set[int] = set()
        self._buttons = 0
        self._pos = (0, 0)
        self.closed = False
        self.screen_obj = types.SimpleNamespace(root=_FakeRoot(self))

    def set_state(self, *, keys=None, buttons=None, pos=None):
        with self._lock:
            if keys is not None:
                self._keys = set(keys)
            if buttons is not None:
                self._buttons = int(buttons)
            if pos is not None:
                self._pos = tuple(pos)

    def pointer(self):
        with self._lock:
            return types.SimpleNamespace(
                root_x=self._pos[0], root_y=self._pos[1], mask=self._buttons
            )

    def query_keymap(self):
        with self._lock:
            keys = set(self._keys)
        out = bytearray(32)
        for code in keys:
            if 8 <= code < 8 + len(out) * 8:
                out[(code - 8) // 8] |= 1 << ((code - 8) % 8)
        return out

    def keysym_to_keycode(self, sym):
        return 9 if sym == 0xFF1B else 0

    def screen(self):
        return self.screen_obj

    def close(self):
        self.closed = True


def _install_fake_xlib(monkeypatch, display: _FakeDisplay):
    xk = types.SimpleNamespace(string_to_keysym=lambda name: 0xFF1B if name == "Escape" else 0)
    display_mod = types.SimpleNamespace(Display=lambda: display)
    xmod = types.SimpleNamespace(
        KeyPress=2,
        KeyRelease=3,
        MotionNotify=6,
        ButtonPress=4,
        ButtonRelease=5,
    )
    xtest_calls: list[tuple] = []

    def fake_input(disp, event_type, detail=0, **kwargs):
        xtest_calls.append((event_type, detail, kwargs))

    xtest = types.SimpleNamespace(fake_input=fake_input)
    ext_mod = types.ModuleType("Xlib.ext")
    ext_mod.xtest = xtest
    root_mod = types.ModuleType("Xlib")
    root_mod.X = xmod
    root_mod.XK = xk
    root_mod.display = display_mod
    monkeypatch.setitem(sys.modules, "Xlib", root_mod)
    monkeypatch.setitem(sys.modules, "Xlib.display", display_mod)
    monkeypatch.setitem(sys.modules, "Xlib.ext", ext_mod)
    monkeypatch.setitem(sys.modules, "Xlib.ext.xtest", xtest)
    return xtest_calls


def _start_linux_monitor(monkeypatch, display, ks=None, on_kill=None):
    _install_fake_xlib(monkeypatch, display)
    ks = ks or KillSwitch()
    events: list[tuple[str, int | None]] = []
    killed: list[bool] = []
    monitor = UserInputMonitor(
        ks,
        on_user_input=lambda kind, keycode, at: events.append((kind, keycode)),
        on_kill=(lambda: (killed.append(True), on_kill() if on_kill else None)) if on_kill else lambda: killed.append(True),
    )
    thread = threading.Thread(target=monitor._run_linux, name="test-linux-monitor", daemon=True)
    thread.start()
    assert monitor._ready.wait(2.0)
    monitor._started = True
    monitor._thread = thread
    return monitor, thread, ks, events, killed


def _stop_linux_monitor(monitor, thread):
    monitor._linux_stop.set()
    thread.join(timeout=2.0)
    assert not thread.is_alive()


def _wait_until(predicate, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


def test_linux_loop_updates_heartbeat_and_health(monkeypatch):
    display = _FakeDisplay()
    monitor, thread, _ks, _events, _killed = _start_linux_monitor(monkeypatch, display)
    try:
        first = monitor._heartbeat
        time.sleep(0.08)
        assert monitor._heartbeat is not None and monitor._heartbeat > first
        assert monitor.is_healthy() is True
    finally:
        _stop_linux_monitor(monitor, thread)


def test_linux_synthetic_escape_ignored_but_real_escape_processed(monkeypatch):
    display = _FakeDisplay()
    monitor, thread, ks, events, killed = _start_linux_monitor(monkeypatch, display)
    esc_code = 9
    try:
        time.sleep(0.06)  # settle initial poll

        # AirDrive's own synthetic Escape (as when the agent presses Escape)
        # must not count as user input or arm the kill switch.
        linux_act._add_synthetic_key(esc_code)
        monkeypatch.setattr(linux_act, "_LAST_POST", time.monotonic())
        display.set_state(keys={esc_code})
        time.sleep(0.08)
        assert ks.stopped is False
        assert events == []
        assert monitor.is_healthy() is True

        # Release it; then a real Escape during the recent-injection window
        # must still be delivered.
        linux_act._remove_synthetic_key(esc_code)
        display.set_state(keys=set())
        time.sleep(0.08)
        monkeypatch.setattr(linux_act, "_LAST_POST", time.monotonic())
        display.set_state(keys={esc_code})
        _wait_until(lambda: len(events) == 1)
        assert events[0] == ("key_down", 0x1B)
        assert ks.stopped is False

        # Second real Escape within the window stops everything.
        display.set_state(keys=set())
        time.sleep(0.06)
        display.set_state(keys={esc_code})
        _wait_until(lambda: ks.stopped)
        assert killed == [True]
    finally:
        _stop_linux_monitor(monitor, thread)


def test_linux_real_escape_during_synthetic_typing_or_drag_is_processed(monkeypatch):
    display = _FakeDisplay()
    monitor, thread, ks, events, _killed = _start_linux_monitor(monkeypatch, display)
    letter_code = 38
    esc_code = 9
    try:
        time.sleep(0.06)
        # Synthetic held key plus synthetic held mouse button while a real
        # Escape goes down must not be swallowed by the other synthetic edges.
        linux_act._add_synthetic_key(letter_code)
        linux_act._add_synthetic_button(1)
        monkeypatch.setattr(linux_act, "_LAST_POST", time.monotonic())
        display.set_state(keys={letter_code}, buttons=0x100)
        time.sleep(0.08)
        assert events == []

        display.set_state(keys={letter_code, esc_code}, buttons=0x100)
        _wait_until(lambda: ("key_down", 0x1B) in events)
        assert ks.stopped is False

        # A real mouse-down while a synthetic button is held is still seen.
        display.set_state(keys={letter_code, esc_code}, buttons=0x100 | 0x200)
        _wait_until(lambda: ("mouse_down", None) in events)
    finally:
        linux_act._remove_synthetic_key(letter_code)
        linux_act._remove_synthetic_button(1)
        _stop_linux_monitor(monitor, thread)


def test_linux_backend_tracks_synthetic_keys_buttons_and_pointer(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":99")
    display = _FakeDisplay()
    _install_fake_xlib(monkeypatch, display)
    backend = linux_act.LinuxBackend()
    try:
        backend.post(OSEvent("key_down", key="escape"))
        keys, buttons, pointer = linux_act.synthetic_snapshot()
        assert 9 in keys and buttons == frozenset() and pointer is None
        backend.post(OSEvent("key_up", key="escape"))
        assert 9 not in linux_act.synthetic_snapshot()[0]

        backend.post(OSEvent("mouse_down", x=12.0, y=34.0, button="left"))
        keys, buttons, pointer = linux_act.synthetic_snapshot()
        assert 1 in buttons and pointer == (12, 34)
        backend.post(OSEvent("mouse_up", x=12.0, y=34.0, button="left"))
        assert 1 not in linux_act.synthetic_snapshot()[1]
        linux_act.clear_synthetic_pointer((12, 34))
        assert linux_act.synthetic_snapshot()[2] is None
    finally:
        backend.close()
    assert linux_act.synthetic_snapshot() == (frozenset(), frozenset(), None)


class _Backend:
    def __init__(self, on_post=None):
        self.posted: list[OSEvent] = []
        self.on_post = on_post

    def post(self, ev):
        self.posted.append(ev)
        if self.on_post is not None:
            self.on_post(ev)


def test_executor_refuses_actions_when_killswitch_or_monitor_unhealthy():
    ks = KillSwitch()
    backend = _Backend()
    executor = Executor(backend, SessionClock(), ks, live=False)
    cmd = Command("type", {"text": "hello"}, "type hello")

    ks.trigger("stop")
    res = asyncio.run(executor.execute(cmd, None))
    assert res.error == "stopped by kill switch"
    assert backend.posted == []

    ks = KillSwitch()
    backend = _Backend()
    executor = Executor(backend, SessionClock(), ks, live=False)

    class _Monitor:
        error = None

        def __init__(self, healthy: bool):
            self.healthy = healthy

        def is_healthy(self) -> bool:
            return self.healthy

    monitor = _Monitor(False)
    executor.monitor = monitor
    res = asyncio.run(executor.execute(cmd, None))
    assert res.error == "input monitor is not healthy"
    assert backend.posted == []

    monitor.healthy = True
    res = asyncio.run(executor.execute(cmd, None))
    assert res.error is None
    assert len(backend.posted) == 1

    monitor.error = "listener died"
    backend.posted.clear()
    res = asyncio.run(executor.execute(cmd, None))
    assert res.error == "input monitor failed: listener died"
    assert backend.posted == []


def test_executor_stops_between_events_when_monitor_fails_mid_command():
    ks = KillSwitch()
    monitor = types.SimpleNamespace(error=None, is_healthy=lambda: True)

    def fail_monitor():
        monitor.error = "tap gone"

    backend = _Backend(on_post=lambda _ev: fail_monitor())
    executor = Executor(backend, SessionClock(), ks, live=False, monitor=monitor)
    cmd = Command("type", {"text": "x" * 25}, "type long")
    res = asyncio.run(executor.execute(cmd, None))
    assert res.error == "input monitor failed: tap gone"
    assert len(backend.posted) == 1
