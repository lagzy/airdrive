"""Relative mouse motion (OSEvent kind ``mouse_relative``) across input backends."""
from __future__ import annotations

import json
from dataclasses import asdict
from types import SimpleNamespace

from airdrive.core.act import linux as linux_act
from airdrive.core.act import windows as win_act
from airdrive.core.act.events import HeldState, OSEvent, release_all
from airdrive.core.act.quartz import DryRunBackend, QuartzBackend


def _windows_backend(monkeypatch):
    backend = object.__new__(win_act.WindowsBackend)
    calls: list[list[tuple[int, int, int]]] = []

    class _User32:
        def GetSystemMetrics(self, index):
            return {
                win_act.SM_XVIRTUALSCREEN: 0,
                win_act.SM_YVIRTUALSCREEN: 0,
                win_act.SM_CXVIRTUALSCREEN: 1920,
                win_act.SM_CYVIRTUALSCREEN: 1080,
            }[index]

        def SendInput(self, count, array, size):
            calls.append(
                [
                    (int(array[i].mi.dwFlags), int(array[i].mi.dx), int(array[i].mi.dy))
                    for i in range(count)
                ]
            )
            return count

    backend._user32 = _User32()
    monkeypatch.setattr(win_act.time, "sleep", lambda _s: None)
    return backend, calls


def test_os_event_mouse_relative_fields_formatting_and_serialization():
    ev = OSEvent("mouse_relative", dx=12.5, dy=-7.25)
    assert ev.kind == "mouse_relative"
    assert (ev.dx, ev.dy) == (12.5, -7.25)
    assert (ev.x, ev.y) == (None, None)
    assert (ev.button, ev.flags) == ("left", 0)
    assert ev.describe() == "mouse_relative(dx=12.5, dy=-7.25)"
    assert "mouse_relative" in str(ev) and "mouse_relative" in repr(ev)
    assert json.loads(json.dumps(asdict(ev)))["dx"] == 12.5

    # Defaults and held-state bookkeeping are unchanged.
    default = OSEvent("mouse_relative")
    assert (default.dx, default.dy) == (0, 0)
    held = HeldState(keys=["shift"], button="left")
    released = release_all(held)
    assert [(e.kind, e.button, e.key) for e in released] == [
        ("mouse_up", "left", None),
        ("key_up", "left", "shift"),
    ]
    assert held.keys == [] and held.button is None


def test_windows_mouse_relative_sends_move_only_and_rounds(monkeypatch):
    backend, calls = _windows_backend(monkeypatch)

    backend.post(OSEvent("mouse_relative", dx=3.6, dy=-2.4))
    assert calls == [[(win_act.MOUSEEVENTF_MOVE, 4, -2)]]
    flags, _dx, _dy = calls[0][0]
    assert flags & win_act.MOUSEEVENTF_ABSOLUTE == 0
    assert flags & win_act.MOUSEEVENTF_VIRTUALDESK == 0

    # Zero deltas are a no-op and do not call SendInput.
    calls.clear()
    backend.post(OSEvent("mouse_relative", dx=0.2, dy=-0.2))
    backend.post(OSEvent("mouse_relative"))
    assert calls == []

    # Absolute mouse_move is untouched.
    backend.post(OSEvent("mouse_move", x=960.0, y=540.0))
    assert len(calls) == 1
    abs_flags, abs_dx, abs_dy = calls[0][0]
    assert abs_flags == (
        win_act.MOUSEEVENTF_MOVE | win_act.MOUSEEVENTF_ABSOLUTE | win_act.MOUSEEVENTF_VIRTUALDESK
    )
    assert (abs_dx, abs_dy) == win_act.normalize_absolute(960.0, 540.0, 0, 0, 1920, 1080)


def test_linux_mouse_relative_uses_xtest_relative_motion(monkeypatch):
    backend = object.__new__(linux_act.LinuxBackend)
    backend._closed = False
    calls: list[tuple] = []

    class _Xtest:
        @staticmethod
        def fake_input(display, event_type, detail=None, **kwargs):
            calls.append((event_type, detail, kwargs))

    class _Display:
        def sync(self):
            pass

    backend.display = _Display()
    backend.root = object()
    backend._X = SimpleNamespace(MotionNotify=6)
    backend._xtest = _Xtest()
    monkeypatch.setattr(linux_act, "_LAST_POST", 0.0)

    backend.post(OSEvent("mouse_relative", dx=7.6, dy=-4.4))
    assert calls == [(6, 1, {"x": 8, "y": -4})]

    # Zero deltas are a no-op.
    calls.clear()
    backend.post(OSEvent("mouse_relative", dx=0.1, dy=-0.1))
    assert calls == []

    # Absolute mouse_move still posts root-relative absolute coordinates.
    backend.post(OSEvent("mouse_move", x=100.2, y=200.8))
    assert len(calls) == 1
    event_type, detail, kwargs = calls[0]
    assert event_type == 6
    assert not detail
    assert kwargs == {"root": backend.root, "x": 100, "y": 201}


def test_quartz_mouse_relative_sets_deltas_without_moving_cursor():
    backend = object.__new__(QuartzBackend)
    events: list[dict] = []

    class _Q:
        kCGEventMouseMoved = 5
        kCGEventLeftMouseDragged = 6
        kCGEventLeftMouseDown = 1
        kCGEventLeftMouseUp = 2
        kCGEventRightMouseDown = 3
        kCGEventRightMouseUp = 4
        kCGEventRightMouseDragged = 7
        kCGEventOtherMouseDown = 8
        kCGEventOtherMouseUp = 9
        kCGEventOtherMouseDragged = 10
        kCGMouseButtonLeft = 0
        kCGMouseButtonRight = 1
        kCGMouseButtonCenter = 2
        kCGMouseEventDeltaX = 4
        kCGMouseEventDeltaY = 5
        kCGEventSourceUserData = 99
        kCGHIDEventTap = 0

        @staticmethod
        def CGEventCreate(_source):
            return object()

        @staticmethod
        def CGEventGetLocation(_ev):
            return SimpleNamespace(x=300.0, y=400.0)

        @staticmethod
        def CGEventCreateMouseEvent(source, etype, point, button):
            ev = {"type": etype, "point": point, "button": button}
            events.append(ev)
            return ev

        @staticmethod
        def CGEventSetIntegerValueField(ev, field, value):
            ev[field] = value

        @staticmethod
        def CGEventSetFlags(ev, flags):
            ev["flags"] = flags

        @staticmethod
        def CGEventPost(_tap, ev):
            ev["posted"] = True

    backend.Q = _Q
    backend.source = object()
    backend.buttons_down = set()
    backend.post(OSEvent("mouse_relative", dx=11.6, dy=-8.4))
    assert len(events) == 1
    ev = events[0]
    assert ev["type"] == _Q.kCGEventMouseMoved
    assert ev["point"] == (300.0, 400.0)
    assert ev[_Q.kCGMouseEventDeltaX] == 12
    assert ev[_Q.kCGMouseEventDeltaY] == -8
    assert ev["posted"] is True

    events.clear()
    backend.post(OSEvent("mouse_relative", dx=0, dy=0))
    assert events == []


def test_dry_run_backend_accepts_mouse_relative():
    backend = DryRunBackend()
    ev = OSEvent("mouse_relative", dx=1, dy=-1)
    backend.post(ev)
    assert backend.posted == [ev]
