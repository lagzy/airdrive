"""Controller runtime/perception performance and success-contract tests."""
from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from airdrive import script_runner
from airdrive import vision_kit
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.pi_tools import PiToolHost


class _Backend:
    def __init__(self):
        self.events = []

    def post(self, event):
        self.events.append(event)


class _Capture:
    name = "fake"

    def __init__(self, width=1280, height=720, color=(10, 20, 30)):
        self._image = Image.new("RGB", (width, height), color)

    def grab_fresh(self, display, max_edge=1280):
        return self._image.copy()

    def close(self):
        pass


def _config(**overrides):
    cfg = {
        "frame_width": 1280,
        "frame_height": 720,
        "seconds": 20.0,
        "display": {
            "display_id": 1,
            "x": 0.0,
            "y": 0.0,
            "width_pt": 1920.0,
            "height_pt": 1080.0,
            "scale": 1.0,
            "is_main": True,
        },
    }
    cfg.update(overrides)
    return cfg


# ------------------------------------------------------ desktop_controller tool
class _Sig:
    def __init__(self):
        self.calls = []

    def emit(self, *args):
        self.calls.append(args)


class _Bridge:
    def __init__(self):
        self.draw_cmd = _Sig()
        self.pointer = _Sig()
        self.agent_action = _Sig()
        self.answer_text = _Sig()
        self.say_text = _Sig()


class _Engine:
    def __init__(self):
        self.bridge = _Bridge()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1920.0, 1080.0, 1.0)
        self._shutdown_requested = False
        self.frames = 0

    async def _fresh_frame(self, timeout=1.0):
        self.frames += 1
        return Frame(b"jpg-bytes", 1280, 720, 1.0, self.frames, self.display)


def _host(engine=None):
    engine = engine or _Engine()
    ks = SimpleNamespace(stopped=False)
    gate = SimpleNamespace(confirmations=False)
    host = PiToolHost(
        engine,
        executor=SimpleNamespace(execute=None),
        killswitch=ks,
        gate=gate,
        mode="drive",
        task_text="play the game",
    )
    return host, engine


def _install_fake_run(monkeypatch, outcome):
    calls = []

    async def fake_run(code, config, *, timeout_s=None, **kwargs):
        calls.append((code, dict(config), timeout_s))
        return dict(outcome)

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    return calls


def test_desktop_controller_seconds_range_is_1_to_240(monkeypatch):
    outcome = {
        "ok": True,
        "status": "done",
        "result": "played",
        "error": "",
        "logs": [],
        "counts": {"frames": 1, "keys": 1, "mouse": 0, "typed_chars": 0, "scrolls": 0},
        "stats": {"fps": 12.0},
        "stdout": "",
        "stderr": "",
        "exit_code": 0,
        "duration_ms": 1000.0,
        "timed_out": False,
        "result_success": False,
    }
    calls = _install_fake_run(monkeypatch, outcome)
    code = "def run(api):\n    return 'ok'\n"

    h, _ = _host()
    ok = asyncio.run(
        h.call("desktop_controller", {"code": code, "seconds": 240}, "max")
    )
    assert not ok["isError"], ok["text"]
    sent_code, cfg, timeout = calls[-1]
    assert cfg["seconds"] == 240.0
    assert timeout == 248.0
    assert ok["details"]["seconds"] == 240.0

    h, _ = _host()
    default = asyncio.run(h.call("desktop_controller", {"code": code}, "default"))
    assert not default["isError"], default["text"]
    assert calls[-1][1]["seconds"] == 20.0
    assert calls[-1][2] == 28.0

    for bad in (0, -1, 0.5, 241, 10_000, "abc", float("nan"), float("inf")):
        h, _ = _host()
        before = len(calls)
        res = asyncio.run(
            h.call("desktop_controller", {"code": code, "seconds": bad}, f"bad-{bad}")
        )
        assert res["isError"], bad
        assert "between 1 and 240" in res["text"]
        assert len(calls) == before


def test_desktop_controller_explicit_success_sets_terminate_and_keeps_feedback(monkeypatch):
    outcome = {
        "ok": True,
        "status": "finished",
        "result": "level cleared",
        "error": "",
        "logs": ["done"],
        "counts": {"frames": 40, "keys": 5, "mouse": 0, "typed_chars": 0, "scrolls": 0},
        "stats": {"fps": 18.5, "grab_ms_p50": 1.2, "grab_ms_p95": 3.0},
        "stdout": "",
        "stderr": "",
        "exit_code": 0,
        "duration_ms": 2345.0,
        "timed_out": False,
        "result_success": True,
    }
    calls = _install_fake_run(monkeypatch, outcome)
    h, _ = _host()
    res = asyncio.run(
        h.call(
            "desktop_controller",
            {"code": "def run(api):\n    api.finish('level cleared', success=True)\n"},
            "success",
        )
    )
    assert calls
    assert not res["isError"]
    assert res["isError"] is False
    assert res["terminate"] is True
    assert res["details"]["success"] is True
    assert res["details"]["elapsed_s"] == pytest.approx(2.35, abs=0.01)
    assert res["details"]["fps"] == 18.5
    assert "Result: level cleared" in res["text"]
    assert "Final screenshot attached" in res["text"]
    assert res["images"] and res["images"][0]["mimeType"] == "image/jpeg"
    json.dumps(res["details"], allow_nan=False)


def test_desktop_controller_no_terminate_without_explicit_success(monkeypatch):
    base = {
        "ok": True,
        "status": "done",
        "result": "still playing",
        "error": "",
        "logs": [],
        "counts": {"frames": 4, "keys": 1, "mouse": 0, "typed_chars": 0, "scrolls": 0},
        "stats": {"fps": 0},
        "stdout": "",
        "stderr": "",
        "exit_code": 0,
        "duration_ms": 1000.0,
        "timed_out": False,
    }
    for extra in ({}, {"result_success": False}, {"result_success": "yes"}):
        _install_fake_run(monkeypatch, dict(base, **extra))
        h, _ = _host()
        res = asyncio.run(
            h.call("desktop_controller", {"code": "def run(api): pass\n"}, "no")
        )
        assert not res["isError"]
        assert "terminate" not in res
        assert res["details"]["success"] is False
        # Falls back to frames/duration when stats.fps is 0.
        assert res["details"]["fps"] == 4.0

    # Timeout/error outcomes never terminate even if a stale flag is present.
    failures = [
        dict(base, ok=False, status="timeout", timed_out=True, result_success=True, exit_code=None),
        dict(base, ok=False, status="error", error="boom", result_success=True, exit_code=1),
        dict(base, ok=False, status="stopped", error="stalled", result_success=True, exit_code=1),
    ]
    for outcome in failures:
        _install_fake_run(monkeypatch, outcome)
        h, _ = _host()
        res = asyncio.run(
            h.call("desktop_controller", {"code": "def run(api): pass\n"}, "fail")
        )
        assert res["isError"]
        assert "terminate" not in res
        assert res["details"]["success"] is False


# --------------------------------------------------------------- finish/success
def test_api_finish_success_validation_and_positional_compatibility():
    cfg = _config(seconds=10.0)
    api = script_runner.ControllerAPI(cfg, backend=_Backend(), capture=_Capture())
    try:
        assert api.result_success is False
        with pytest.raises(script_runner.ControllerFinished):
            api.finish("won", True)
        assert api.result_success is True
        assert api.finished_message == "won"
    finally:
        api.close()

    api2 = script_runner.ControllerAPI(cfg, backend=_Backend(), capture=_Capture())
    try:
        for bad in (1, 0, "true", None, [True]):
            with pytest.raises(ValueError, match="success must be a boolean"):
                api2.finish("won", bad)
            assert api2.result_success is False
        with pytest.raises(script_runner.ControllerFinished):
            api2.finish("done")
        assert api2.finished_message == "done"
        assert api2.result_success is False
    finally:
        api2.close()


def test_run_script_reports_result_success_only_for_explicit_finish_success():
    cfg = _config(seconds=10.0)

    def run(code):
        api = script_runner.ControllerAPI(cfg, backend=_Backend(), capture=_Capture())
        try:
            return script_runner._run_script(code, cfg, api=api)
        finally:
            api.close()

    won = run("def run(api):\n    api.finish('goal reached', success=True)\n")
    assert won["ok"] is True and won["status"] == "finished"
    assert won["result"] == "goal reached"
    assert won["result_success"] is True
    json.dumps(won, allow_nan=False)

    plain = run("def run(api):\n    api.finish('just finished')\n")
    assert plain["result_success"] is False

    returned = run("def run(api):\n    return 'done'\n")
    assert returned["ok"] is True and returned["status"] == "done"
    assert returned["result_success"] is False

    bad_type = run("def run(api):\n    api.finish('won', success=1)\n")
    assert bad_type["ok"] is False and bad_type["status"] == "error"
    assert "success must be a boolean" in bad_type["error"]
    assert bad_type["result_success"] is False

    errored = run("def run(api):\n    api.finish('won', success=True)\n    raise RuntimeError('no')\n")
    # finish raises immediately; trailing code never runs.
    assert errored["status"] == "finished" and errored["result_success"] is True

    wake = run(
        "def run(api):\n"
        "    api.checkpoint('half', {'n': 1}, wake=True)\n"
        "    raise RuntimeError('unreachable')\n"
    )
    assert wake["ok"] is True and wake["status"] == "finished"
    assert wake["result_success"] is False


def test_run_script_stopped_and_error_never_report_result_success():
    cfg = _config(seconds=10.0)
    api = script_runner.ControllerAPI(cfg, backend=_Backend(), capture=_Capture())
    try:
        api.request_stop("stopped by user")
        stopped = script_runner._run_script("def run(api):\n    api.grab()\n", cfg, api=api)
        assert stopped["ok"] is False and stopped["status"] == "stopped"
        assert stopped["result_success"] is False
    finally:
        api.close()
    err_api = script_runner.ControllerAPI(cfg, backend=_Backend(), capture=_Capture())
    try:
        err = script_runner._run_script("def run(api):\n    raise ValueError('x')\n", cfg, api=err_api)
        assert err["ok"] is False and err["result_success"] is False
    finally:
        err_api.close()


def test_worker_reports_result_success_and_long_seconds_config():
    async def main():
        await script_runner.close_controller_sessions()
        key = "test-w7-result-success"
        cfg = _config(worker_key=key, seconds=240.0)
        won = await script_runner.run_controller_subprocess(
            "def run(api):\n    api.finish('clear', True)\n", cfg, timeout_s=15.0
        )
        assert won["ok"] is True and won["status"] == "finished", won
        assert won["result"] == "clear"
        assert won["result_success"] is True
        assert won["duration_ms"] < 15_000
        json.dumps(won, allow_nan=False)

        plain = await script_runner.run_controller_subprocess(
            "def run(api):\n    api.finish('done')\n", cfg, timeout_s=15.0
        )
        assert plain["ok"] is True and plain["result_success"] is False

        returned = await script_runner.run_controller_subprocess(
            "def run(api):\n    return 'done'\n", cfg, timeout_s=15.0
        )
        assert returned["ok"] is True and returned["result_success"] is False

        errored = await script_runner.run_controller_subprocess(
            "def run(api):\n    api.finish('won', success=1)\n", cfg, timeout_s=15.0
        )
        assert errored["ok"] is False and errored["result_success"] is False
        await script_runner.close_controller_sessions(key)

    asyncio.run(main())


# -------------------------------------------------------- stall + long runs
def test_held_key_or_button_survives_static_and_no_input_stall_watchdogs():
    clock = [0.0]
    api = script_runner.ControllerAPI(
        _config(seconds=240.0),
        backend=_Backend(),
        capture=_Capture(),
        clock=lambda: clock[0],
    )
    try:
        clock[0] = 0.2
        api.key_down("right")
        clock[0] = 0.3
        api.grab()
        clock[0] = 1.0
        api.grab()
        # 7s static + held key: previously the 6s static-stall watchdog killed it.
        clock[0] = 7.5
        assert api.grab().shape == (720, 1280, 3)
        api.key_up("right")
        clock[0] = 7.6
        api.grab()
        # Once released and idle/static for >6s the watchdog fires again.
        clock[0] = 14.2
        with pytest.raises(script_runner.ControllerStopped, match="screen unchanged and no input"):
            api.grab()
    finally:
        api.close()

    clock2 = [0.0]
    held = script_runner.ControllerAPI(
        _config(seconds=240.0),
        backend=_Backend(),
        capture=_Capture(),
        clock=lambda: clock2[0],
    )
    try:
        clock2[0] = 0.1
        held.mouse_down(10, 10)
        clock2[0] = 0.2
        held.grab()
        clock2[0] = 7.0
        assert held.grab().shape == (720, 1280, 3)
        held.mouse_up()
        clock2[0] = 13.4
        with pytest.raises(script_runner.ControllerStopped, match="screen unchanged and no input"):
            held.grab()
    finally:
        held.close()

    # >30s with a held key is continuous input, not a dead controller.
    long_api = script_runner.ControllerAPI(
        _config(seconds=240.0), backend=_Backend(), capture=_Capture()
    )
    try:
        long_api.key_down("right")
        long_api._start -= 40.0
        long_api._last_input_at -= 31.0
        assert long_api.grab().shape == (720, 1280, 3)
        # Time limit still enforced, and 240s is allowed.
        long_api._start -= 210.0  # elapsed ~250s
        with pytest.raises(script_runner.ControllerStopped, match="time limit"):
            long_api.grab()
    finally:
        long_api.close()


# ----------------------------------------------------- pointer/key validation
def test_pointer_bounds_reject_out_of_frame_before_any_event_or_move():
    backend = _Backend()
    api = script_runner.ControllerAPI(
        _config(seconds=10.0), backend=backend, capture=_Capture()
    )
    try:
        bad_points = [
            (640, 750),
            (1280, 100),
            (100, 720),
            (-1, 10),
            (10, -0.5),
            (float("nan"), 10),
            (10, float("inf")),
            ("x", 10),
        ]
        for px, py in bad_points:
            calls = (
                lambda x=px, y=py: api.move(x, y),
                lambda x=px, y=py: api.click(x, y),
                lambda x=px, y=py: api.mouse_down(x, y),
                lambda x=px, y=py: api.mouse_up(x, y),
                lambda x=px, y=py: api.scroll(x, y, dy_lines=1),
                lambda x=px, y=py: api.drag(x, y, 10, 10, duration_ms=0),
                lambda x=px, y=py: api.drag(10, 10, x, y, duration_ms=0),
            )
            for call in calls:
                backend.events.clear()
                before_pos = api._mouse_pos
                before_counts = dict(api.counts)
                with pytest.raises(ValueError, match="outside the 1280x720 frame") as exc:
                    call()
                assert "use frame pixel coordinates" in str(exc.value)
                assert backend.events == []
                assert api._mouse_pos == before_pos
                assert api._held_buttons == {}
                assert api.counts == before_counts

        # A held button is not released/posted when mouse_up has bad coords.
        api.mouse_down(10, 10)
        backend.events.clear()
        with pytest.raises(ValueError, match="outside the 1280x720 frame"):
            api.mouse_up(1280, 10)
        assert backend.events == []
        assert "left" in api._held_buttons
        api.mouse_up()
        assert api._held_buttons == {}

        # In-frame points, including the last pixel and origin edges, still work.
        backend.events.clear()
        api.move(0, 0)
        api.click(1279, 719)
        api.mouse_down(1279, 0)
        api.mouse_up(1279, 0)
        api.drag(0, 0, 1279, 719, duration_ms=0)
        api.scroll(0, 719, dy_lines=1, dx_lines=1)
        assert backend.events
        move = next(ev for ev in backend.events if ev.kind == "mouse_move")
        assert (move.x, move.y) == (0.0, 0.0)
        downs = [ev for ev in backend.events if ev.kind == "mouse_down"]
        assert (downs[0].x, downs[0].y) == (1918.5, 1078.5)
        assert api.counts["mouse"] > 0
    finally:
        api.close()


def test_modifier_key_chords_press_and_hold_alt_tab_and_shift_w():
    backend = _Backend()
    api = script_runner.ControllerAPI(
        _config(seconds=10.0), backend=backend, capture=_Capture()
    )
    try:
        api.press("alt+tab", hold_ms=0)
        assert [(ev.kind, ev.key) for ev in backend.events] == [
            ("key_down", "option"),
            ("key_down", "tab"),
            ("key_up", "tab"),
            ("key_up", "option"),
        ]
        assert int(backend.events[0].flags) & 0x00080000
        assert int(backend.events[1].flags) & 0x00080000

        # Modifier order is normalized (modifiers first) for chords.
        backend.events.clear()
        api.press("w+shift", hold_ms=0)
        assert [(ev.kind, ev.key) for ev in backend.events] == [
            ("key_down", "shift"),
            ("key_down", "w"),
            ("key_up", "w"),
            ("key_up", "shift"),
        ]

        backend.events.clear()
        api.key_down("alt+tab")
        assert [(ev.kind, ev.key) for ev in backend.events] == [
            ("key_down", "option"),
            ("key_down", "tab"),
        ]
        assert all(int(ev.flags) & 0x00080000 for ev in backend.events)
        backend.events.clear()
        api.key_up("alt+tab")
        assert [(ev.kind, ev.key) for ev in backend.events] == [
            ("key_up", "tab"),
            ("key_up", "option"),
        ]
        assert api.stats()["held_keys"] == 0

        for bad in ("a+b", "ctrl+shift", "bogus+tab"):
            with pytest.raises(ValueError):
                api.press(bad, hold_ms=0)
    finally:
        api.close()


# ----------------------------------------------------------- grab(wait_ms=)
def test_grab_wait_ms_validation_and_shared_frame_fast_path():
    from airdrive.core.capture.shared import SharedFrameWriter

    writer = SharedFrameWriter.create(64, 48, slots=3)
    api = None
    try:
        writer.write(Image.new("RGB", (64, 48), (10, 20, 30)))
        cfg = _config(
            frame_width=64,
            frame_height=48,
            seconds=10.0,
            shared_frame_name=writer.name,
            frame_wait_s=0.25,
        )
        api = script_runner.ControllerAPI(cfg, backend=_Backend(), capture=_Capture())
        first = api.grab()
        assert first.shape == (48, 64, 3)
        assert first.flags.writeable is True
        assert tuple(int(v) for v in first[0, 0]) == (10, 20, 30)
        assert api.stats()["backend"] == "shared"

        # Default grab()/grab_roi() return the latest frame immediately and
        # ignore the configured legacy 250ms wait when no new seq exists.
        for call in (
            lambda: api.grab(),
            lambda: api.grab(wait_ms=0),
            lambda: api.grab(wait_ms=None),
            lambda: api.grab_roi(0, 0, 10, 10),
            lambda: api.grab_roi(0, 0, 10, 10, wait_ms=0),
        ):
            t0 = time.monotonic()
            frame = call()
            assert time.monotonic() - t0 < 0.12
        unchanged = api.grab()
        assert tuple(int(v) for v in unchanged[0, 0]) == (10, 20, 30)

        # After the writer publishes, default grab()/grab_roi() see it at once.
        writer.write(Image.new("RGB", (64, 48), (200, 10, 10)))
        latest = api.grab()
        assert tuple(int(v) for v in latest[0, 0]) == (200, 10, 10)
        latest_roi = api.grab_roi(0, 0, 10, 10)
        assert tuple(int(v) for v in latest_roi[0, 0]) == (200, 10, 10)

        def publish_later(color):
            time.sleep(0.06)
            writer.write(Image.new("RGB", (64, 48), color))

        # Explicit wait_ms waits for a newer sequence for grab() and grab_roi().
        for call in (
            lambda: api.grab(wait_ms=300),
            lambda: api.grab_roi(0, 0, 10, 10, wait_ms=300),
        ):
            thread = threading.Thread(target=publish_later, args=((20, 210, 40),))
            thread.start()
            t0 = time.monotonic()
            waited = call()
            elapsed = time.monotonic() - t0
            thread.join()
            assert tuple(int(v) for v in waited[0, 0]) == (20, 210, 40)
            assert elapsed >= 0.03, elapsed

        # copy=False still works and latest frame flags are preserved.
        view = api.grab(copy=False)
        assert tuple(int(v) for v in view[0, 0]) == (20, 210, 40)
        roi_view = api.grab_roi(0, 0, 8, 8, copy=False)
        assert tuple(int(v) for v in roi_view[0, 0]) == (20, 210, 40)

        for bad in (-1, "x", float("nan"), float("inf")):
            with pytest.raises(ValueError, match="wait_ms"):
                api.grab(wait_ms=bad)
            with pytest.raises(ValueError, match="wait_ms"):
                api.grab_roi(0, 0, 8, 8, wait_ms=bad)
    finally:
        if api is not None:
            api.close()
        writer.close()


def test_grab_roi_16x_loop_is_milliseconds_on_1280x720_shared_frame():
    from airdrive.core.capture.shared import SharedFrameWriter

    writer = SharedFrameWriter.create(1280, 720, slots=3)
    api = None
    try:
        writer.write(Image.new("RGB", (1280, 720), (12, 34, 56)))
        api = script_runner.ControllerAPI(
            _config(
                seconds=10.0,
                shared_frame_name=writer.name,
                frame_wait_s=0.25,
            ),
            backend=_Backend(),
            capture=_Capture(),
        )
        api.grab_roi(0, 0, 640, 360)  # attach + warm-up
        t0 = time.monotonic()
        for _ in range(16):
            roi = api.grab_roi(100, 100, 700, 500)
        elapsed = time.monotonic() - t0
        assert roi.shape == (400, 600, 3)
        assert tuple(int(v) for v in roi[0, 0]) == (12, 34, 56)
        # Old default waited up to 40ms per call (~640ms for 16 calls).
        assert elapsed < 0.35, f"16x grab_roi took {elapsed:.3f}s"
    finally:
        if api is not None:
            api.close()
        writer.close()


# ------------------------------------------------ generic perception/planning
def test_hsv_mask_primary_ranges_wrap_region_and_validation():
    frame = np.zeros((8, 12, 3), dtype=np.uint8)
    frame[0, 0] = (255, 0, 0)       # red
    frame[0, 1] = (255, 255, 0)     # yellow (60)
    frame[0, 2] = (0, 255, 0)       # green (120)
    frame[0, 3] = (0, 255, 255)     # cyan (180)
    frame[0, 4] = (0, 0, 255)       # blue (240)
    frame[0, 5] = (255, 0, 255)     # magenta (300)
    frame[0, 6] = (100, 0, 0)       # dark red: v=100
    frame[0, 7] = (255, 170, 170)   # pink: s=85
    frame[0, 8] = (255, 255, 255)   # white: s=0
    frame[0, 9] = (0, 0, 0)         # black
    before = frame.copy()

    red = vision_kit.hsv_mask(frame, (350, 120, 120), (10, 255, 255))
    assert red.dtype == np.bool_ and red.shape == (8, 12)
    assert red[0, 0] and not red[0, 1] and not red[0, 6] and not red[0, 7]
    assert int(red.sum()) == 1
    assert vision_kit.hsv_mask(frame, (0, 120, 120), (10, 255, 255))[0, 0]

    expected = {
        1: ((50, 100, 100), (70, 255, 255)),
        2: ((110, 100, 100), (130, 255, 255)),
        3: ((170, 100, 100), (190, 255, 255)),
        4: ((230, 100, 100), (250, 255, 255)),
        5: ((290, 100, 100), (310, 255, 255)),
    }
    for x, (lo, hi) in expected.items():
        mask = vision_kit.hsv_mask(frame, lo, hi)
        assert mask[0, x] and int(mask.sum()) == 1, (x, mask)

    # Region crops the result mask to region-local coordinates.
    sub = vision_kit.hsv_mask(frame, (350, 120, 120), (10, 255, 255), region=(0, 0, 4, 2))
    assert sub.shape == (2, 4) and sub[0, 0] and int(sub.sum()) == 1
    empty = vision_kit.hsv_mask(frame, (0, 0, 0), (360, 255, 255), region=(20, 20, 30, 30))
    assert empty.shape == (0, 0) and not empty.any()
    # Low S/V ranges are checked inclusively.
    pink = vision_kit.hsv_mask(frame, (330, 80, 120), (20, 100, 255))
    assert pink[0, 7] and not pink[0, 0]
    # Reversed S/V ranges are empty; gray/black are handled (H=0, S=0).
    assert not vision_kit.hsv_mask(frame, (0, 200, 0), (360, 100, 255)).any()
    gray = vision_kit.hsv_mask(frame, (0, 0, 0), (10, 0, 255))
    assert gray[0, 9] and gray[0, 8] and not gray[0, 0]
    # Achromatic pixels have hue 0: excluded when hue 0 is outside the range,
    # and black (saturation 0) is excluded whenever low S > 0.
    no_red = vision_kit.hsv_mask(frame, (10, 0, 0), (350, 255, 255))
    assert not no_red[0, 9] and not no_red[0, 8] and not no_red[0, 6]
    assert not no_red[0, 0] and no_red[0, 2]
    high_sat = vision_kit.hsv_mask(frame, (0, 200, 0), (360, 255, 255))
    assert high_sat[0, 0] and not high_sat[0, 7] and not high_sat[0, 8]
    assert not high_sat[0, 9] and high_sat[0, 6]

    # Non-uint8 input takes the float path with the same result.
    f32 = frame.astype(np.float32)
    assert np.array_equal(
        vision_kit.hsv_mask(f32, (350, 120, 120), (10, 255, 255)), red
    )
    np.testing.assert_array_equal(frame, before)

    for bad_frame in (np.zeros((4, 4), dtype=np.uint8), np.zeros((4, 4, 2), dtype=np.uint8)):
        with pytest.raises(ValueError, match="HxWx3"):
            vision_kit.hsv_mask(bad_frame, (0, 0, 0), (360, 255, 255))
    for bad_lo, bad_hi in (
        ((1, 2), (0, 0, 0)),
        ((0, 0, 0), (0, 0, 1, 2)),
        ("abc", (0, 0, 0)),
        ((0, float("nan"), 0), (360, 255, 255)),
    ):
        with pytest.raises(ValueError):
            vision_kit.hsv_mask(frame, bad_lo, bad_hi)


def test_mask_grid_fractions_thresholds_clipping_and_json_safe():
    mask = np.zeros((4, 6), dtype=bool)
    mask[0:2, 0:3] = True
    mask[2:4, 4:6] = True
    before = mask.copy()

    frac = vision_kit.mask_grid(mask, (0, 0, 6, 4), 2, 2)
    assert frac[0] == [1.0, 0.0]
    assert frac[1][0] == 0.0
    assert frac[1][1] == pytest.approx(4 / 6)
    assert isinstance(frac, list) and isinstance(frac[0], list)
    assert all(isinstance(v, float) for row in frac for v in row)
    json.loads(json.dumps(frac, allow_nan=False))

    binary = vision_kit.mask_grid(mask, (0, 0, 6, 4), 2, 2, threshold=0.5)
    assert binary == [[True, False], [False, True]]
    assert all(isinstance(v, bool) for row in binary for v in row)
    json.loads(json.dumps(binary, allow_nan=False))
    assert vision_kit.mask_grid(mask, (0, 0, 6, 4), 2, 2, threshold=1.0) == [
        [True, False],
        [False, False],
    ]

    # rect None uses the full mask; int/uint8 masks are accepted as nonzero.
    full = vision_kit.mask_grid(mask, None, 2, 2)
    assert full[0] == [1.0, 0.0] and full[1][0] == 0.0
    assert full[1][1] == pytest.approx(4 / 6)
    weighted = mask.astype(np.uint8) * 255
    assert vision_kit.mask_grid(weighted, None, 2, 2) == full
    np.testing.assert_array_equal(mask, before)

    # Clipped / empty rects return zeros of the requested shape.
    clipped = vision_kit.mask_grid(mask, (-10, -10, 3, 2), 1, 1)
    assert clipped == [[1.0]]
    outside = vision_kit.mask_grid(mask, (50, 50, 60, 60), 2, 2)
    assert outside == [[0.0, 0.0], [0.0, 0.0]]

    with pytest.raises(ValueError):
        vision_kit.mask_grid(np.zeros((4, 4)), (0, 0, 4, 4), 0, 2)
    with pytest.raises(ValueError, match="too large"):
        vision_kit.mask_grid(mask, None, 10**6, 10**6)
    for bad_th in (-0.1, 1.5, "x", float("nan")):
        with pytest.raises(ValueError, match="threshold"):
            vision_kit.mask_grid(mask, None, 2, 2, threshold=bad_th)
    with pytest.raises(ValueError, match="2-D"):
        vision_kit.mask_grid(np.zeros((4, 4, 3), dtype=bool), None, 2, 2)


def test_bfs_distances_nearest_and_errors():
    blocked = [
        [False, False, False],
        [False, True, False],
        [False, False, False],
    ]
    original = [row[:] for row in blocked]
    d = vision_kit.bfs_distances((0, 0), blocked)
    assert d == [0, 1, 2, 1, -1, 3, 2, 3, 4]
    assert all(isinstance(v, int) for v in d)
    json.loads(json.dumps(d))
    assert blocked == original

    # Single pair, list of pairs, duplicates and blocked starts are normalized.
    assert vision_kit.bfs_distances([(0, 0)], blocked) == d
    assert vision_kit.bfs_distances([(0, 0), (0, 0)], blocked) == d
    multi = vision_kit.bfs_distances([(0, 0), (2, 0)], blocked)
    assert multi == [0, 1, 0, 1, -1, 1, 2, 3, 2]
    assert vision_kit.bfs_distances((1, 1), blocked) == [-1] * 9
    assert vision_kit.bfs_distances([], blocked) == [-1] * 9
    assert vision_kit.bfs_distances((0, 0), blocked, max_dist=1) == [
        0, 1, -1, 1, -1, -1, -1, -1, -1
    ]

    # Callable blocked(y, x) matches api.bfs idiom.
    dist_cb = vision_kit.bfs_distances((0, 0), lambda y, x: y == 0 and x == 1, 2, 2)
    assert dist_cb == [0, -1, 1, 2]

    near = vision_kit.nearest((0, 0), [(2, 2), (2, 0)], blocked)
    assert near == {"target": (2, 0), "distance": 2}
    assert vision_kit.nearest((0, 0), [(2, 2)], blocked) == {
        "target": (2, 2),
        "distance": 4,
    }
    assert vision_kit.nearest((0, 0), [(1, 1)], blocked) is None
    assert vision_kit.nearest((0, 0), [], blocked) is None
    json.loads(json.dumps(near))
    assert blocked == original

    with pytest.raises(ValueError, match="width and height"):
        vision_kit.bfs_distances((0, 0), lambda y, x: False)
    with pytest.raises(ValueError, match="shape"):
        vision_kit.bfs_distances((0, 0), np.zeros((2, 2), dtype=bool), width=3, height=2)
    with pytest.raises(ValueError, match="outside grid"):
        vision_kit.bfs_distances((5, 0), blocked)
    with pytest.raises(ValueError, match="integers"):
        vision_kit.bfs_distances((True, 0), blocked)
    with pytest.raises(ValueError, match="non-negative integer"):
        vision_kit.bfs_distances((0, 0), blocked, max_dist=-1)
    with pytest.raises(ValueError, match="non-negative integer"):
        vision_kit.bfs_distances((0, 0), blocked, max_dist=1.5)
    with pytest.raises(ValueError, match="too large"):
        vision_kit.bfs_distances((0, 0), np.zeros((129, 128), dtype=bool))
    # 128x128 (16384 cells) is allowed and fast.
    full = vision_kit.bfs_distances((0, 0), np.zeros((128, 128), dtype=bool))
    assert len(full) == 128 * 128 and full[-1] == 254


def test_maze_step_safe_target_power_frightened_and_ties():
    # Safe nearest target on an open bordered board.
    board = np.zeros((8, 12), dtype=bool)
    board[0, :] = board[-1, :] = True
    board[:, 0] = board[:, -1] = True
    res = vision_kit.maze_step((1, 1), [(3, 1), (1, 5)], [(10, 7)], board)
    assert res["kind"] == "target" and res["safe"] is True
    assert res["target"] == [3, 1] and res["step"] == [2, 1]
    assert res["dist"] == 2 and res["danger"] > res["dist"] + 1
    assert isinstance(res["danger"], float) and math.isfinite(res["danger"])
    json.dumps(res, allow_nan=False)

    # Enemy-adjacent target is rejected; the other target is safe.
    corridor = np.zeros((1, 7), dtype=int)
    avoid = vision_kit.maze_step((2, 0), [(0, 0), (4, 0)], [(5, 0)], corridor)
    assert avoid["kind"] == "target" and avoid["target"] == [0, 0]
    assert avoid["step"] == [1, 0] and avoid["safe"] is True

    # Equal-distance targets: prefer the safest first neighbor.
    open5 = np.zeros((5, 5), dtype=bool)
    tie = vision_kit.maze_step(
        (2, 2), [(1, 2), (3, 2)], [(0, 0)], open5, margin=0.5
    )
    assert tie["kind"] == "target"
    assert tie["target"] == [3, 2] and tie["step"] == [3, 2]

    # Close enemy: prefer a reachable safe power cell over a safe dot.
    power = vision_kit.maze_step(
        (4, 4), [(4, 3)], [(4, 6)], np.zeros((9, 9), dtype=bool), power=[(1, 4)]
    )
    assert power["kind"] == "power" and power["safe"] is True
    assert power["target"] == [1, 4] and power["step"] == [3, 4]

    # Frightened enemy is ignored as a threat (target next to it is safe).
    fright = vision_kit.maze_step(
        (1, 0),
        [(3, 0)],
        [{"pos": (4, 0), "frightened": True, "speed": 0.95}],
        corridor,
    )
    assert fright["kind"] == "target" and fright["target"] == [3, 0]
    assert fright["step"] == [2, 0]
    active = vision_kit.maze_step(
        (1, 0),
        [(3, 0)],
        [{"pos": (4, 0), "frightened": False, "speed": 0.95}],
        corridor,
    )
    assert active["kind"] == "flee"

    # Per-enemy speed overrides speed_ratio.
    slow = vision_kit.maze_step(
        (2, 0), [(0, 0)], [{"pos": (5, 0), "speed": 0.5}], corridor
    )
    assert slow["kind"] == "target" and slow["target"] == [0, 0]
    fast = vision_kit.maze_step(
        (2, 0), [(0, 0)], [{"pos": (5, 0), "speed": 6.0}], corridor
    )
    assert fast["kind"] == "flee" and fast["safe"] is False


def test_maze_step_flee_no_moves_unreachable_and_dead_end_preference():
    corridor = np.zeros((1, 7), dtype=int)
    flee = vision_kit.maze_step((1, 0), [(5, 0)], [(3, 0)], corridor)
    assert flee["kind"] == "flee" and flee["safe"] is False
    assert flee["step"] == [0, 0] and flee["target"] == [0, 0]
    assert flee["dist"] == 1
    assert flee["step"] != [1, 0]
    json.dumps(flee, allow_nan=False)

    # No reachable moves (boxed in): no step into a blocked cell.
    boxed = np.ones((3, 3), dtype=bool)
    boxed[1, 1] = False
    stuck = vision_kit.maze_step((1, 1), [(0, 0)], [(2, 2)], boxed)
    assert stuck["kind"] == "none" and stuck["step"] is None
    assert stuck["target"] is None and "no reachable moves" in stuck["reason"]
    json.dumps(stuck, allow_nan=False)

    # Unreachable/blocked targets with no enemies -> clean none result.
    walled = np.zeros((5, 5), dtype=bool)
    walled[:, 2] = True
    unreachable = vision_kit.maze_step((1, 2), [(4, 2)], [], walled)
    assert unreachable["kind"] == "none" and unreachable["step"] is None
    assert unreachable["target"] is None
    assert unreachable["danger"] == 0.0
    blocked_target_grid = np.zeros((3, 5), dtype=bool)
    blocked_target_grid[1, 2] = True
    blocked_target = vision_kit.maze_step(
        (1, 1), [(2, 1)], [], blocked_target_grid
    )
    assert blocked_target["kind"] == "none" and blocked_target["step"] is None

    # Same distance: prefer a non-dead-end target over a 1-exit cul-de-sac.
    grid = np.zeros((7, 7), dtype=bool)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = True
    grid[2, 1] = True  # (1,1) then only has neighbor (2,1): dead-end
    dead = vision_kit.maze_step((2, 2), [(1, 1), (4, 3)], [(6, 6)], grid)
    assert dead["kind"] == "target" and dead["target"] == [4, 3]
    assert dead["step"] == [2, 3]
    json.dumps(dead, allow_nan=False)


def test_maze_step_validation_bounds_and_json_safety():
    corridor = np.zeros((1, 7), dtype=int)
    with pytest.raises(ValueError):
        vision_kit.maze_step((0, 0), [], [], [[0, 0], [0]])
    with pytest.raises(ValueError, match="2D"):
        vision_kit.maze_step((0, 0), [], [], [0, 0])
    with pytest.raises(ValueError, match="too large"):
        vision_kit.maze_step((0, 0), [], [], np.zeros((129, 128), dtype=bool))
    with pytest.raises(ValueError, match="too large"):
        vision_kit.maze_step((0, 0), [], [], np.zeros((10, 11), dtype=bool), max_cells=100)
    with pytest.raises(ValueError, match="max_cells"):
        vision_kit.maze_step((0, 0), [], [], corridor, max_cells=0)
    with pytest.raises(ValueError, match="max_cells"):
        vision_kit.maze_step((0, 0), [], [], corridor, max_cells=10.5)
    with pytest.raises(ValueError, match="outside grid"):
        vision_kit.maze_step((9, 0), [], [], corridor)
    with pytest.raises(ValueError, match="outside grid"):
        vision_kit.maze_step((0, 0), [(8, 0)], [], corridor)
    with pytest.raises(ValueError, match="outside grid"):
        vision_kit.maze_step((0, 0), [], [{"pos": (0, 2)}], corridor)
    with pytest.raises(ValueError, match="pos"):
        vision_kit.maze_step((0, 0), [], [{"frightened": True}], corridor)
    with pytest.raises(ValueError, match="speed"):
        vision_kit.maze_step((0, 0), [], [{"pos": (1, 0), "speed": -1}], corridor)
    with pytest.raises(ValueError, match="frightened"):
        vision_kit.maze_step((0, 0), [], [{"pos": (1, 0), "frightened": 1}], corridor)
    with pytest.raises(ValueError, match="speed_ratio"):
        vision_kit.maze_step((0, 0), [], [], corridor, speed_ratio=-0.1)
    with pytest.raises(ValueError, match="speed_ratio"):
        vision_kit.maze_step((0, 0), [], [], corridor, speed_ratio=float("nan"))
    with pytest.raises(ValueError, match="margin"):
        vision_kit.maze_step((0, 0), [], [], corridor, margin=-1)
    with pytest.raises(ValueError, match="margin"):
        vision_kit.maze_step((0, 0), [], [], corridor, margin=True)

    for result in (
        vision_kit.maze_step((2, 0), [(0, 0)], [], corridor),
        vision_kit.maze_step((1, 0), [], [(3, 0)], corridor),
        vision_kit.maze_step((1, 0), [(5, 0)], [(3, 0)], corridor),
        vision_kit.maze_step((1, 1), [], [], np.ones((3, 3), dtype=bool)),
    ):
        json.dumps(result, allow_nan=False)
        assert set(result) == {"step", "target", "kind", "safe", "dist", "danger", "reason"}
        assert isinstance(result["safe"], bool)
        assert isinstance(result["dist"], int) and result["dist"] >= 0
        assert isinstance(result["danger"], float) and math.isfinite(result["danger"])
        assert isinstance(result["reason"], str) and result["reason"]
        assert result["kind"] in {"target", "power", "flee", "none"}
        if result["step"] is not None:
            assert isinstance(result["step"], list)
            assert all(isinstance(v, int) for v in result["step"])
        if result["target"] is not None:
            assert isinstance(result["target"], list)
            assert all(isinstance(v, int) for v in result["target"])
        for cell in (result["step"], result["target"]):
            if cell is not None:
                x, y = cell
                assert 0 <= x < corridor.shape[1] and 0 <= y < corridor.shape[0]


def test_maze_step_128x128_perf_sanity():
    grid = np.zeros((128, 128), dtype=bool)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = True
    for y in range(10, 118, 10):
        grid[y, 20:108] = True
    targets = [(120, 120), (2, 120), (120, 2), (64, 64)]
    enemies = [(100, 100), (60, 20)]
    vision_kit.maze_step((2, 2), targets, enemies, grid)  # warm-up
    best = float("inf")
    result = None
    for _ in range(3):
        start = time.perf_counter()
        result = vision_kit.maze_step((2, 2), targets, enemies, grid)
        best = min(best, time.perf_counter() - start)
    assert result is not None and result["step"] is not None
    json.dumps(result, allow_nan=False)
    assert best < 1.5, f"128x128 maze_step too slow: {best:.3f}s"


def test_new_primitives_are_exposed_through_controller_facade():
    for name in ("hsv_mask", "mask_grid", "bfs_distances", "nearest", "maze_step"):
        assert name in script_runner._PUBLIC_API_ATTRS

    cfg = _config(seconds=10.0)
    api = script_runner.ControllerAPI(cfg, backend=_Backend(), capture=_Capture())
    code = (
        "import numpy as np\n"
        "def run(api):\n"
        "    f = np.zeros((40, 60, 3), dtype=np.uint8)\n"
        "    f[0:20, 0:30] = (255, 0, 0)\n"
        "    mask = api.hsv_mask(f, (350, 100, 100), (10, 255, 255))\n"
        "    grid = api.mask_grid(mask, (0, 0, 60, 40), 2, 2)\n"
        "    d = api.bfs_distances((0, 0), [[False, True], [False, False]])\n"
        "    n = api.nearest((0, 0), [(1, 1)], [[False, False], [False, False]])\n"
        "    return '%d|%.1f|%s|%d' % (int(mask.sum()), grid[0][0], d, n['distance'])\n"
    )
    try:
        out = script_runner._run_script(code, cfg, api=api)
    finally:
        api.close()
    assert out["ok"] is True, out
    assert out["result"] == "600|1.0|[0, -1, 1, 2]|2"

    cfg2 = _config(seconds=10.0)
    api2 = script_runner.ControllerAPI(cfg2, backend=_Backend(), capture=_Capture())
    code2 = (
        "def run(api):\n"
        "    r = api.maze_step((0, 0), [(2, 0)], [], [[False, False, False]])\n"
        "    return '%s|%s|%s' % (r['kind'], r['step'], r['target'])\n"
    )
    try:
        out2 = script_runner._run_script(code2, cfg2, api=api2)
    finally:
        api2.close()
    assert out2["ok"] is True, out2
    assert out2["result"] == "target|[1, 0]|[2, 0]"


# --------------------------------------------------------------- performance
def test_perf_1280x720_hsv_mask_grid_and_small_bfs_loop():
    rng = np.random.default_rng(11)
    frame = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    blocked = np.zeros((32, 32), dtype=bool)
    blocked[12:22, 16] = True
    # Warm imports/LUT paths so timing reflects the loop itself.
    vision_kit.hsv_mask(frame[:8, :8], (80, 100, 80), (140, 255, 255))
    vision_kit.mask_grid(np.zeros((8, 8), dtype=bool), (0, 0, 8, 8), 2, 2)
    vision_kit.bfs_distances((0, 0), blocked)

    best = float("inf")
    mask = None
    grid = None
    dist = None
    for _ in range(3):
        start = time.perf_counter()
        mask = vision_kit.hsv_mask(frame, (80, 100, 80), (140, 255, 255))
        grid = vision_kit.mask_grid(mask, (0, 0, 1280, 720), 32, 32, threshold=0.05)
        dist = vision_kit.bfs_distances((0, 0), blocked)
        best = min(best, time.perf_counter() - start)
    assert mask.shape == (720, 1280) and mask.dtype == np.bool_
    assert int(mask.sum()) > 1000
    assert len(grid) == 32 and len(grid[0]) == 32
    assert any(any(row) for row in grid)
    assert len(dist) == 1024 and dist[0] == 0 and dist[-1] >= 0
    # Realistic warm timings: integer/banded HSV ~8-18ms on 1280x720 (random
    # uint8 or a resized real screenshot), mask_grid+BFS ~2-4ms. Keep a
    # generous bound so loaded CI does not flake; it catches per-pixel Python.
    assert best < 1.5, f"1280x720 perception+BFS loop too slow: {best:.3f}s"

    # mask_grid + BFS alone should be far cheaper than one HSV pass.
    start = time.perf_counter()
    for _ in range(20):
        vision_kit.mask_grid(mask, (0, 0, 1280, 720), 32, 32, threshold=0.05)
        vision_kit.bfs_distances((0, 0), blocked)
    assert time.perf_counter() - start < 1.0
