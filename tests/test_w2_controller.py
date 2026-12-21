"""Local screen+input controller runtime tests (no live input)."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import airdrive.script_runner as script_runner
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.pi_tools import PiToolHost


class _Backend:
    def __init__(self):
        self.events = []

    def post(self, event):
        self.events.append(event)


class _Capture:
    def __init__(self):
        self.calls = 0
        self.closed = False

    def grab_fresh(self, display, max_edge=0):
        self.calls += 1
        return Image.new("RGB", (1280, 720), (12, 34, 56))

    def close(self):
        self.closed = True


def _config(**extra):
    cfg = {
        "frame_width": 1280,
        "frame_height": 720,
        "seconds": 10.0,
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
    cfg.update(extra)
    return cfg


def test_bridge_and_catalog_expose_controller_and_cheap_models():
    root = Path(__file__).resolve().parents[1]
    source = (root / "airdrive" / "pi_runtime" / "bridge.mjs").read_text(encoding="utf-8")
    assert 'name: "desktop_controller"' in source
    assert "api.grab()" in source and "api.press(key" in source
    assert "shared live screen frames" in source
    assert "auto-stopped as stalled" in source
    assert "10-15s run" in source
    assert "api.find_color" in source and "api.bfs" in source
    from airdrive.llm import PLANNER_MODELS, normalize_planner_model

    assert "hy4-flash" in PLANNER_MODELS
    assert "deepseek-v4.1-flash" in PLANNER_MODELS
    assert normalize_planner_model("hy4 flash") == "hy4-flash"
    assert normalize_planner_model("deepseek-v4.1") == "deepseek-v4.1-flash"
    assert normalize_planner_model("deepseek") == "deepseek-v4.1-flash"


def test_controller_validation_allows_imaging_and_blocks_escape_paths():
    valid = (
        "from __future__ import annotations\n"
        "import numpy as np\n"
        "from PIL import Image, ImageChops\n"
        "def run(api):\n"
        "    frame = api.grab()\n"
        "    api.log(frame.shape)\n"
    )
    assert script_runner.validate_controller_code(valid) == valid

    blocked = [
        "import os\ndef run(api): pass\n",
        "import socket\ndef run(api): pass\n",
        "from pathlib import Path\ndef run(api): pass\n",
        "def run(api): open('x', 'w')\n",
        "def run(api): eval('1')\n",
        "def run(api): api.__class__\n",
        "async def run(api): pass\n",
        "def run(api): pass\n" + "x = 1\n" * 2000,
    ]
    for code in blocked:
        with pytest.raises(script_runner.ControllerValidationError):
            script_runner.validate_controller_code(code)


def test_controller_validation_allows_frame_wait_and_held_input_methods():
    valid = (
        "import numpy as np\n"
        "def run(api):\n"
        "    frame = api.next_frame(timeout_ms=50)\n"
        "    prev = api.grab()\n"
        "    frame, changed = api.wait_change(prev, region=(0, 0, 10, 10), threshold=12, timeout_ms=50)\n"
        "    api.key_down('right')\n"
        "    api.key_up('right')\n"
        "    api.release_keys()\n"
        "    api.mouse_down(10, 10, button='left')\n"
        "    api.mouse_up()\n"
        "    api.move(10, 10, duration_ms=32)\n"
        "    return changed\n"
    )
    assert script_runner.validate_controller_code(valid) == valid
    for name in (
        "next_frame",
        "wait_change",
        "key_down",
        "key_up",
        "release_keys",
        "mouse_down",
        "mouse_up",
    ):
        assert name in script_runner._PUBLIC_API_ATTRS


def test_controller_preflight_rejects_missing_imports_before_running():
    with pytest.raises(script_runner.ControllerValidationError, match="undefined name 'np'"):
        script_runner.validate_controller_code(
            "import math\ndef run(api):\n    return np.zeros(3)\n"
        )
    with pytest.raises(script_runner.ControllerValidationError, match="undefined name 'helper'"):
        script_runner.validate_controller_code(
            "import numpy as np\ndef run(api):\n    return helper(1)\n"
        )
    with pytest.raises(script_runner.ControllerValidationError, match="SyntaxError at line 1"):
        script_runner.validate_controller_code("def run(api)\n    return 1\n")


def test_controller_api_grab_and_input_mapping():
    cfg = _config()
    backend = _Backend()
    capture = _Capture()
    api = script_runner.ControllerAPI(cfg, backend=backend, capture=capture)
    try:
        frame = api.grab()
        assert frame.shape == (720, 1280, 3)
        assert tuple(int(v) for v in frame[0, 0]) == (12, 34, 56)
        assert api.counts["frames"] == 1

        # 1280x720 screenshot pixel -> 1920x1080 display pixel (1.5x).
        api.move(640, 360)
        move = backend.events[-1]
        assert (move.kind, move.x, move.y) == ("mouse_move", 960.0, 540.0)

        api.click(640, 360)
        assert [ev.kind for ev in backend.events[-2:]] == ["mouse_down", "mouse_up"]
        assert (backend.events[-2].x, backend.events[-2].y) == (960.0, 540.0)

        api.scroll(640, 360, dy_lines=2, dx_lines=0)
        scroll = backend.events[-1]
        assert (scroll.kind, scroll.dx, scroll.dy) == ("scroll", 0, -2)
        assert api.counts["scrolls"] == 1

        api.press("right", hold_ms=3)
        assert [ev.kind for ev in backend.events[-2:]] == ["key_down", "key_up"]
        assert [ev.key for ev in backend.events[-2:]] == ["right", "right"]
        api.press("shift+w", hold_ms=3)
        keys = [(ev.kind, ev.key) for ev in backend.events[-4:]]
        assert keys == [
            ("key_down", "shift"),
            ("key_down", "w"),
            ("key_up", "w"),
            ("key_up", "shift"),
        ]
        with pytest.raises(ValueError):
            api.press("ctrl+w")

        api.type_text("ab")
        assert backend.events[-1].kind == "unicode"
        assert backend.events[-1].text == "ab"
        assert api.counts["typed_chars"] == 2

        before = len(backend.events)
        api.drag(0, 0, 1280, 720, duration_ms=40)
        drag_events = backend.events[before:]
        assert drag_events[0].kind == "mouse_move"
        assert drag_events[1].kind == "mouse_down"
        assert drag_events[-1].kind == "mouse_up"
        assert (drag_events[-1].x, drag_events[-1].y) == (1920.0, 1080.0)
        assert any(ev.kind == "mouse_drag" for ev in drag_events)
        assert api.counts["keys"] == 2 and api.counts["mouse"] >= 3
    finally:
        api.close()


def test_controller_script_finish_logs_and_reports_errors():
    cfg = _config()
    backend = _Backend()
    capture = _Capture()
    api = script_runner.ControllerAPI(cfg, backend=backend, capture=capture)
    res = script_runner._run_script(
        "def run(api):\n"
        "    api.log('starting')\n"
        "    api.finish('reached goal')\n",
        cfg,
        api=api,
    )
    assert res["ok"] is True and res["status"] == "finished"
    assert res["result"] == "reached goal"
    assert "starting" in res["logs"]

    err_api = script_runner.ControllerAPI(cfg, backend=backend, capture=capture)
    err = script_runner._run_script(
        "def run(api):\n    raise ValueError('boom')\n",
        cfg,
        api=err_api,
    )
    assert err["ok"] is False and err["status"] == "error"
    assert "ValueError: boom" in err["error"]

    missing = script_runner.ControllerAPI(cfg, backend=backend, capture=capture)
    no_run = script_runner._run_script("x = 1\n", cfg, api=missing)
    assert no_run["ok"] is False and "must define def run(api)" in no_run["error"]


def test_controller_refuses_keyboard_input_while_airdrive_has_focus(monkeypatch):
    monkeypatch.setattr(script_runner, "_foreground_pid", lambda: 4242)
    api = script_runner.ControllerAPI(_config(owner_pid=4242), backend=_Backend(), capture=_Capture())
    with pytest.raises(RuntimeError, match="AirDrive's own window has keyboard focus"):
        api.press("right")
    with pytest.raises(RuntimeError, match="AirDrive's own window has keyboard focus"):
        api.type_text("hello")
    # Clicking/focusing the target app is still allowed; only keyboard input is guarded.
    api.click(10, 10)


def test_controller_refuses_pointer_input_over_airdrive_window(monkeypatch):
    monkeypatch.setattr(
        script_runner,
        "point_is_own_window",
        lambda x, y, pid: int(pid) == 4242 and abs(float(x) - 960.0) < 1 and abs(float(y) - 540.0) < 1,
    )
    backend = _Backend()
    api = script_runner.ControllerAPI(_config(owner_pid=4242), backend=backend, capture=_Capture())
    for call in (
        lambda: api.move(640, 360),
        lambda: api.click(640, 360),
        lambda: api.scroll(640, 360, dy_lines=1),
        lambda: api.drag(640, 360, 10, 10, duration_ms=10),
    ):
        with pytest.raises(RuntimeError, match="AirDrive's own window"):
            call()
    assert backend.events == []
    # Outside AirDrive's own window input still reaches the backend.
    api.click(10, 10)
    assert backend.events


def test_controller_stall_watchdog_stops_idle_long_run():
    api = script_runner.ControllerAPI(
        _config(seconds=90.0), backend=_Backend(), capture=_Capture()
    )
    api.press("right", hold_ms=0)
    api._start -= 40.0
    api._last_input_at -= 31.0
    with pytest.raises(script_runner.ControllerStopped, match="controller stalled"):
        api.grab()

    # No earlier input at all is treated as observation, not a stall.
    observer = script_runner.ControllerAPI(
        _config(seconds=90.0), backend=_Backend(), capture=_Capture()
    )
    observer._start -= 40.0
    assert observer.grab().shape == (720, 1280, 3)

    # Short calls never trigger the long-call stall watchdog.
    short = script_runner.ControllerAPI(
        _config(seconds=20.0), backend=_Backend(), capture=_Capture()
    )
    short.press("right", hold_ms=0)
    short._start -= 15.0
    short._last_input_at -= 15.0
    assert short.grab().shape == (720, 1280, 3)


def test_controller_stop_file_aborts_api_calls(tmp_path):
    stop = tmp_path / "stop"
    stop.write_text("stop", encoding="utf-8")
    api = script_runner.ControllerAPI(
        _config(stop_file=str(stop)),
        backend=_Backend(),
        capture=_Capture(),
    )
    assert api.stop_requested is True
    with pytest.raises(script_runner.ControllerStopped):
        api.grab()
    with pytest.raises(script_runner.ControllerStopped):
        api.press("right")


def test_controller_subprocess_is_headless_on_windows():
    import subprocess
    import sys

    if sys.platform != "win32":
        pytest.skip("Windows creation flags only")
    opts = script_runner._hidden_process_options()
    assert opts.get("creationflags", 0) & int(subprocess.CREATE_NO_WINDOW)
    startup = opts.get("startupinfo")
    assert startup is not None
    assert startup.dwFlags & int(subprocess.STARTF_USESHOWWINDOW)
    assert startup.wShowWindow == int(subprocess.SW_HIDE)


def test_controller_subprocess_runs_clean_script():
    code = "def run(api):\n    api.log('child ok')\n    return 'done'\n"
    out = asyncio.run(script_runner.run_controller_subprocess(code, _config(seconds=5), timeout_s=15.0))
    assert out["ok"] is True
    assert out["status"] == "done"
    assert out["result"] == "done"
    assert "child ok" in out["logs"]
    assert out["exit_code"] == 0


def test_controller_subprocess_timeout_stops_child():
    code = "import time\ndef run(api):\n    time.sleep(10)\n"
    out = asyncio.run(script_runner.run_controller_subprocess(code, _config(seconds=5), timeout_s=0.5))
    assert out["ok"] is False
    assert out["timed_out"] is True
    assert out["status"] == "timeout"
    assert out["duration_ms"] < 4000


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


def _host(engine=None, *, mode="drive", confirmations=False, speculative=False):
    engine = engine or _Engine()
    ks = SimpleNamespace(stopped=False)
    gate = SimpleNamespace(confirmations=confirmations)
    host = PiToolHost(
        engine,
        executor=SimpleNamespace(execute=None),
        killswitch=ks,
        gate=gate,
        mode=mode,
        task_text="play the game",
    )
    if speculative:
        host.set_speculative(True)
    return host, engine


def test_desktop_controller_tool_requires_live_drive_yolo_and_valid_code(monkeypatch):
    called = []

    async def fake_run(code, config, *, timeout_s=None, **kwargs):
        called.append((code, config, timeout_s))
        return {
            "ok": True,
            "status": "done",
            "result": "played",
            "error": "",
            "logs": ["log line"],
            "counts": {"frames": 9, "keys": 2, "mouse": 0, "typed_chars": 0, "scrolls": 0},
            "stdout": "",
            "stderr": "",
            "exit_code": 0,
            "duration_ms": 1234.0,
            "timed_out": False,
        }

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    code = "def run(api):\n    api.finish('played')\n"

    # Guide, dry-run, confirmations-on and speculative runs must not execute.
    for kwargs in (
        {"mode": "guide"},
        {"mode": "dry-run"},
        {"confirmations": True},
        {"speculative": True},
    ):
        h, _ = _host(**kwargs)
        res = asyncio.run(h.call("desktop_controller", {"code": code, "seconds": 5}, "c"))
        assert res["isError"], kwargs
        assert called == []

    # Invalid source is rejected before running.
    h, _ = _host()
    bad = asyncio.run(h.call("desktop_controller", {"code": "import os\ndef run(api): pass\n"}, "b"))
    assert bad["isError"] and "not allowed" in bad["text"]
    assert called == []

    # Live drive YOLO runs it, passing geometry and timeout, and returns logs+image.
    res = asyncio.run(h.call("desktop_controller", {"code": code, "seconds": 6, "description": "demo"}, "ok"))
    assert not res["isError"], res["text"]
    assert len(called) == 1
    sent_code, cfg, timeout = called[0]
    assert sent_code == code
    assert cfg["frame_width"] == 1280 and cfg["frame_height"] == 720
    assert cfg["display"]["width_pt"] == 1920.0 and cfg["display"]["height_pt"] == 1080.0
    assert cfg["seconds"] == 6.0
    assert cfg["owner_pid"] > 0
    assert timeout == 14.0
    assert res["details"]["ok"] is True
    assert res["details"]["counts"]["frames"] == 9
    assert "Controller done" in res["text"]
    assert "Result: played" in res["text"]
    assert "log line" in res["text"]
    assert "Final screenshot attached" in res["text"]
    assert res["images"] and res["images"][0]["mimeType"] == "image/jpeg"
    assert h.mutated is True


def test_desktop_controller_tool_hints_when_almost_no_input(monkeypatch):
    async def fake_stalled(code, config, *, timeout_s=None, **kwargs):
        return {
            "ok": False,
            "status": "stopped",
            "result": "",
            "error": "controller time limit (90s) reached",
            "logs": [],
            "counts": {"frames": 480, "keys": 3, "mouse": 0, "typed_chars": 0, "scrolls": 0},
            "stdout": "",
            "stderr": "",
            "exit_code": 1,
            "duration_ms": 91844.0,
            "timed_out": False,
        }

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_stalled)
    h, _ = _host()
    res = asyncio.run(
        h.call("desktop_controller", {"code": "def run(api): pass\n", "seconds": 90}, "stall")
    )
    assert res["isError"] is True
    assert "only 3 input event(s) were sent in 92s" in res["text"]
    assert "start/menu/game-over prompt" in res["text"]
    assert "short 10-20s run" in res["text"]


from airdrive.ocr import OcrLine, OcrResult, OcrWord


def _sample_ocr_lines():
    return (
        OcrLine(
            (
                OcrWord("Play", 10, 20, 30, 10, 0, False),
                OcrWord("Now", 44, 20, 16, 10, 0, True),
            )
        ),
        OcrLine(
            (
                OcrWord("password:", 5, 50, 60, 12, 1, False),
                OcrWord("hunter2", 68, 50, 50, 12, 1, True),
            )
        ),
        OcrLine((OcrWord("user@example.com", 5, 80, 120, 12, 2, True),)),
    )


class _FakeOcr:
    def __init__(self, lines=(), *, available=True, fail=False):
        self._lines = tuple(lines)
        self.available = available
        self.fail = fail
        self.calls = []
        self.stop_calls = 0

    def start(self):
        pass

    def stop(self):
        self.stop_calls += 1

    def read_sync(self, jpeg, width, height, timeout=None):
        self.calls.append(
            {
                "bytes": len(jpeg),
                "width": int(width),
                "height": int(height),
                "timeout": timeout,
            }
        )
        if self.fail:
            raise RuntimeError("fake OCR exploded")
        return OcrResult(lines=self._lines, width=int(width), height=int(height))


def test_controller_ocr_region_scale_cache_redaction_and_stats():
    import numpy as np

    fake = _FakeOcr(_sample_ocr_lines(), available=True)
    api = script_runner.ControllerAPI(
        _config(seconds=30.0),
        backend=_Backend(),
        capture=_Capture(),
        ocr_service=fake,
    )
    frame = np.zeros((120, 200, 3), dtype=np.uint8)
    try:
        lines = api.ocr(frame=frame)
        assert len(lines) == 1, lines  # credential-like lines were omitted
        line = lines[0]
        assert set(line) == {"text", "x", "y", "w", "h", "cx", "cy", "words"}
        assert line["text"] == "Play Now"
        assert line["x"] == pytest.approx(10)
        assert line["y"] == pytest.approx(20)
        assert line["w"] == pytest.approx(50)
        assert line["h"] == pytest.approx(10)
        assert line["cx"] == pytest.approx(35)
        assert line["cy"] == pytest.approx(25)
        assert [w["text"] for w in line["words"]] == ["Play", "Now"]
        assert line["words"][0]["x"] == pytest.approx(10)
        assert line["words"][1]["x"] == pytest.approx(44)
        assert line["words"][0]["line"] == 0
        assert line["words"][0]["last"] is False
        assert line["words"][1]["last"] is True
        assert fake.calls[0]["width"] == 200 and fake.calls[0]["height"] == 120
        assert fake.calls[0]["bytes"] > 100

        # Region crop + 2x scale: word coords map back into full-frame pixels.
        region = (50, 20, 150, 120)
        mapped = api.ocr(frame=frame, region=region, scale=2.0)
        assert fake.calls[-1]["width"] == 200 and fake.calls[-1]["height"] == 200
        assert len(mapped) == 1
        assert mapped[0]["x"] == pytest.approx(55)
        assert mapped[0]["y"] == pytest.approx(30)
        assert mapped[0]["w"] == pytest.approx(25)
        assert mapped[0]["h"] == pytest.approx(5)
        assert mapped[0]["cx"] == pytest.approx(67.5)
        assert mapped[0]["cy"] == pytest.approx(32.5)
        word0, word1 = mapped[0]["words"]
        assert (word0["x"], word0["y"], word0["w"], word0["h"]) == pytest.approx(
            (55, 30, 15, 5)
        )
        assert (word1["x"], word1["y"], word1["w"], word1["h"]) == pytest.approx(
            (72, 30, 8, 5)
        )

        calls_before_cache = len(fake.calls)
        again = api.ocr(frame=frame, region=region, scale=2.0)
        assert again == mapped
        assert again is not mapped and again[0] is not mapped[0]
        assert len(fake.calls) == calls_before_cache  # crop-content cache hit

        # Cache is bounded to 16 entries.
        for i in range(20):
            different = np.full((20, 20, 3), i * 7 % 256, dtype=np.uint8)
            api.ocr(frame=different, region=(0, 0, 10, 10))
        assert len(api._ocr_cache) == 16
        assert len(fake.calls) == calls_before_cache + 20

        stats = api.stats()
        assert stats["ocr_calls"] == calls_before_cache + 20 + 1
        assert stats["ocr_ms"] >= 0.0
        assert stats["ocr_available"] is True
        roundtrip = json.loads(json.dumps(stats))
        assert roundtrip["ocr_calls"] == stats["ocr_calls"]
        assert roundtrip["ocr_ms"] == stats["ocr_ms"]
        assert roundtrip["ocr_available"] is True
    finally:
        api.close()
    # Injected services are owned/closed by their caller, not by ControllerAPI.
    assert fake.stop_calls == 0


def test_controller_ocr_error_unavailable_and_ownership(monkeypatch):
    import numpy as np

    frame = np.zeros((40, 60, 3), dtype=np.uint8)
    failing = _FakeOcr(_sample_ocr_lines(), available=True, fail=True)
    api = script_runner.ControllerAPI(
        _config(seconds=5.0), backend=_Backend(), capture=_Capture(), ocr_service=failing
    )
    try:
        assert api.ocr(frame=frame) == []
        assert api.find_text("Play", frame=frame) is None
        assert not api._ocr_cache
    finally:
        api.close()

    unavailable = _FakeOcr(_sample_ocr_lines(), available=False)
    api2 = script_runner.ControllerAPI(
        _config(seconds=5.0), backend=_Backend(), capture=_Capture(), ocr_service=unavailable
    )
    try:
        assert api2.ocr(frame=frame) == []
        assert unavailable.calls == []
        assert api2.stats()["ocr_available"] is False
    finally:
        api2.close()

    # A service created lazily by the API is stopped on close.
    import airdrive.ocr as ocr_mod

    owned = _FakeOcr(_sample_ocr_lines(), available=True)
    monkeypatch.setattr(ocr_mod, "make_ocr", lambda **kwargs: owned)
    api3 = script_runner.ControllerAPI(
        _config(seconds=5.0), backend=_Backend(), capture=_Capture()
    )
    lines = api3.ocr(frame=frame)
    assert lines and lines[0]["text"] == "Play Now"
    api3.close()
    assert owned.stop_calls == 1


def test_controller_find_text_unambiguous_near_and_ambiguous():
    import numpy as np

    lines = (
        OcrLine((OcrWord("Play", 10, 20, 40, 10, 0, True),)),
        OcrLine((OcrWord("Settings", 100, 30, 60, 12, 1, True),)),
        OcrLine((OcrWord("Play", 300, 200, 40, 10, 2, True),)),
    )
    fake = _FakeOcr(lines, available=True)
    api = script_runner.ControllerAPI(
        _config(seconds=10.0), backend=_Backend(), capture=_Capture(), ocr_service=fake
    )
    frame = np.zeros((300, 500, 3), dtype=np.uint8)
    try:
        # Duplicate visible labels are ambiguous and never guessed.
        assert api.find_text("Play", frame=frame) is None
        match = api.find_text("Play", frame=frame, near=(20, 25))
        assert match is not None
        assert match["text"] == "Play"
        assert (match["x"], match["y"], match["w"], match["h"]) == pytest.approx(
            (10, 20, 40, 10)
        )
        assert (match["cx"], match["cy"]) == pytest.approx((30, 25))
        assert match["number"] == 0
        other = api.find_text("settings", frame=frame)
        assert other is not None and other["text"] == "Settings"
        assert (other["x"], other["y"]) == pytest.approx((100, 30))
        assert api.find_text("Missing", frame=frame) is None
        assert api.find_text("", frame=frame) is None
    finally:
        api.close()


def test_controller_facade_exposes_perception_and_blocks_removed_and_read_apis():
    api = script_runner.ControllerAPI(
        _config(seconds=5.0),
        backend=_Backend(),
        capture=_Capture(),
        ocr_service=_FakeOcr(_sample_ocr_lines()),
    )
    try:
        facade = script_runner._ControllerFacade(api)
        for name in ("ocr", "find_text", "describe_scene", "sample_cells", "frame_info"):
            assert name in script_runner._PUBLIC_API_ATTRS
            assert callable(getattr(facade, name))
        assert "play_game" not in script_runner._PUBLIC_API_ATTRS
        assert not hasattr(api, "play_game")
        with pytest.raises(AttributeError):
            getattr(facade, "play_game")
        with pytest.raises(AttributeError):
            getattr(facade, "read_text")
        with pytest.raises(script_runner.ControllerValidationError, match="read_text"):
            script_runner.validate_controller_code(
                "def run(api):\n    return api.read_text()\n"
            )
    finally:
        api.close()


def test_controller_move_relative_event_validation_and_focus_guard(monkeypatch):
    backend = _Backend()
    api = script_runner.ControllerAPI(_config(), backend=backend, capture=_Capture())
    try:
        api.mouse_down(10, 10)
        before = len(backend.events)
        api.move_relative(12.5, -4)
        assert len(backend.events) == before + 1
        ev = backend.events[-1]
        assert (ev.kind, ev.dx, ev.dy) == ("mouse_relative", 12.5, -4.0)
        # Relative look must never release held buttons.
        assert "left" in api._held_buttons
        assert api.counts["mouse_relative"] == 1 and api.counts["mouse"] >= 2
        assert api._input_events[-1]["kind"] == "mouse_relative"

        for bad in (
            (float("nan"), 0),
            (0, float("inf")),
            (float("-inf"), 1),
            (True, 1),
            (1, False),
            (10001, 0),
            (0, -10001),
            ("5", 1),
            (None, 0),
        ):
            with pytest.raises(ValueError):
                api.move_relative(*bad)
        # Exact cap boundary is allowed.
        api.move_relative(10000, -10000)
    finally:
        api.close()

    monkeypatch.setattr(script_runner, "_foreground_pid", lambda: 4242)
    guarded_backend = _Backend()
    guarded = script_runner.ControllerAPI(
        _config(owner_pid=4242), backend=guarded_backend, capture=_Capture()
    )
    try:
        with pytest.raises(RuntimeError, match="AirDrive's own window has keyboard focus"):
            guarded.move_relative(5, 0)
        assert guarded_backend.events == []
    finally:
        guarded.close()


def test_controller_checkpoint_bounds_json_safety_and_wake_finish():
    import math

    api = script_runner.ControllerAPI(_config(seconds=30.0), backend=_Backend(), capture=_Capture())
    try:
        entry = api.checkpoint(
            "  probe 1 ",
            {"v": 1, "nan": float("nan"), "big": "z" * 5000, "arr": [1, 2, 3]},
        )
        assert entry["tag"] == "probe 1" and entry["payload"]["v"] == 1
        assert entry["payload"]["nan"] == "nan"
        assert len(entry["payload"]["big"]) <= 203
        assert api._checkpoints[-1] is entry
        assert "checkpoint probe 1" in api.logs[-1]

        for bad in ("", "   ", "x" * 65, 123, None):
            with pytest.raises(ValueError):
                api.checkpoint(bad)

        for i in range(40):
            api.checkpoint(f"t{i}", {"i": i, "text": "y" * 1000})
        assert len(api._checkpoints) <= script_runner.MAX_CHECKPOINTS
        assert api._checkpoints[-1]["tag"] == "t39"
        blob = json.dumps(
            api._checkpoints, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        assert len(blob) <= script_runner.MAX_CHECKPOINT_BYTES

        api.checkpoint("obj", {"o": object(), "s": {1, 2}})
        json.dumps(api._checkpoints, allow_nan=False)
        assert all(math.isfinite(c["t"]) for c in api._checkpoints)

        out = script_runner._run_script(
            "def run(api):\n"
            "    api.checkpoint('pre', {'x': 2})\n"
            "    api.checkpoint('wake', {'level': 3}, wake=True)\n"
            "    raise RuntimeError('unreachable')\n",
            _config(seconds=5.0),
            api=api,
        )
        assert out["ok"] is True and out["status"] == "finished"
        assert "wake" in out["result"] and "level" in out["result"]
        assert out["checkpoints"][-1]["tag"] == "wake"
        assert out["checkpoints"][-1]["payload"] == {"level": 3}
    finally:
        api.close()


def test_controller_detect_grid_hint_fallback_and_find_all_color():
    import numpy as np

    api = script_runner.ControllerAPI(_config(seconds=5.0), backend=_Backend(), capture=_Capture())
    try:
        blank = np.zeros((200, 300, 3), dtype=np.uint8)
        assert api.detect_grid(blank, (20, 10, 220, 170)) is None
        hint = api.detect_grid(blank, (20, 10, 220, 170), cols=5, rows=4)
        assert hint == {
            "cols": 5,
            "rows": 4,
            "cell_w": 40.0,
            "cell_h": 40.0,
            "source": "hint",
            "confidence": 0.0,
        }
        clipped = api.detect_grid(blank, (260, 10, 340, 90), cols=4, rows=2)
        assert clipped == {
            "cols": 4,
            "rows": 2,
            "cell_w": 10.0,
            "cell_h": 40.0,
            "source": "hint",
            "confidence": 0.0,
        }
        for cols, rows in ((0, 4), (5, 0), (-1, 2), (True, 2), (2.5, 4)):
            assert api.detect_grid(blank, (20, 10, 220, 170), cols=cols, rows=rows) is None
        assert api.detect_grid(blank, (20, 10, 220, 170), cols=5) is None

        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        frame[10:20, 10:20] = (200, 30, 40)
        frame[30:50, 30:60] = (200, 30, 40)
        blobs = api.find_all_color(frame, (200, 30, 40), tol=2, min_area=6)
        assert [b["area"] for b in blobs] == [600, 100]
        assert api.find_all_color(frame, (200, 30, 40), tol=2, limit=1)[0]["area"] == 600

        rng = np.random.default_rng(3)
        prev = rng.integers(0, 255, (80, 100, 3), dtype=np.uint8)
        cur = np.zeros_like(prev)
        cur[4:, 6:] = prev[:-4, :-6]
        motion = api.estimate_motion(prev, cur, max_shift=16)
        assert motion is not None and (motion["dx"], motion["dy"]) == (6, 4)
        assert motion["confidence"] > 0.3
        assert api.estimate_motion(prev, cur[:20]) is None
    finally:
        api.close()


def test_desktop_controller_tool_handles_timeout(monkeypatch):
    async def fake_timeout(code, config, *, timeout_s=None, **kwargs):
        return {
            "ok": False,
            "status": "timeout",
            "result": "",
            "error": "",
            "logs": ["still running"],
            "counts": {"frames": 1},
            "stdout": "",
            "stderr": "",
            "exit_code": None,
            "duration_ms": 5000.0,
            "timed_out": True,
        }

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_timeout)
    h, _ = _host()
    res = asyncio.run(h.call("desktop_controller", {"code": "def run(api): pass\n", "seconds": 5}, "t"))
    assert res["isError"] is True
    assert res["details"]["timed_out"] is True
    assert "Controller timeout" in res["text"]
    assert "still running" in res["text"]
