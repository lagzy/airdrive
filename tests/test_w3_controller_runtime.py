"""Regression tests for the persistent controller worker and v2 API runtime."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from airdrive import script_runner


class _Backend:
    def __init__(self):
        self.events = []

    def post(self, event):
        self.events.append(event)


class _Capture:
    name = "fake"

    def __init__(self):
        from PIL import Image

        self._image = Image.new("RGB", (1280, 720), (10, 20, 30))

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


def test_static_stall_watchdog_stops_short_validation_run():
    clock = [0.0]

    def now():
        return clock[0]

    api = script_runner.ControllerAPI(
        _config(seconds=20.0),
        backend=_Backend(),
        capture=_Capture(),
        clock=now,
    )
    clock[0] = 0.1
    api.press("right", hold_ms=0)
    clock[0] = 0.2
    api.grab()
    clock[0] = 1.0
    api.grab()
    clock[0] = 7.2
    with pytest.raises(script_runner.ControllerStopped, match="screen unchanged and no input"):
        api.grab()


def test_press_edge_coalesces_repeated_direction():
    backend = _Backend()
    api = script_runner.ControllerAPI(
        _config(seconds=10.0), backend=backend, capture=_Capture()
    )
    assert api.press_edge("right", hold_ms=0) is True
    assert api.press_edge("right", hold_ms=0) is False
    assert api.press_edge("down", hold_ms=0) is True
    assert api.press_edge("down", hold_ms=0) is False
    assert api.counts["keys"] == 2
    assert api.stats()["keys"] == 2


def test_press_edge_recovers_after_failed_press_and_checks_stop(tmp_path):
    class _FlakyBackend(_Backend):
        def __init__(self):
            super().__init__()
            self.fail = True

        def post(self, event):
            if self.fail:
                raise RuntimeError("backend rejected key")
            super().post(event)

    backend = _FlakyBackend()
    api = script_runner.ControllerAPI(
        _config(seconds=10.0), backend=backend, capture=_Capture()
    )
    with pytest.raises(RuntimeError):
        api.press_edge("right", hold_ms=0)
    backend.fail = False
    # A failed press must not poison the coalesce state.
    assert api.press_edge("right", hold_ms=0) is True
    # Coalesced calls still honor stop requests.
    stop_file = tmp_path / "stop"
    api._stop_file = stop_file
    stop_file.write_text("stop", encoding="utf-8")
    with pytest.raises(script_runner.ControllerStopped):
        api.press_edge("right", hold_ms=0)


def test_bfs_accepts_list_and_callable_blocked():
    api = script_runner.ControllerAPI(_config(seconds=5.0))
    blocked_list = [[False, True, False], [False, False, False], [False, True, False]]
    path = api.bfs((0, 0), (2, 0), blocked_list)
    assert path and path[0] == (0, 0) and path[-1] == (2, 0)
    assert (1, 1) in path
    # Callable requires dimensions.
    with pytest.raises(ValueError, match="width and height"):
        api.bfs((0, 0), (2, 0), lambda y, x: x == 1)
    blocked_cb = lambda y, x: x == 1 and y == 0
    path2 = api.bfs((0, 0), (1, 1), blocked_cb, 2, 2)
    assert path2 == [(0, 0), (0, 1), (1, 1)]


def test_persistent_worker_reuses_process_and_state():
    async def main():
        await script_runner.close_controller_sessions()
        key = "test-w3-persistent"
        cfg = _config(worker_key=key)
        code = (
            "def run(api):\n"
            "    api.state['n'] = api.state.get('n', 0) + 1\n"
            "    api.log('run', api.state['n'])\n"
            "    return api.state['n']\n"
        )
        first = await script_runner.run_controller_subprocess(code, cfg, timeout_s=10.0)
        assert first["ok"] is True, first
        assert first["result"] == "1"
        assert "run 1" in first["logs"]
        session = script_runner._SESSIONS[key]
        pid = session._proc.pid
        second = await script_runner.run_controller_subprocess(code, cfg, timeout_s=10.0)
        assert second["ok"] is True
        assert second["result"] == "2"
        assert session._proc.pid == pid
        reset = await script_runner.run_controller_subprocess(
            code, dict(cfg, reset_state=True), timeout_s=10.0
        )
        assert reset["ok"] is True and reset["result"] == "1"
        await script_runner.close_controller_sessions(key)
        assert key not in script_runner._SESSIONS

    asyncio.run(main())


def test_worker_streams_logs_and_timeout_returns_salvage():
    async def main():
        await script_runner.close_controller_sessions()
        key = "test-w3-stream"
        cfg = _config(worker_key=key, seconds=30.0)
        events = []
        code = (
            "def run(api):\n"
            "    for i in range(50):\n"
            "        api.log('tick', i)\n"
            "        api.sleep(100)\n"
            "    return 'done'\n"
        )
        out = await script_runner.run_controller_subprocess(
            code, cfg, timeout_s=0.8, progress_cb=events.append
        )
        assert out["timed_out"] is True
        assert out["ok"] is False
        assert out["status"] == "timeout"
        assert any(e.get("type") == "log" and "tick" in str(e.get("line")) for e in events)
        assert out["logs"], out
        assert out["duration_ms"] < 4000
        # Worker remains warm across timeouts (real salvage result kept the
        # pending queue entry alive).
        session = script_runner._SESSIONS[key]
        pid = session._proc.pid
        ok = await script_runner.run_controller_subprocess(
            "def run(api):\n    return 'alive'\n", cfg, timeout_s=5.0
        )
        assert ok["ok"] is True and ok["result"] == "alive"
        assert session._proc.pid == pid
        await script_runner.close_controller_sessions(key)

    asyncio.run(main())


def test_worker_steer_event_stops_controller_early():
    async def main():
        import threading

        await script_runner.close_controller_sessions()
        key = "test-w3-steer"
        cfg = _config(worker_key=key, seconds=30.0)
        cancel = threading.Event()

        def on_event(ev):
            if ev.get("type") == "log" and "loop" in str(ev.get("line")):
                cancel.set()

        code = (
            "def run(api):\n"
            "    while True:\n"
            "        api.log('loop')\n"
            "        api.sleep(50)\n"
        )
        out = await script_runner.run_controller_subprocess(
            code, cfg, timeout_s=20.0, progress_cb=on_event, cancel_event=cancel
        )
        assert out["ok"] is True
        assert out["status"] == "steered"
        assert out["duration_ms"] < 3000
        assert any("loop" in line for line in out["logs"])
        # Steer salvage keeps the same warm worker process.
        session = script_runner._SESSIONS[key]
        pid = session._proc.pid
        alive = await script_runner.run_controller_subprocess(
            "def run(api):\n    return 'after-steer'\n", cfg, timeout_s=5.0
        )
        assert alive["ok"] is True and alive["result"] == "after-steer"
        assert session._proc.pid == pid
        await script_runner.close_controller_sessions(key)

    asyncio.run(main())


def test_worker_cancel_salvages_logs_and_keeps_worker_alive():
    async def main():
        await script_runner.close_controller_sessions()
        key = "test-w3-cancel"
        cfg = _config(worker_key=key, seconds=30.0)
        events = []
        started = asyncio.Event()
        code = (
            "def run(api):\n"
            "    i = 0\n"
            "    while True:\n"
            "        api.log('alive', i)\n"
            "        i += 1\n"
            "        api.sleep(60)\n"
        )

        def on_event(ev):
            events.append(ev)
            if ev.get("type") == "log":
                started.set()

        task = asyncio.create_task(
            script_runner.run_controller_subprocess(
                code, cfg, timeout_s=30.0, progress_cb=on_event
            )
        )
        await asyncio.wait_for(started.wait(), timeout=8.0)
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        session = script_runner._SESSIONS[key]
        assert session.last_result is not None
        logs = session.last_result.get("logs") or []
        assert any("alive" in str(line) for line in logs), logs
        saved = await script_runner.run_controller_subprocess(
            "def run(api):\n    return 'still-alive'\n", cfg, timeout_s=5.0
        )
        assert saved["ok"] is True and saved["result"] == "still-alive"
        await script_runner.close_controller_sessions(key)

    asyncio.run(main())


def test_models_config_maps_hy4_off_to_none():
    from airdrive.pi_harness import models_config, pi_thinking_level

    cfg = models_config("http://127.0.0.1:8179/v1")
    models = cfg["providers"]["airdrive-proxy"]["models"]
    hy4 = next(m for m in models if m["id"] == "hy4-flash")
    assert hy4["thinkingLevelMap"].get("off") == "none"
    assert pi_thinking_level("hy4-flash", "none") == "off"


def test_copy_false_shared_view_in_state_survives_buffer_close():
    from PIL import Image

    from airdrive.core.capture.shared import SharedFrameWriter

    async def main():
        await script_runner.close_controller_sessions()
        writer = SharedFrameWriter.create(64, 48, slots=3)
        writer.write(Image.new("RGB", (64, 48), (12, 34, 56)))
        key = "test-w3-view-state"
        cfg = {
            "frame_width": 64,
            "frame_height": 48,
            "seconds": 5.0,
            "display": {
                "display_id": 1,
                "x": 0.0,
                "y": 0.0,
                "width_pt": 64.0,
                "height_pt": 48.0,
                "scale": 1.0,
                "is_main": True,
            },
            "worker_key": key,
            "shared_frame_name": writer.name,
        }
        code1 = (
            "def run(api):\n"
            "    f = api.grab(copy=False)\n"
            "    api.state['f'] = f\n"
            "    return str(f.shape)\n"
        )
        out1 = await script_runner.run_controller_subprocess(code1, cfg, timeout_s=10.0)
        assert out1["ok"] is True, out1
        writer.close()
        code2 = (
            "def run(api):\n"
            "    f = api.state['f']\n"
            "    api.log('state', f.shape, bool(f.flags.writeable), int(f[0, 0, 0]))\n"
            "    return 'ok'\n"
        )
        # Second run has no shared buffer; state view was copied and remains
        # readable/writeable after the parent unlinked the mapping.
        cfg2 = dict(cfg)
        cfg2["shared_frame_name"] = ""
        out2 = await script_runner.run_controller_subprocess(code2, cfg2, timeout_s=10.0)
        assert out2["ok"] is True, out2
        joined = "\n".join(out2["logs"])
        assert "True" in joined and "12" in joined, joined
        await script_runner.close_controller_sessions(key)

    asyncio.run(main())


def test_cancel_bounded_for_tight_logging_controller():
    async def main():
        await script_runner.close_controller_sessions()
        key = "test-w3-tightlog"
        cfg = _config(worker_key=key, seconds=30.0)
        started = asyncio.Event()

        def on_event(ev):
            if ev.get("type") == "log":
                started.set()

        code = "def run(api):\n    while True:\n        api.log('spam')\n"
        task = asyncio.create_task(
            script_runner.run_controller_subprocess(
                code, cfg, timeout_s=30.0, progress_cb=on_event
            )
        )
        await asyncio.wait_for(started.wait(), timeout=8.0)
        t0 = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert time.monotonic() - t0 < 3.0
        await script_runner.close_controller_sessions(key)

    asyncio.run(main())


def test_worker_sandbox_blocks_os_import():
    async def main():
        key = "test-w3-sandbox"
        cfg = _config(worker_key=key)
        with pytest.raises(script_runner.ControllerValidationError, match="not allowed"):
            await script_runner.run_controller_subprocess(
                "import os\ndef run(api): pass\n", cfg, timeout_s=5.0
            )
        await script_runner.close_controller_sessions(key)

    asyncio.run(main())


def test_controller_sandbox_blocks_module_escapes_and_api_tampering():
    blocked_codes = [
        "import PIL.Image as im\ndef run(api):\n    im.os.spawnl(1, 'cmd')\n",
        "from numpy import *\ndef run(api): pass\n",
        "from numpy import fromfile as rf\ndef run(api): pass\n",
        "import numpy as np\ndef run(api):\n    np.memmap('x')\n",
        "import numpy.testing._private.utils as u\ndef run(api): pass\n",
        "from PIL import Image\ndef run(api):\n    Image.open('x')\n",
        "def run(api):\n    api.seconds = 0\n",
        "def run(api):\n    api.stats = lambda: {}\n",
        "def run(api):\n    api._get_backend()\n",
        "def run(api):\n    api._owner_pid = 0\n",
        "def run(api):\n    '{}'.format(api)\n",
        "def run(api):\n    api.__class__\n",
    ]
    for code in blocked_codes:
        with pytest.raises(script_runner.ControllerValidationError):
            script_runner.validate_controller_code(code)

    # Facades hide modules, file APIs and dangerous attributes even if code
    # somehow reaches them directly.
    npf = script_runner._numpy_facade()
    assert callable(npf.zeros) and callable(npf.linalg.norm)
    assert not hasattr(npf, "memmap")
    assert not hasattr(npf, "os")
    assert not hasattr(npf, "testing")
    pil = script_runner._pil_root_facade()
    assert hasattr(pil, "Image")
    assert not hasattr(pil.Image, "os")
    assert not hasattr(pil.Image, "open")


def test_controller_facade_runs_safe_numpy_and_pil_from_worker():
    async def main():
        await script_runner.close_controller_sessions()
        key = "test-w3-safe-facade"
        cfg = _config(worker_key=key)
        code = (
            "import numpy as np\n"
            "from PIL import Image, ImageChops\n"
            "def run(api):\n"
            "    a = np.zeros((4, 4), dtype=np.uint8)\n"
            "    a[1:3, 1:3] = 255\n"
            "    im = Image.new('RGB', (4, 4), (10, 20, 30))\n"
            "    ch = ImageChops.difference(im, im)\n"
            "    return f'{int(a.sum())},{im.size},{ch.size},{round(float(np.linalg.norm(a)),1)}'\n"
        )
        out = await script_runner.run_controller_subprocess(code, cfg, timeout_s=10.0)
        assert out["ok"] is True, out
        assert out["result"].startswith("1020,"), out
        await script_runner.close_controller_sessions(key)

    asyncio.run(main())


def test_controller_safety_gate_blocks_dangerous_typed_text():
    backend = _Backend()
    api = script_runner.ControllerAPI(
        _config(seconds=5.0), backend=backend, capture=_Capture()
    )
    cfg = _config(seconds=5.0)
    out = script_runner._run_script(
        "def run(api):\n    api.type_text('sudo rm -rf /')\n", cfg, api=api
    )
    assert out["ok"] is False
    assert "Blocked by safety" in out["error"]
    assert backend.events == []
    # Ordinary text still reaches the backend.
    ok = script_runner._run_script(
        "def run(api):\n    api.type_text('hello')\n    return 'ok'\n", cfg, api=api
    )
    assert ok["ok"] is True and ok["result"] == "ok"
    assert backend.events


def test_worker_prunes_oversized_state_and_result_keys():
    async def main():
        await script_runner.close_controller_sessions()
        key = "test-w3-state-cap"
        cfg = _config(worker_key=key)
        code = (
            "def run(api):\n"
            "    api.state['x' * 5000] = 1\n"
            "    for i in range(400):\n"
            "        api.state[f'k{i}'] = i\n"
            "    return 'ok'\n"
        )
        out = await script_runner.run_controller_subprocess(code, cfg, timeout_s=10.0)
        assert out["ok"] is True
        assert len(out["state_keys"]) <= 32
        assert all(len(k) <= 80 for k in out["state_keys"])
        assert not any(k.startswith("xxxx") for k in out["state_keys"])
        await script_runner.close_controller_sessions(key)

    asyncio.run(main())


def test_vision_grid_and_bfs_limits_reject_huge_inputs():
    api = script_runner.ControllerAPI(_config(seconds=5.0))
    frame = _Capture().grab_fresh(None).convert("RGB")
    import numpy as np

    arr = np.asarray(frame)
    with pytest.raises(ValueError, match="too large"):
        api.cell_fractions(arr, (0, 0, 100, 100), 10**6, 10**6, (1, 2, 3))
    with pytest.raises(ValueError, match="too large"):
        api.sample_grid(arr, (0, 0, 100, 100), 10**6, 10**6)
    with pytest.raises(ValueError, match="too large"):
        api.bfs((0, 0), (1, 1), lambda y, x: False, 10**5, 10**5)
