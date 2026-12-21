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


def test_controller_validation_allows_str_replace_but_blocks_file_attrs():
    valid = "def run(api):\n    return 'a-b'.replace('-', '_')\n"
    assert script_runner.validate_controller_code(valid) == valid
    out = script_runner._run_script(
        valid,
        _config(seconds=5.0),
        api=script_runner.ControllerAPI(
            _config(seconds=5.0), backend=_Backend(), capture=_Capture()
        ),
    )
    assert out["ok"] is True and out["result"] == "a_b"
    blocked = [
        "from pathlib import Path\ndef run(api):\n    return Path('x').read_text()\n",
        "def run(api):\n    return open('x')\n",
        "import numpy as np\ndef run(api):\n    return np.load('x.npy')\n",
    ]
    for code in blocked:
        with pytest.raises(script_runner.ControllerValidationError):
            script_runner.validate_controller_code(code)
    assert "read_text" in script_runner.BLOCKED_ATTRS
    assert "open" in script_runner.BLOCKED_ATTRS
    assert "replace" not in script_runner.BLOCKED_ATTRS


def test_worker_reports_checkpoints_and_validation_errors_include_key():
    async def main():
        await script_runner.close_controller_sessions()
        key = "test-w3-checkpoints"
        cfg = _config(worker_key=key, seconds=10.0)
        code = (
            "def run(api):\n"
            "    api.checkpoint('half', {'score': 12}, wake=False)\n"
            "    api.checkpoint('wake', {'score': 24}, wake=True)\n"
            "    raise RuntimeError('unreachable')\n"
        )
        out = await script_runner.run_controller_subprocess(code, cfg, timeout_s=15.0)
        assert out["ok"] is True, out
        assert out["status"] == "finished"
        assert [c["tag"] for c in out["checkpoints"]] == ["half", "wake"]
        assert out["checkpoints"][-1]["payload"] == {"score": 24}
        assert "wake" in out["result"] and "score" in out["result"]
        await script_runner.close_controller_sessions(key)

    asyncio.run(main())


def test_controller_allows_safe_import_alias_and_hasattr_but_hides_private_api():
    cfg = _config(seconds=5.0)
    api = script_runner.ControllerAPI(
        cfg,
        backend=_Backend(),
        capture=_Capture(),
    )
    try:
        code = (
            "import math\n"
            "def run(api):\n"
            "    import math as _m\n"
            "    return (\n"
            "        str(_m.floor(1.9))\n"
            "        + ',' + str(hasattr(api, 'release_keys'))\n"
            "        + ',' + str(hasattr(api, '_api'))\n"
            "        + ',' + str(hasattr(api, '__class__'))\n"
            "    )\n"
        )
        out = script_runner._run_script(code, cfg, api=api)
        assert out["ok"] is True, out
        assert out["result"] == "1,True,False,False"
        with pytest.raises(script_runner.ControllerValidationError):
            script_runner.validate_controller_code(
                "def run(api):\n    return getattr(api, 'press')\n"
            )
    finally:
        api.close()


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


def test_next_frame_shared_skips_heartbeat_and_timeout_returns_latest():
    import threading

    from PIL import Image

    from airdrive.core.capture.shared import SharedFrameWriter

    writer = SharedFrameWriter.create(64, 48, slots=3)
    api = None
    try:
        first_img = Image.new("RGB", (64, 48), (10, 20, 30))
        writer.write(first_img)
        cfg = _config(
            frame_width=64,
            frame_height=48,
            seconds=10.0,
            shared_frame_name=writer.name,
        )
        api = script_runner.ControllerAPI(
            cfg, backend=_Backend(), capture=_Capture()
        )
        first = api.grab()
        assert first.shape == (48, 64, 3)
        assert tuple(int(v) for v in first[0, 0]) == (10, 20, 30)
        assert api.stats()["backend"] == "shared"

        # Republishing an identical heartbeat frame must not end the wait.
        writer.write(first_img)

        def publish_changed():
            time.sleep(0.04)
            writer.write(Image.new("RGB", (64, 48), (210, 40, 50)))

        thread = threading.Thread(target=publish_changed)
        thread.start()
        t0 = time.monotonic()
        newest = api.next_frame(timeout_ms=1000)
        elapsed = time.monotonic() - t0
        thread.join()
        assert tuple(int(v) for v in newest[0, 0]) == (210, 40, 50)
        assert newest.flags.writeable is True
        assert elapsed < 0.8, elapsed

        # On timeout the newest frame (even an identical republish) returns.
        writer.write(Image.new("RGB", (64, 48), (210, 40, 50)))
        t0 = time.monotonic()
        same = api.next_frame(timeout_ms=60)
        elapsed = time.monotonic() - t0
        assert same.shape == (48, 64, 3)
        assert tuple(int(v) for v in same[0, 0]) == (210, 40, 50)
        assert elapsed >= 0.03, elapsed
        assert api.stats()["backend"] == "shared"
    finally:
        if api is not None:
            api.close()
        writer.close()


def test_wait_change_ignores_noise_and_detects_meaningful_region_change():
    import numpy as np
    from PIL import Image

    from airdrive.core.capture.shared import SharedFrameWriter

    writer = SharedFrameWriter.create(64, 48, slots=3)
    api = None
    try:
        writer.write(Image.new("RGB", (64, 48), (20, 30, 40)))
        cfg = _config(
            frame_width=64,
            frame_height=48,
            seconds=10.0,
            shared_frame_name=writer.name,
        )
        api = script_runner.ControllerAPI(
            cfg, backend=_Backend(), capture=_Capture()
        )
        prev = api.grab()

        noisy = np.array(prev, copy=True)
        noisy[10, 10] = (255, 255, 255)
        writer.write(Image.fromarray(noisy))
        frame, changed = api.wait_change(prev, timeout_ms=80, threshold=12)
        assert changed is False
        assert frame.shape == prev.shape

        # Change an 8x8 block inside the requested region (64 pixels).
        block = np.array(prev, copy=True)
        block[0:8, 0:8] = (240, 240, 240)
        writer.write(Image.fromarray(block))
        frame2, changed2 = api.wait_change(
            prev, region=(0, 0, 32, 32), timeout_ms=500, threshold=12
        )
        assert changed2 is True
        assert tuple(int(v) for v in frame2[0, 0]) == (240, 240, 240)
    finally:
        if api is not None:
            api.close()
        writer.close()


def test_next_frame_and_wait_change_fall_back_to_capture_without_shared():
    class _ChangingCapture(_Capture):
        def __init__(self):
            super().__init__()
            from PIL import Image

            self.images = [
                Image.new("RGB", (64, 48), (1, 2, 3)),
                Image.new("RGB", (64, 48), (200, 10, 10)),
                Image.new("RGB", (64, 48), (200, 10, 10)),
            ]
            self.index = 0

        def grab_fresh(self, display, max_edge=1280):
            idx = min(self.index, len(self.images) - 1)
            self.index += 1
            return self.images[idx].copy()

    api = script_runner.ControllerAPI(
        _config(frame_width=64, frame_height=48, seconds=10.0),
        backend=_Backend(),
        capture=_ChangingCapture(),
    )
    try:
        first = api.next_frame(timeout_ms=1000)
        assert tuple(int(v) for v in first[0, 0]) == (1, 2, 3)
        assert api.stats()["backend"] == "fake"
        changed_frame, changed = api.wait_change(first, timeout_ms=500)
        assert changed is True
        assert tuple(int(v) for v in changed_frame[0, 0]) == (200, 10, 10)
        same_frame, unchanged = api.wait_change(changed_frame, timeout_ms=60)
        assert unchanged is False
        assert tuple(int(v) for v in same_frame[0, 0]) == (200, 10, 10)
    finally:
        api.close()


def test_key_down_up_release_keys_tracks_and_releases_in_reverse():
    backend = _Backend()
    api = script_runner.ControllerAPI(
        _config(seconds=10.0), backend=backend, capture=_Capture()
    )
    try:
        api.key_down("left")
        assert [(ev.kind, ev.key) for ev in backend.events] == [("key_down", "left")]
        assert api.counts["keys"] == 1
        assert api.stats()["held_keys"] == 1
        # Holding an already-held key is idempotent.
        api.key_down("left")
        assert len(backend.events) == 1 and api.counts["keys"] == 1

        api.key_down("shift+w")
        assert [(ev.kind, ev.key) for ev in backend.events[-2:]] == [
            ("key_down", "shift"),
            ("key_down", "w"),
        ]
        assert int(backend.events[-1].flags) & 0x00020000
        assert api.counts["keys"] == 3
        assert api.stats()["held_keys"] == 3

        api.key_up("w")
        assert backend.events[-1].kind == "key_up" and backend.events[-1].key == "w"
        assert int(backend.events[-1].flags) & 0x00020000
        assert api.stats()["held_keys"] == 2

        api.key_down("up")
        before_release = len(backend.events)
        api.release_keys()
        released = [
            (ev.kind, ev.key) for ev in backend.events[before_release:]
        ]
        assert released == [
            ("key_up", "up"),
            ("key_up", "shift"),
            ("key_up", "left"),
        ]
        assert api.stats()["held_keys"] == 0
        # Releasing again or releasing an unheld key is a no-op.
        count = len(backend.events)
        api.release_keys()
        api.key_up("w")
        assert len(backend.events) == count

        for bad in ("a+b", "ctrl+shift", "definitelynotakey", ""):
            with pytest.raises(ValueError):
                api.key_down(bad)
            with pytest.raises(ValueError):
                api.key_up(bad)
        assert api.stats()["held_keys"] == 0
    finally:
        api.close()


def test_key_and_mouse_release_unconditionally_and_on_lifecycle(monkeypatch):
    backend = _Backend()
    api = script_runner.ControllerAPI(
        _config(seconds=10.0, owner_pid=4242),
        backend=backend,
        capture=_Capture(),
    )
    try:
        monkeypatch.setattr(script_runner, "_foreground_pid", lambda: 0)
        monkeypatch.setattr(script_runner, "point_is_own_window", lambda x, y, pid: False)
        api.key_down("a")
        # Focus moving to AirDrive blocks new holds but never releases.
        monkeypatch.setattr(script_runner, "_foreground_pid", lambda: 4242)
        with pytest.raises(RuntimeError, match="keyboard focus"):
            api.key_down("b")
        api.key_up("a")
        assert (backend.events[-1].kind, backend.events[-1].key) == ("key_up", "a")

        monkeypatch.setattr(script_runner, "_foreground_pid", lambda: 0)
        api.key_down("b")
        monkeypatch.setattr(script_runner, "_foreground_pid", lambda: 4242)
        api.release_keys()
        assert (backend.events[-1].kind, backend.events[-1].key) == ("key_up", "b")

        # A failing hold rolls back the keys it already pressed.
        class _FlakyKeyBackend(_Backend):
            def post(self, event):
                if event.kind == "key_down" and event.key == "w":
                    raise RuntimeError("backend rejected key")
                super().post(event)

        flaky = _FlakyKeyBackend()
        flaky_api = script_runner.ControllerAPI(
            _config(seconds=10.0), backend=flaky, capture=_Capture()
        )
        with pytest.raises(RuntimeError, match="rejected key"):
            flaky_api.key_down("shift+w")
        assert [(ev.kind, ev.key) for ev in flaky.events] == [
            ("key_down", "shift"),
            ("key_up", "shift"),
        ]
        assert flaky_api.stats()["held_keys"] == 0
        flaky_api.close()

        # Stop releases held input immediately.
        monkeypatch.setattr(script_runner, "_foreground_pid", lambda: 0)
        api.key_down("left")
        api.mouse_down(10, 10)
        api.request_stop("user stop")
        key_up_event, mouse_up_event = backend.events[-2:]
        assert (key_up_event.kind, key_up_event.key) == ("key_up", "left")
        assert (mouse_up_event.kind, mouse_up_event.button) == ("mouse_up", "left")
        assert api.stats()["held_keys"] == 0
        assert api.stats()["held_buttons"] == 0
        with pytest.raises(script_runner.ControllerStopped):
            api.grab()

        # Finish releases held keys too.
        fresh_backend = _Backend()
        finish_api = script_runner.ControllerAPI(
            _config(seconds=10.0), backend=fresh_backend, capture=_Capture()
        )
        finish_api.key_down("right")
        with pytest.raises(script_runner.ControllerFinished):
            finish_api.finish("done")
        assert (fresh_backend.events[-1].kind, fresh_backend.events[-1].key) == (
            "key_up",
            "right",
        )
        finish_api.close()

        # Close releases anything still held.
        close_backend = _Backend()
        close_api = script_runner.ControllerAPI(
            _config(seconds=10.0), backend=close_backend, capture=_Capture()
        )
        close_api.key_down("left")
        close_api.mouse_down(10, 10)
        close_api.close()
        assert any(
            ev.kind == "key_up" and ev.key == "left" for ev in close_backend.events
        )
        assert any(
            ev.kind == "mouse_up" and ev.button == "left"
            for ev in close_backend.events
        )
        assert close_api.stats()["held_keys"] == 0
        assert close_api.stats()["held_buttons"] == 0
    finally:
        api.close()


def test_mouse_down_up_position_and_move_interpolation(monkeypatch):
    backend = _Backend()
    api = script_runner.ControllerAPI(
        _config(seconds=10.0),
        backend=backend,
        capture=_Capture(),
    )
    try:
        monkeypatch.setattr(script_runner, "point_is_own_window", lambda x, y, pid: False)
        api.mouse_down(640, 360)
        down = backend.events[-1]
        assert (down.kind, down.x, down.y, down.button) == (
            "mouse_down",
            960.0,
            540.0,
            "left",
        )
        assert api.stats()["held_buttons"] == 1
        assert api.counts["mouse"] == 1
        # Duplicate mouse_down is idempotent.
        api.mouse_down(640, 360)
        assert len(backend.events) == 1 and api.counts["mouse"] == 1

        api.mouse_up()
        up = backend.events[-1]
        assert (up.kind, up.x, up.y, up.button) == (
            "mouse_up",
            960.0,
            540.0,
            "left",
        )
        assert api.stats()["held_buttons"] == 0

        api.mouse_down(100, 100, button="right")
        assert (backend.events[-1].x, backend.events[-1].y) == (150.0, 150.0)
        api.mouse_up(button="right")
        assert (backend.events[-1].x, backend.events[-1].y) == (150.0, 150.0)
        assert backend.events[-1].button == "right"

        # Smooth move interpolates from the last position in ~16ms steps.
        api.move(0, 0)
        before = len(backend.events)
        api.move(100, 200, duration_ms=64)
        moves = [ev for ev in backend.events[before:] if ev.kind == "mouse_move"]
        assert len(moves) == 4
        assert (moves[-1].x, moves[-1].y) == (150.0, 300.0)
        assert moves[0].x < 150.0 and moves[0].y < 300.0
        assert api.counts["mouse"] == 4  # left down, right down, instant move, smooth move

        with pytest.raises(ValueError):
            api.mouse_down(10, 10, button="thumb")
        with pytest.raises(ValueError):
            api.mouse_up(button="thumb")
        with pytest.raises(ValueError):
            api.mouse_up(x=10)
        with pytest.raises(ValueError):
            api.move(10, 10, duration_ms=-1)
        with pytest.raises(ValueError):
            api.move(10, 10, duration_ms=10_000)
    finally:
        api.close()


def test_move_with_held_button_emits_mouse_drag(monkeypatch):
    backend = _Backend()
    api = script_runner.ControllerAPI(
        _config(seconds=10.0),
        backend=backend,
        capture=_Capture(),
    )
    try:
        monkeypatch.setattr(script_runner, "point_is_own_window", lambda x, y, pid: False)
        api.mouse_down(100, 100)
        before = len(backend.events)
        api.move(140, 100, duration_ms=48)
        after = backend.events[before:]
        drags = [ev for ev in after if ev.kind == "mouse_drag"]
        moves = [ev for ev in after if ev.kind == "mouse_move"]
        assert len(drags) == 3
        assert not moves
        assert drags[-1].button == "left"
        api.mouse_up()
        assert api.stats()["held_buttons"] == 0
        assert backend.events[-1].kind == "mouse_up"
    finally:
        api.close()


def test_mouse_down_refuses_airdrive_own_window(monkeypatch):
    backend = _Backend()
    monkeypatch.setattr(
        script_runner,
        "point_is_own_window",
        lambda x, y, pid: int(pid) == 4242 and abs(float(x) - 960.0) < 1 and abs(float(y) - 540.0) < 1,
    )
    api = script_runner.ControllerAPI(
        _config(seconds=5.0, owner_pid=4242),
        backend=backend,
        capture=_Capture(),
    )
    try:
        with pytest.raises(RuntimeError, match="AirDrive's own window"):
            api.mouse_down(640, 360)
        assert backend.events == []
        assert api.stats()["held_buttons"] == 0
    finally:
        api.close()


def test_controller_sample_cells_describe_scene_and_frame_info_plain():
    import json

    import numpy as np

    api = script_runner.ControllerAPI(
        _config(seconds=5.0), backend=_Backend(), capture=_Capture()
    )
    frame = np.zeros((20, 40, 3), dtype=np.uint8)
    frame[:, :20] = (255, 0, 0)
    frame[:, 20:] = (0, 0, 255)
    try:
        cells = api.sample_cells(frame, (0, 0, 40, 20), 2, 1, inset=0.3)
        assert cells == [[[255.0, 0.0, 0.0], [0.0, 0.0, 255.0]]]
        assert isinstance(cells, list) and isinstance(cells[0], list)
        assert isinstance(cells[0][0], list)
        assert json.loads(json.dumps(cells)) == cells

        grabbed = api.sample_cells(None, (0, 0, 1280, 720), 2, 2, inset=0.3)
        assert grabbed == [
            [[10.0, 20.0, 30.0], [10.0, 20.0, 30.0]],
            [[10.0, 20.0, 30.0], [10.0, 20.0, 30.0]],
        ]

        scene = api.describe_scene(frame, max_colors=4)
        assert isinstance(scene, list) and scene
        by_rgb = {entry["rgb"]: entry for entry in scene}
        assert (255, 0, 0) in by_rgb and (0, 0, 255) in by_rgb
        red = by_rgb[(255, 0, 0)]
        assert red["fraction"] == pytest.approx(0.5)
        assert red["blobs"][0]["area"] == 400
        assert red["blobs"][0]["bbox"] == (0, 0, 20, 20)
        assert json.loads(json.dumps(scene))
        assert api.describe_scene(frame, max_colors=0) == []

        assert api.frame_info() == {
            "width": 1280,
            "height": 720,
            "seq": None,
            "age_ms": None,
        }
        with pytest.raises(ValueError, match="too large"):
            api.sample_cells(frame, (0, 0, 40, 20), 10**6, 10**6)
    finally:
        api.close()


def test_controller_frame_info_tracks_newest_shared_frame():
    from PIL import Image

    from airdrive.core.capture.shared import SharedFrameWriter

    writer = SharedFrameWriter.create(64, 48, slots=2)
    api = None
    try:
        writer.write(Image.new("RGB", (64, 48), (10, 20, 30)))
        cfg = _config(
            frame_width=64,
            frame_height=48,
            seconds=10.0,
            shared_frame_name=writer.name,
        )
        api = script_runner.ControllerAPI(cfg, backend=_Backend(), capture=_Capture())
        assert api.frame_info()["seq"] is None
        api.grab()
        info = api.frame_info()
        assert info["width"] == 64 and info["height"] == 48
        assert info["seq"] == 1
        assert info["age_ms"] is not None and info["age_ms"] >= 0.0

        writer.write(Image.new("RGB", (64, 48), (200, 0, 0)))
        api.next_frame(timeout_ms=300)
        info2 = api.frame_info()
        assert info2["seq"] is not None and info2["seq"] >= 2
        assert info2["age_ms"] is not None and info2["age_ms"] >= 0.0
    finally:
        if api is not None:
            api.close()
        writer.close()


def test_worker_state_snapshot_bounded_and_json_safe():
    import json

    async def main():
        await script_runner.close_controller_sessions()
        key = "test-w3-state-snapshot"
        cfg = _config(worker_key=key, seconds=10.0)
        code = (
            "import numpy as np\n"
            "def run(api):\n"
            "    api.state['big'] = 'y' * 10000\n"
            "    api.state['nan'] = float('nan')\n"
            "    api.state['arr'] = np.arange(4)\n"
            "    api.state['nested'] = {'a': [1, 'z' * 500, 3.5]}\n"
            "    api.state['ok'] = 7\n"
            "    for i in range(40):\n"
            "        api.state[f'k{i}'] = i\n"
            "    return 'ok'\n"
        )
        out = await script_runner.run_controller_subprocess(code, cfg, timeout_s=15.0)
        assert out["ok"] is True, out
        snap = out["state_snapshot"]
        assert isinstance(snap, dict) and snap
        assert len(snap) <= 32
        blob = json.dumps(snap, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        assert len(blob.encode("utf-8")) <= script_runner.STATE_SNAPSHOT_MAX_BYTES
        assert snap["ok"] == 7
        assert snap["nan"] == "nan"
        assert isinstance(snap["arr"], str) and "array([0, 1, 2, 3])" in snap["arr"]
        assert isinstance(snap["big"], str) and len(snap["big"]) <= 203
        assert isinstance(snap["nested"]["a"][1], str)
        assert len(snap["nested"]["a"][1]) <= 203
        await script_runner.close_controller_sessions(key)

    asyncio.run(main())


def test_controller_worker_passes_owned_ocr_service_and_limits_stats(monkeypatch):
    import airdrive.controller_worker as worker_mod

    events = []
    monkeypatch.setattr(worker_mod, "_send", lambda rec: events.append(rec))
    real_api = worker_mod.ControllerAPI
    captured = {}

    def fake_api(config, *, state=None, event_cb=None, ocr_service=None, **kwargs):
        captured["ocr_service"] = ocr_service
        return real_api(
            config,
            state=state,
            event_cb=event_cb,
            ocr_service=ocr_service,
            **kwargs,
        )

    monkeypatch.setattr(worker_mod, "ControllerAPI", fake_api)
    sentinel = object()
    worker = worker_mod.ControllerWorker()
    worker._ocr_service = sentinel
    worker._run_one(
        {
            "id": "r1",
            "code": "def run(api):\n    api.state['probe'] = 5\n    return 'ok'\n",
            "config": _config(seconds=5.0),
        }
    )
    assert captured["ocr_service"] is sentinel
    results = [r for r in events if r.get("type") == "result"]
    assert len(results) == 1 and results[0]["ok"] is True
    assert results[0]["state_snapshot"] == {"probe": 5}
    for key in ("ocr_calls", "ocr_ms", "ocr_available"):
        assert key in worker_mod._PROGRESS_KEYS
    safe = worker_mod._safe_stats(
        {"frames": 3, "ocr_calls": 2, "ocr_ms": 1.5, "ocr_available": True, "junk": "x"}
    )
    assert safe["ocr_calls"] == 2 and safe["ocr_ms"] == 1.5
    assert safe["ocr_available"] is True
    assert "junk" not in safe
