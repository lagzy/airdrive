"""Integration tests for shared capture -> controller and tool telemetry/UI."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

from PIL import Image

from airdrive import script_runner
from airdrive.core.capture.capturer import Capturer
from airdrive.core.capture.gate import ChangeGate
from airdrive.core.capture.ring import FrameRing
from airdrive.core.capture.shared import SharedFrameReader, SharedFrameWriter
from airdrive.core.clock import SessionClock
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.engine import AirDriveEngine
from airdrive.pi_tools import PiToolHost


class _Signal:
    def __init__(self):
        self.calls = []

    def emit(self, *args):
        self.calls.append(args)


class _Bridge:
    def __init__(self):
        for name in (
            "transcript",
            "log",
            "level",
            "task_changed",
            "state_changed",
            "steps_changed",
            "elapsed",
            "error",
            "say_text",
            "numbers",
            "pointer",
            "draw_cmd",
            "agent_action",
            "agent_drag",
            "answer_text",
            "clipboard_image",
            "confirm_request",
            "confirm_closed",
            "stt_model_changed",
            "paused_changed",
            "history_changed",
        ):
            setattr(self, name, _Signal())


class _FakeCaptureBackend:
    name = "fake"

    def __init__(self):
        self.n = 0

    def grab(self, display, max_edge=0):
        self.n += 1
        return Image.new("RGB", (320, 180), (self.n % 255, 20, 30))

    def grab_fresh(self, display, max_edge=0):
        return self.grab(display, max_edge)

    def close(self):
        pass


class _NewFrameOnlyBackend:
    """Mimics dxcam new_frame_only: grab() returns None while static."""

    name = "dxcam-fake"

    def __init__(self):
        self.current = Image.new("RGB", (160, 90), (10, 20, 30))
        self.pending = True
        self.fresh_calls = 0

    def set_color(self, rgb):
        self.current = Image.new("RGB", (160, 90), tuple(rgb))
        self.pending = True

    def grab(self, display, max_edge=0):
        if not self.pending:
            return None
        self.pending = False
        return self.current.copy()

    def grab_fresh(self, display, max_edge=0):
        self.fresh_calls += 1
        self.pending = False
        return self.current.copy()

    def close(self):
        pass


def test_end_shared_frames_forces_fresh_ring_frame_with_new_frame_only_backend():
    clock = SessionClock()
    ring = FrameRing(8)
    disp = DisplayGeometry(1, 0.0, 0.0, 160.0, 90.0, 1.0)
    backend = _NewFrameOnlyBackend()
    cap = Capturer(
        backend,
        disp,
        clock,
        ring,
        fps=30.0,
        max_edge=160,
        gate=ChangeGate(0.5, 10.0),
    )
    cap.start()
    try:
        for _ in range(100):
            if ring.newest() is not None:
                break
            time.sleep(0.01)
        first = ring.newest()
        assert first is not None
        old_jpeg = bytes(first.jpeg)
        name = cap.begin_shared_frames()
        writer = cap._shared_writer
        for _ in range(100):
            if writer is not None and writer.stats()["seq"] >= 1:
                break
            time.sleep(0.01)
        # Simulate game movement while controller mode is active, then static.
        backend.set_color((220, 40, 40))
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if writer is not None and writer.stats()["seq"] >= 2:
                break
            time.sleep(0.01)
        assert writer is not None and writer.stats()["seq"] >= 2
        cap.end_shared_frames(name)
        assert cap._force_fresh is True
        # After controller mode ends the normal ring must receive the fresh
        # post-controller screen (red), not the pre-controller stale frame.
        got_new = False
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            newest = ring.newest()
            if newest is not None and bytes(newest.jpeg) != old_jpeg:
                got_new = True
                break
            time.sleep(0.01)
        assert got_new, "ring kept the pre-controller frame after shared capture ended"
        import io

        img = Image.open(io.BytesIO(bytes(ring.newest().jpeg))).convert("RGB")
        r, g, b = img.getpixel((80, 45))
        assert r > 170 and g < 90, (r, g, b)
    finally:
        cap.stop()


def test_capturer_publishes_shared_frames_to_reader():
    clock = SessionClock()
    ring = FrameRing(8)
    disp = DisplayGeometry(1, 0.0, 0.0, 320.0, 180.0, 1.0)
    cap = Capturer(
        _FakeCaptureBackend(),
        disp,
        clock,
        ring,
        fps=2.0,
        max_edge=320,
        gate=ChangeGate(2.0, 2.0),
    )
    cap.start()
    reader = None
    try:
        for _ in range(100):
            if ring.newest() is not None:
                break
            time.sleep(0.01)
        name = cap.begin_shared_frames()
        cap.set_fps(30.0)
        reader = SharedFrameReader(name)
        seq = 0
        n = 0
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and n < 5:
            snap = reader.read_latest(wait_seq_after=seq, timeout_s=0.15, copy=True)
            if snap is not None and snap.seq > seq:
                seq = snap.seq
                n += 1
                assert snap.array.shape == (180, 320, 3)
                assert snap.array.flags.writeable
        assert n >= 3, n
        # While shared capture is active the normal change-gated ring is not
        # the source of truth; after ending, normal capture resumes.
        cap.end_shared_frames(name)
        time.sleep(0.15)
        assert cap._controller_mode is False
    finally:
        if reader is not None:
            reader.close()
        try:
            cap.end_shared_frames()
        except Exception:
            pass
        cap.stop()


class _FakeCapturer:
    def __init__(self):
        self.fps = 6.0
        self.fps_set = []
        self.ended = []
        self._shared_writer = None

    def set_fps(self, fps):
        self.fps = float(fps)
        self.fps_set.append(float(fps))

    def begin_shared_frames(self, width=None, height=None):
        self._shared_writer = SharedFrameWriter.create(64, 48, slots=3)
        self._shared_writer.write(Image.new("RGB", (64, 48), (1, 2, 3)), time.time())
        return self._shared_writer.name

    def end_shared_frames(self, name=None):
        self.ended.append(name)
        if self._shared_writer is not None:
            self._shared_writer.close()
            self._shared_writer = None


def test_engine_begin_end_controller_capture_restores_fps():
    engine = AirDriveEngine(_Bridge())
    cap = _FakeCapturer()
    engine.capturer = cap
    engine.ring = SimpleNamespace(newest=lambda: SimpleNamespace(width=64, height=48))
    engine._frame_is_fresh = lambda frame: True
    engine._task_active = True

    async def main():
        token = await engine.begin_controller_capture()
        assert token and token["name"]
        assert cap.fps == 30.0
        assert engine._controller_capture_depth == 1
        await engine.end_controller_capture(token)
        assert cap.fps == 6.0
        assert cap.ended == [token["name"]]
        assert engine._controller_capture_depth == 0

    asyncio.run(main())


class _EngineFake:
    def __init__(self):
        self.bridge = _Bridge()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1920.0, 1080.0, 1.0)
        self._shutdown_requested = False
        self.steps = []
        self.states = []
        self.began = 0
        self.ended = 0
        self.frames = 0

    async def _fresh_frame(self, timeout=1.0):
        self.frames += 1
        return Frame(b"jpeg", 1280, 720, time.time(), self.frames, self.display)

    def _step_start(self, label):
        self.steps.append(("start", label))

    def _step_end(self, ok, dur):
        self.steps.append(("end", bool(ok), dur))

    def _set_state(self, state, detail=""):
        self.states.append((state, detail))

    def _log(self, line):
        self.bridge.log.emit(line)

    async def begin_controller_capture(self):
        self.began += 1
        return {"name": "shared-test-buffer", "width": 1280, "height": 720}

    async def end_controller_capture(self, token=None):
        self.ended += 1


def test_desktop_controller_uses_shared_frames_and_streams_progress(monkeypatch):
    engine = _EngineFake()
    gate = SimpleNamespace(confirmations=False)
    host = PiToolHost(
        engine,
        executor=SimpleNamespace(execute=None),
        killswitch=SimpleNamespace(stopped=False),
        gate=gate,
        mode="drive",
        task_text="play a game",
    )
    calls = []

    async def fake_run(code, config, *, timeout_s=None, progress_cb=None, cancel_event=None):
        calls.append((code, config))
        if progress_cb:
            progress_cb({"type": "log", "line": "state=playing", "elapsed_s": 0.3})
            progress_cb(
                {
                    "type": "progress",
                    "elapsed_s": 1.2,
                    "frames": 20,
                    "fps": 24.5,
                    "keys": 3,
                    "mouse": 0,
                    "inputs": 3,
                }
            )
        return {
            "ok": True,
            "status": "finished",
            "result": "score 25",
            "error": "",
            "logs": ["state=playing"],
            "counts": {"frames": 20, "keys": 3, "mouse": 0, "typed_chars": 0, "scrolls": 0},
            "stats": {
                "frames": 20,
                "fps": 24.5,
                "grab_ms_p50": 31.2,
                "grab_ms_p95": 42.0,
                "inputs": 3,
                "keys": 3,
                "mouse": 0,
                "elapsed_s": 1.2,
                "backend": "shared",
                "screen_changes": 18,
            },
            "input_events": [{"t": 0.2, "kind": "key", "detail": "right"}],
            "state_keys": ["board"],
            "stdout": "",
            "stderr": "",
            "exit_code": 0,
            "duration_ms": 1250.0,
            "timed_out": False,
        }

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    code = "def run(api):\n    api.finish('score 25')\n"
    res = asyncio.run(
        host.call("desktop_controller", {"code": code, "seconds": 10, "description": "play"}, "id")
    )
    assert res["isError"] is False, res
    assert calls, "controller did not run"
    cfg = calls[0][1]
    assert cfg["shared_frame_name"] == "shared-test-buffer"
    assert cfg["worker_key"].startswith("airdrive-")
    assert cfg["reset_state"] is True
    assert engine.began == 1 and engine.ended == 1
    assert any(s[0] == "start" and "Controller: play" in s[1] for s in engine.steps)
    assert any(s[0] == "end" and s[1] is True for s in engine.steps)
    assert any("24 fps" in d for st, d in engine.states if st == "working")
    assert "Telemetry: fps=24.5" in res["text"]
    assert "grab_p50=31.2ms" in res["text"]
    assert "Inputs (last 12):" in res["text"]
    assert res["details"]["stats"]["backend"] == "shared"
    assert res["details"]["state_keys"] == ["board"]

    # Second controller call in the same task reuses worker state.
    asyncio.run(host.call("desktop_controller", {"code": code, "seconds": 10}, "id2"))
    assert calls[1][1]["reset_state"] is False


def test_desktop_controller_clears_steer_before_awaits(monkeypatch):
    import threading

    class _SlowFrameEngine(_EngineFake):
        def __init__(self):
            super().__init__()
            self.host = None

        async def _fresh_frame(self, timeout=1.0):
            # Simulate a user steer arriving while the controller setup is
            # awaiting the initial frame.
            self.host.steer_signal.set()
            return await super()._fresh_frame(timeout)

    engine = _SlowFrameEngine()
    host = PiToolHost(
        engine,
        executor=SimpleNamespace(execute=None),
        killswitch=SimpleNamespace(stopped=False),
        gate=SimpleNamespace(confirmations=False),
        mode="drive",
        task_text="play a game",
    )
    host.steer_signal = threading.Event()
    engine.host = host
    seen_cancel = []

    async def fake_run(code, config, *, timeout_s=None, progress_cb=None, cancel_event=None):
        seen_cancel.append(bool(cancel_event is not None and cancel_event.is_set()))
        return {
            "ok": True,
            "status": "steered",
            "result": "",
            "error": "",
            "logs": [],
            "counts": {},
            "stats": {},
            "input_events": [],
            "state_keys": [],
            "stdout": "",
            "stderr": "",
            "exit_code": 0,
            "duration_ms": 50.0,
            "timed_out": False,
        }

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    res = asyncio.run(
        host.call("desktop_controller", {"code": "def run(api): pass\n", "seconds": 5}, "steer")
    )
    assert seen_cancel == [True]
    assert res["isError"] is False
    assert "stopped early because the user sent a new instruction" in res["text"]
    assert "Do not retry it" in res["text"]


def test_guide_prompt_with_frame_omits_drive_scene_controller_summary():
    from airdrive.pi_harness import PiHarness

    async def main():
        engine = SimpleNamespace(_pointer_frame=lambda frame: None, _recent_tasks=[])
        harness = PiHarness(
            SimpleNamespace(started=True),
            engine=engine,
            host=SimpleNamespace(),
            model="muse-ember-1.1",
            effort="low",
            mode="guide",
        )
        frame = Frame(b"not-an-image", 1280, 720, 1.0, 1, DisplayGeometry(0, 0.0, 0.0, 1920.0, 1080.0, 1.0))
        prompt = harness._compose_prompt("teach me this", frame)
        assert "Scene colors" not in prompt
        assert "desktop_controller" not in prompt

    asyncio.run(main())


def test_pi_harness_exposes_and_sets_steer_signal():
    from airdrive.pi_harness import PiHarness

    class _Service:
        started = True

        async def steer(self, *, text, images=None, timeout=8.0):
            return {"ok": True}

    async def main():
        host = SimpleNamespace()
        engine = SimpleNamespace(_pointer_frame=lambda frame: None, _recent_tasks=[])
        harness = PiHarness(
            _Service(),
            engine=engine,
            host=host,
            model="muse-ember-1.1",
            effort="low",
            mode="drive",
        )
        assert host.steer_signal is harness._steer_signal
        harness._running = True
        harness._stopped = False
        harness.add_utterance("open amazon instead")
        assert harness._steer_signal.is_set()
        # Let the background steer task finish cleanly.
        await asyncio.sleep(0.05)

    asyncio.run(main())
