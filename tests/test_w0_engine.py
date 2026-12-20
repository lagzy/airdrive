"""Wave 0 engine tests: voice switching, monitor/capture fail-closed, native OCR, queueing."""
from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

import airdrive.engine as engine_mod
from airdrive import ocr
from airdrive.core.capture.ring import FrameRing
from airdrive.core.clock import SessionClock
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.engine import AirDriveEngine


class _Signal:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def emit(self, *args) -> None:
        self.calls.append(args)


class _Bridge:
    def __init__(self, *, stt_signal: bool = True) -> None:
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
        ):
            setattr(self, name, _Signal())
        if stt_signal:
            self.stt_model_changed = _Signal()


def _engine(*, stt_signal: bool = True) -> AirDriveEngine:
    engine = AirDriveEngine(_Bridge(stt_signal=stt_signal))
    engine._shutdown_requested = False
    return engine


def _voice_ready(engine: AirDriveEngine) -> None:
    engine.cfg = SimpleNamespace(
        stt="whisper-local:parakeet-tdt-0.6b-v2-int8",
        partial_every_s=0.4,
        heartbeat_s=2.0,
    )
    engine.decider = None
    engine.talk_mode = "auto"
    engine.voice_mode = "voice"
    engine.muted_user = False
    engine.mic_device = "auto"
    engine._switching_stt = False


def _fake_voice_factory(order: list, *, pause: float = 0.0):
    created = []

    class FakeVoiceController:
        def __init__(self, cfg, decider, **kwargs):
            self.id = len(created)
            self.stopped = False
            self.muted = False
            self.active = False
            self.kwargs = kwargs
            created.append(self)

        async def run(self):
            self.active = True
            try:
                if pause:
                    await asyncio.sleep(pause)
                await asyncio.Event().wait()
            finally:
                self.active = False

        def set_stop(self):
            self.stopped = True
            order.append(("stop_voice", self.id))

        def set_muted(self, muted):
            self.muted = bool(muted)

        def flush_now(self):
            return

    return FakeVoiceController, created


# ------------------------------------------------------------------ defaults / D2
def test_default_stt_fallback_is_parakeet():
    assert AirDriveEngine(_Bridge()).stt_model == "parakeet"
    assert AirDriveEngine(_Bridge(), stt_model="not-a-model").stt_model == "parakeet"
    assert AirDriveEngine(_Bridge(), stt_model="gigaam").stt_model == "gigaam"


def test_stt_switch_checks_model_before_stopping_old_services(monkeypatch):
    order: list = []
    fake_cls, created = _fake_voice_factory(order)
    monkeypatch.setattr(engine_mod, "VoiceController", fake_cls)

    monkeypatch.setattr(
        engine_mod.services,
        "ensure_model_ready",
        lambda engine, log=None, cancel_check=None: order.append(("model_ready", engine)),
    )
    monkeypatch.setattr(
        engine_mod.services,
        "ensure_services",
        lambda log, wait_s, engine, model, **kwargs: (order.append(("start_services", engine, model)), "NEWPROC")[1],
    )
    monkeypatch.setattr(
        engine_mod.services,
        "stop_services",
        lambda proc: order.append(("stop_services", proc)),
    )
    monkeypatch.setattr(
        engine_mod.services,
        "stop_all_servers",
        lambda: order.append(("stop_all",)),
    )

    engine = _engine()
    _voice_ready(engine)
    engine._services_proc = "OLDPROC"

    async def go():
        engine._start_voice()
        await asyncio.sleep(0)
        old_voice = engine._voice
        assert old_voice is created[0]
        await engine._restart_voice_stack("gigaam")

        assert ("model_ready", "gigaam") in order
        i_ready = order.index(("model_ready", "gigaam"))
        i_stop_services = order.index(("stop_services", "OLDPROC"))
        i_stop_all = order.index(("stop_all",))
        i_start = order.index(("start_services", "gigaam", "gigaam-v4-rnnt-int8"))
        assert i_ready < i_stop_services < i_stop_all < i_start
        assert old_voice.stopped is True
        assert ordered_stop_after_ready(order, old_voice.id, i_ready)
        assert engine.stt_model == "gigaam"
        assert engine.cfg.stt == engine_mod.STT_MODELS["gigaam"]["spec"]
        assert engine._services_proc == "NEWPROC"
        assert engine.bridge.stt_model_changed.calls == [("gigaam",)]
        assert engine._voice is not old_voice
        assert engine._voice.active or engine._voice_task is not None
        await engine._stop_voice()

    asyncio.run(go())


def ordered_stop_after_ready(order: list, voice_id: int, i_ready: int) -> bool:
    try:
        i_stop = order.index(("stop_voice", voice_id))
    except ValueError:
        return False
    return i_stop > i_ready


def test_stt_download_failure_keeps_old_voice_and_service(monkeypatch):
    order: list = []
    fake_cls, created = _fake_voice_factory(order)
    monkeypatch.setattr(engine_mod, "VoiceController", fake_cls)
    monkeypatch.setattr(
        engine_mod.services,
        "ensure_model_ready",
        lambda engine, log=None, cancel_check=None: (_ for _ in ()).throw(
            RuntimeError("download failed")
        ),
    )
    monkeypatch.setattr(
        engine_mod.services,
        "stop_services",
        lambda proc: order.append(("stop_services", proc)),
    )
    monkeypatch.setattr(
        engine_mod.services,
        "stop_all_servers",
        lambda: order.append(("stop_all",)),
    )
    monkeypatch.setattr(
        engine_mod.services,
        "ensure_services",
        lambda *a, **k: order.append(("start_services",)) or "BAD",
    )

    engine = _engine()
    _voice_ready(engine)
    engine._services_proc = "OLDPROC"

    async def go():
        engine._start_voice()
        await asyncio.sleep(0)
        old_voice = engine._voice
        old_cfg = engine.cfg.stt
        await engine._restart_voice_stack("gigaam")
        assert engine.stt_model == "parakeet"
        assert engine.cfg.stt == old_cfg
        assert engine._services_proc == "OLDPROC"
        assert engine._voice is old_voice
        assert old_voice.stopped is False
        assert old_voice.active or engine._voice_task is not None
        assert order == []
        # Failure resyncs optimistic UI/dialog state back to the active model.
        assert engine.bridge.stt_model_changed.calls == [("parakeet",)]
        assert any("Speech model switch failed" in c[0] for c in engine.bridge.error.calls)
        await engine._stop_voice()

    asyncio.run(go())


def test_stt_switch_queued_when_task_active(monkeypatch):
    calls: list = []
    monkeypatch.setattr(
        engine_mod.services,
        "ensure_model_ready",
        lambda *a, **k: calls.append(("model_ready", a[0])),
    )
    engine = _engine()
    _voice_ready(engine)
    engine._task_active = True

    async def go():
        await engine._set_stt_model_async("gigaam")
        assert engine._pending_stt_model == "gigaam"
        assert engine.stt_model == "parakeet"
        assert calls == []
        assert any("queued" in c[0] for c in engine.bridge.error.calls)

        # Selecting the already-active model clears the queued switch.
        await engine._set_stt_model_async("parakeet")
        assert engine._pending_stt_model is None

    asyncio.run(go())


def test_stt_switch_defers_when_task_starts_during_download(monkeypatch):
    order: list = []
    fake_cls, created = _fake_voice_factory(order)
    monkeypatch.setattr(engine_mod, "VoiceController", fake_cls)
    engine = _engine()
    _voice_ready(engine)

    def ensure_ready(engine_name, log=None, cancel_check=None):
        order.append(("model_ready", engine_name))
        engine._task_active = True

    monkeypatch.setattr(engine_mod.services, "ensure_model_ready", ensure_ready)
    monkeypatch.setattr(
        engine_mod.services,
        "stop_services",
        lambda proc: order.append(("stop_services", proc)),
    )
    monkeypatch.setattr(
        engine_mod.services,
        "stop_all_servers",
        lambda: order.append(("stop_all",)),
    )

    async def go():
        engine._start_voice()
        await asyncio.sleep(0)
        old_voice = engine._voice
        await engine._restart_voice_stack("gigaam")
        assert engine._pending_stt_model == "gigaam"
        assert engine.stt_model == "parakeet"
        assert engine._voice is old_voice
        assert old_voice.stopped is False
        assert not any(name in ("stop_services", "stop_all") for name, *_ in order)
        assert not engine.bridge.stt_model_changed.calls
        await engine._stop_voice()

    asyncio.run(go())


# ------------------------------------------------------------------ R2 voice ownership
def test_voice_restarts_are_serialized_without_orphaning_controllers(monkeypatch):
    order: list = []
    fake_cls, created = _fake_voice_factory(order)
    monkeypatch.setattr(engine_mod, "VoiceController", fake_cls)

    entered = threading.Event()
    release = threading.Event()

    def ensure_ready(engine_name, log=None, cancel_check=None):
        order.append(("model_ready", engine_name))
        entered.set()
        release.wait(2.0)

    monkeypatch.setattr(engine_mod.services, "ensure_model_ready", ensure_ready)
    monkeypatch.setattr(
        engine_mod.services,
        "ensure_services",
        lambda *a, **k: "NEWPROC",
    )
    monkeypatch.setattr(engine_mod.services, "stop_services", lambda proc: None)
    monkeypatch.setattr(engine_mod.services, "stop_all_servers", lambda: None)

    engine = _engine()
    _voice_ready(engine)

    async def go():
        switch = asyncio.create_task(engine._restart_voice_stack("gigaam"))
        for _ in range(100):
            if entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered.is_set()

        mic = asyncio.create_task(engine._restart_voice_only())
        await asyncio.sleep(0.05)
        assert not mic.done(), "mic restart must wait for the STT switch lock"
        release.set()
        await asyncio.gather(switch, mic)

        assert len(created) == 2
        active = [voice for voice in created if voice.active or engine._voice is voice]
        assert active == [engine._voice]
        assert engine._voice is created[-1]
        assert engine._voice is not None
        assert engine._voice_task is not None
        assert engine._voice_generation == 2
        await engine._stop_voice()

    asyncio.run(go())


def test_start_voice_respects_ownership_and_generation(monkeypatch):
    order: list = []
    fake_cls, created = _fake_voice_factory(order)
    monkeypatch.setattr(engine_mod, "VoiceController", fake_cls)
    engine = _engine()
    _voice_ready(engine)

    async def go():
        engine._voice_generation = 3
        engine._start_voice(generation=2)
        assert created == []
        engine._voice_restart_active = True
        engine._start_voice()
        assert created == []
        engine._start_voice(generation=3)
        assert len(created) == 1
        first = created[0]
        engine._start_voice(generation=3)
        assert len(created) == 1
        assert engine._voice is first
        engine._voice_restart_active = False
        await engine._stop_voice()

    asyncio.run(go())


def test_pending_inputs_harvested_in_order_on_local_teardown():
    engine = _engine()
    engine._task_active = True
    engine._queue_pending_input("first instruction")
    engine._queue_pending_input("second instruction")
    submitted: list[str] = []
    engine._submit_text = lambda text: submitted.append(text)

    async def try_local(text, *, from_voice):
        return True

    engine._try_local_task = try_local

    async def go():
        await engine._task_body("do the thing", from_voice=False, from_partial=False)
        await asyncio.sleep(0.2)

    asyncio.run(go())
    assert submitted == ["first instruction\nsecond instruction"]
    assert engine._pending_inputs == []


# ------------------------------------------------------------------ R3 monitor health
class _FakeMonitor:
    def __init__(self, *, error: str | None = None, healthy: bool = True):
        self._error = error
        self._healthy = healthy
        self.started = False
        self.stopped = False
        self.user_events = 0

    @property
    def error(self) -> str | None:
        return self._error

    def start(self):
        self.started = True
        return self

    def is_healthy(self) -> bool:
        return self._healthy

    def stop(self):
        self.stopped = True

    def idle_for(self) -> float:
        return 0.0


def _prep_pi_engine(monkeypatch, *, mode: str = "drive", release_hook=None):
    engine = _engine()
    engine._task_active = True
    engine.mode = mode
    engine.planner_model = "muse-ember-1.1"
    engine.reasoning_effort = ""
    engine.action_speed = "balanced"
    engine.confirm_mode = "yolo"
    engine.custom_instructions = ""
    engine.decider = None
    engine.cfg = SimpleNamespace(
        risk_threshold=1.5,
        risk_timeout_s=1.0,
        risk_check="local",
        confirmations=False,
        risk_fast_path=False,
        max_seconds=10.0,
        heartbeat_s=2.0,
    )
    engine.clock = SessionClock()
    engine.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)

    async def ensure_service():
        return object()

    engine._ensure_pi_service = ensure_service

    class FakeExecutor:
        def __init__(self, *a, **k):
            self.user_event_count = lambda: 0

        def release_all(self):
            if release_hook is not None:
                release_hook()

    class FakeHost:
        def __init__(self, *a, **k):
            self.task_text = k.get("task_text", "")

        async def call(self, *a, **k):
            return {}

    monkeypatch.setattr(engine_mod, "AirDriveExecutor", FakeExecutor)
    monkeypatch.setattr(engine_mod, "PiToolHost", FakeHost)
    monkeypatch.setattr(engine_mod, "make_input_backend", lambda live: SimpleNamespace())
    monkeypatch.setattr(engine_mod, "SafetyGate", lambda *a, **k: object())
    return engine


def test_pi_monitor_failure_aborts_before_running_harness(monkeypatch):
    engine = _prep_pi_engine(monkeypatch, mode="drive")
    ran: list[str] = []

    class FakeHarness:
        def __init__(self, *a, **k):
            self._running = False

        async def run(self, text):
            ran.append(text)
            return SimpleNamespace(status="done", summary="", turns=0, commands=0, error=None)

        def take_late_utterances(self):
            return []

    monkeypatch.setattr(engine_mod, "PiHarness", FakeHarness)
    unhealthy = _FakeMonitor(error=None, healthy=False)
    monkeypatch.setattr(engine_mod, "UserInputMonitor", lambda *a, **k: unhealthy)

    result = asyncio.run(
        engine._task_body_pi("do something", from_voice=False, from_partial=False)
    )
    assert result is True
    assert ran == []
    assert unhealthy.started is True
    assert unhealthy.stopped is True
    assert any("Input monitor" in c[0] for c in engine.bridge.error.calls)
    assert engine._task_active is False


def test_legacy_monitor_failure_aborts_before_running_brain(monkeypatch, tmp_path):
    engine = _engine()
    engine._task_active = True
    engine.mode = "drive"
    engine.confirm_mode = "yolo"
    engine.action_speed = "balanced"
    engine.decider = None
    engine.decider_name = "local"
    engine.provider = SimpleNamespace(name="fake")
    engine.clock = SessionClock()
    engine.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
    engine.ring = FrameRing()
    engine.stt_model = "parakeet"
    engine.custom_instructions = ""
    engine.cfg = SimpleNamespace(
        runs_dir=tmp_path,
        data_dir=tmp_path,
        risk_threshold=1.5,
        risk_timeout_s=1.0,
        risk_check="local",
        confirmations=False,
        risk_fast_path=False,
        max_seconds=10.0,
        max_tokens=100,
        frames_per_turn=1,
        app_response_timeout_s=1.0,
        coordinate_space="frame",
        stt_language="en",
        turns_for=lambda mode: 3,
        public_dict=lambda: {},
        heartbeat_s=2.0,
    )

    async def try_local(text, *, from_voice):
        return False

    engine._try_local_task = try_local
    monkeypatch.setattr(engine_mod, "pi_available", lambda: False)
    monkeypatch.setattr(engine_mod, "Telemetry", lambda *a, **k: SimpleNamespace(session_id="s", event=lambda *a, **k: None, close=lambda: None))

    class FakeTasks:
        def __init__(self, *a, **k):
            self._rows = {}
            self._next = 1

        def list(self):
            return []

        def add(self, text, activate=True):
            row = SimpleNamespace(id=self._next, status="active")
            self._rows[self._next] = row
            self._next += 1
            return row

        def get(self, row_id):
            return self._rows.get(row_id)

        def done(self, row_id):
            if row_id in self._rows:
                self._rows[row_id].status = "done"

        def close(self):
            return

    class FakeBrain:
        def __init__(self, *a, **k):
            self.hints = []
            self.private_hints = []
            self.task_from_partial = False
            self.takeovers = 0

        async def run(self, text):
            ran.append(text)
            return SimpleNamespace(status="done", summary="", turns=0, commands=0, error=None)

    ran: list[str] = []
    monkeypatch.setattr(engine_mod, "TaskStore", FakeTasks)
    monkeypatch.setattr(engine_mod, "BrainConfig", lambda **k: SimpleNamespace(max_turns=3))
    monkeypatch.setattr(engine_mod, "AirDriveBrain", FakeBrain)
    monkeypatch.setattr(engine_mod, "AirDriveExecutor", lambda *a, **k: SimpleNamespace(user_event_count=lambda: 0, release_all=lambda: None))
    monkeypatch.setattr(engine_mod, "make_input_backend", lambda live: SimpleNamespace())
    monkeypatch.setattr(engine_mod, "SafetyGate", lambda *a, **k: object())
    unhealthy = _FakeMonitor(error="hook failed", healthy=False)
    monkeypatch.setattr(engine_mod, "UserInputMonitor", lambda *a, **k: unhealthy)

    asyncio.run(engine._task_body("open chrome", from_voice=False, from_partial=False))
    assert ran == []
    assert unhealthy.started is True
    assert any("Input monitor" in c[0] and "hook failed" in c[0] for c in engine.bridge.error.calls)


# ------------------------------------------------------------------ R4 capture freshness
def test_capture_lost_callback_is_thread_safe_and_reports():
    engine = _engine()
    thread = threading.Thread(target=engine._on_capture_lost)
    thread.start()
    thread.join(2.0)
    assert engine._capture_lost.is_set()
    assert any("capture lost" in c[0].lower() for c in engine.bridge.log.calls)
    assert any("capture lost" in c[0].lower() for c in engine.bridge.error.calls)


def test_fresh_frame_rejects_stale_and_clears_capture_lost():
    engine = _engine()
    engine.clock = SessionClock()
    engine.cfg = SimpleNamespace(heartbeat_s=2.0)
    ring = FrameRing(4)
    engine.ring = ring
    stale = Frame(b"old", 10, 10, engine.clock.now() - 10.0, 1)
    ring.push(stale, seq=1)

    async def go():
        assert await engine._fresh_frame(timeout=0.02) is None
        engine._capture_lost.set()
        fresh = Frame(b"new", 10, 10, engine.clock.now(), 2)
        ring.push(fresh, seq=2)
        got = await engine._fresh_frame(timeout=0.2)
        assert got is fresh
        assert not engine._capture_lost.is_set()

    asyncio.run(go())


def test_fresh_frame_uses_verified_meta_and_heartbeat_threshold():
    engine = _engine()
    engine.clock = SessionClock()
    engine.cfg = SimpleNamespace(heartbeat_s=5.0)  # threshold = max(2, 2*5) = 10s
    ring = FrameRing(4)
    engine.ring = ring
    now = engine.clock.now()
    ring.push(Frame(b"verified", 10, 10, now - 30.0, 1, meta={"verified_t": now}), seq=1)

    async def go():
        assert (await engine._fresh_frame(timeout=0.01)).jpeg == b"verified"
        ring.push(Frame(b"age8", 10, 10, now - 8.0, 2), seq=2)
        assert (await engine._fresh_frame(timeout=0.01)).jpeg == b"age8"
        ring.push(Frame(b"age11", 10, 10, now - 11.0, 3), seq=3)
        assert await engine._fresh_frame(timeout=0.02) is None

    asyncio.run(go())


def test_fresh_frame_polls_until_a_fresh_frame_arrives():
    engine = _engine()
    engine.clock = SessionClock()
    engine.cfg = SimpleNamespace(heartbeat_s=2.0)
    ring = FrameRing(4)
    engine.ring = ring

    async def go():
        waiter = asyncio.create_task(engine._fresh_frame(timeout=0.5))
        await asyncio.sleep(0.03)
        assert not waiter.done()
        fresh = Frame(b"late", 10, 10, engine.clock.now(), 1)
        ring.push(fresh, seq=1)
        got = await asyncio.wait_for(waiter, timeout=0.5)
        assert got is fresh

    asyncio.run(go())


def test_handle_point_fails_closed_when_no_fresh_frame_or_refresh():
    engine = _engine()
    engine.clock = SessionClock()
    engine.cfg = SimpleNamespace(heartbeat_s=2.0)
    parsed = SimpleNamespace(text="Save", action="point", raw="point at Save")

    async def none_frame(timeout=1.0):
        return None

    engine._fresh_frame = none_frame
    assert asyncio.run(engine._handle_point(parsed, "drive")) is engine_mod.LocalOutcome.MISS

    first = Frame(b"frame", 100, 50, engine.clock.now(), 1)
    frames = [first, None]

    async def flaky(timeout=1.0):
        return frames.pop(0) if frames else None

    async def empty_ocr(frame):
        return ocr.OcrResult(width=frame.width, height=frame.height)

    async def empty_native(frame):
        return ocr.OcrResult(width=frame.width, height=frame.height)

    async def unexpected_uia(label, frame):
        raise AssertionError("must not use an old frame for UIA")

    engine._fresh_frame = flaky
    engine._read_ocr = empty_ocr
    engine._read_ocr_native = empty_native
    engine._read_uia = unexpected_uia
    assert asyncio.run(engine._handle_point(parsed, "drive")) is engine_mod.LocalOutcome.MISS


# ------------------------------------------------------------------ G2 native OCR
def test_read_ocr_native_caches_per_frame_seq_and_scales():
    engine = _engine()
    calls: list[tuple] = []

    class FakeNativeOcr:
        async def read_native(self, png, png_w, png_h, width, height):
            calls.append((png, png_w, png_h, width, height))
            line = ocr.OcrLine(words=(ocr.OcrWord("Save", 12, 6, 20, 10, 0, True),))
            return ocr.OcrResult(lines=(line,), width=width, height=height)

    class FakeCapturer:
        def __init__(self):
            self.grabs = 0

        def native_png(self):
            self.grabs += 1
            return (b"native-png", 200, 100)

    engine._ocr = FakeNativeOcr()
    engine.capturer = FakeCapturer()
    frame = Frame(b"jpeg", 100, 50, 1.0, 11)

    async def go():
        first = await engine._read_ocr_native(frame)
        second = await engine._read_ocr_native(frame)
        assert first is second
        assert first.width == 100 and first.height == 50
        assert engine.capturer.grabs == 1
        assert calls == [(b"native-png", 200, 100, 100, 50)]

        next_frame = Frame(b"jpeg2", 100, 50, 1.1, 12)
        third = await engine._read_ocr_native(next_frame)
        assert third is not first
        assert engine.capturer.grabs == 2
        assert len(calls) == 2

    asyncio.run(go())


def test_read_ocr_native_tolerates_missing_methods_and_failures():
    engine = _engine()
    frame = Frame(b"jpeg", 100, 50, 1.0, 1)

    async def go():
        empty = await engine._read_ocr_native(frame)
        assert empty.empty and empty.width == 100

        class BrokenCapturer:
            def native_png(self):
                raise RuntimeError("grab failed")

        engine.capturer = BrokenCapturer()
        result = await engine._read_ocr_native(frame)
        assert result.empty and result.width == 100

        class NoNativeOcr:
            async def read(self, jpeg, width, height):
                return ocr.OcrResult(width=width, height=height)

        class GoodCapturer:
            def native_png(self):
                return (b"png", 200, 100)

        engine.capturer = GoodCapturer()
        engine._ocr = NoNativeOcr()
        result = await engine._read_ocr_native(Frame(b"jpeg2", 100, 50, 1.1, 2))
        assert result.empty and result.width == 100

    asyncio.run(go())


def test_handle_point_and_find_label_retry_with_native_ocr():
    engine = _engine()
    engine.clock = SessionClock()
    engine.cfg = SimpleNamespace(heartbeat_s=2.0)
    frame = Frame(b"jpeg", 100, 50, 1.0, 7)
    line = ocr.OcrLine(words=(ocr.OcrWord("Save", 10, 10, 20, 10, 0, True),))
    native_result = ocr.OcrResult(lines=(line,), width=100, height=50)
    native_calls = 0

    async def fresh(timeout=1.0):
        return frame

    async def empty_ocr(f):
        return ocr.OcrResult(width=f.width, height=f.height)

    async def native_ocr(f):
        nonlocal native_calls
        native_calls += 1
        return native_result

    async def no_uia(label, f):
        return None

    engine._fresh_frame = fresh
    engine._read_ocr = empty_ocr
    engine._read_ocr_native = native_ocr
    engine._read_uia = no_uia
    engine._active_killswitch = None

    parsed = SimpleNamespace(text="Save", action="point", raw="point at Save")
    assert asyncio.run(engine._handle_point(parsed, "drive")) is engine_mod.LocalOutcome.HANDLED
    assert native_calls == 1
    assert engine.bridge.draw_cmd.calls

    hit, used = asyncio.run(engine._find_label_current("Save", timeout=0.0))
    assert hit is not None and hit.text == "Save"
    assert used is frame
    assert native_calls == 2


# ------------------------------------------------------------------ R9 off-loop service start
def test_ocr_service_start_runs_off_event_loop(monkeypatch):
    engine = _engine()
    started: list[int] = []

    class FakeOcr:
        def start(self):
            started.append(threading.get_ident())
            time.sleep(0.03)

        async def read(self, jpeg, width, height):
            return ocr.OcrResult(width=width, height=height)

    monkeypatch.setattr(engine_mod.ocr, "make_ocr", lambda **k: FakeOcr())
    frame = Frame(b"jpeg", 10, 10, 0.0, 1)

    async def go():
        result = await engine._read_ocr(frame)
        assert result.width == 10

    asyncio.run(go())
    assert started and started[0] != threading.get_ident()
    assert engine._ocr is not None


def test_uia_service_start_runs_off_event_loop(monkeypatch):
    engine = _engine()
    started: list[int] = []

    class FakeResolver:
        def start(self):
            started.append(threading.get_ident())
            time.sleep(0.03)

        async def find(self, label, *, display, frame_w, frame_h):
            return None

    monkeypatch.setattr(engine_mod.uia, "make_resolver", lambda: FakeResolver())
    engine.display = SimpleNamespace(x=0.0, y=0.0, width_pt=100.0, height_pt=50.0)
    frame = Frame(b"jpeg", 100, 50, 0.0, 1)

    asyncio.run(engine._read_uia("Save", frame))
    assert started and started[0] != threading.get_ident()
    assert engine._uia is not None


# ------------------------------------------------------------------ R2 teardown harvest / R7 logs
def test_pi_teardown_harvests_late_and_pending_in_order(monkeypatch):
    engine = _prep_pi_engine(monkeypatch, mode="dry-run")
    submitted: list[str] = []
    engine._submit_text = lambda text: submitted.append(text)

    async def try_local(text, *, from_voice):
        return False

    engine._try_local_task = try_local

    class FakeHarness:
        def __init__(self, *a, **k):
            self._running = False
            self._late = ["late-one"]
            self.taken = 0

        async def run(self, text):
            # A transcript arrives after run starts while the brain is not
            # accepting steering yet: it must survive into follow-up.
            await engine._voice_final("from-run")
            self._running = True
            self._running = False
            return SimpleNamespace(status="done", summary="", turns=1, commands=0, error=None)

        def take_late_utterances(self):
            self.taken += 1
            out = list(self._late)
            self._late.clear()
            return out

    monkeypatch.setattr(engine_mod, "PiHarness", FakeHarness)
    monkeypatch.setattr(
        engine_mod,
        "PiToolHost",
        lambda *a, **k: SimpleNamespace(task_text=k.get("task_text", "")),
    )

    # Simulate a final arriving synchronously in the teardown cleanup window.
    base_executor_cls = engine_mod.AirDriveExecutor

    class TeardownExecutor(base_executor_cls):
        def release_all(self):
            engine._queue_pending_input("teardown-window")
            super().release_all()

    monkeypatch.setattr(engine_mod, "AirDriveExecutor", TeardownExecutor)

    async def go():
        await engine._task_body_pi("do task", from_voice=False, from_partial=False)
        await asyncio.sleep(0.25)

    asyncio.run(go())
    assert submitted == ["late-one\nfrom-run\nteardown-window"]
    assert engine._pending_inputs == []


def test_engine_logs_redact_voice_and_task_transcripts(monkeypatch):
    engine = _engine()
    engine._task_active = True
    debug_calls: list[str] = []
    monkeypatch.setattr(engine_mod, "_debug", lambda msg: debug_calls.append(str(msg)))

    class RunningBrain:
        _running = True

        def __init__(self):
            self.utterances = []

        def add_utterance(self, text):
            self.utterances.append(text)

    engine._active_brain = RunningBrain()
    secret_intent = "my private spoken command"
    secret_final = "another private transcript"
    secret_partial = "hidden partial words"
    secret_task = "typed private request"

    asyncio.run(engine._voice_intent(secret_intent))
    asyncio.run(engine._voice_final(secret_final))
    engine._voice_partial(secret_partial)

    # Task start debug log must not echo the raw request either.
    engine._task_active = True
    engine._shutdown_requested = False

    async def try_local(text, *, from_voice):
        return True

    engine._try_local_task = try_local
    asyncio.run(engine._task_body(secret_task, from_voice=False, from_partial=False))

    logged = [str(c[0]) for c in engine.bridge.log.calls]
    logged += [str(c[0]) for c in engine.bridge.error.calls]
    logged += debug_calls
    joined = "\n".join(logged)
    for secret in (secret_intent, secret_final, secret_partial, secret_task):
        assert secret not in joined
    assert "redacted" in joined
    # Raw transcript display signals are UI-only and stay allowed.
    assert ("you", secret_intent) in engine.bridge.transcript.calls
    assert ("you", secret_final) in engine.bridge.transcript.calls


def test_legacy_provider_targeting_local_proxy_uses_service_token(monkeypatch):
    engine = _engine()
    monkeypatch.setattr(engine_mod.services, "service_token", lambda: "local-token-123")
    proxy = SimpleNamespace(base_url="http://127.0.0.1:8179/v1", _key="go-key")
    engine._bind_provider_auth(proxy)
    assert proxy._key == "local-token-123"
    remote = SimpleNamespace(base_url="https://api.example.com/v1", _key="keep-me")
    engine._bind_provider_auth(remote)
    assert remote._key == "keep-me"
