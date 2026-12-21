"""Wave 3 boot performance tests: capture/Pi start early, optimistic boot submit."""
from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import airdrive.engine as engine_mod
from airdrive.core.capture.displays import DisplayGeometry
from airdrive.engine import AirDriveEngine


class _Signal:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def emit(self, *args) -> None:
        self.calls.append(args)


class _Bridge:
    def __init__(self) -> None:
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


class _FakeBrain:
    _running = True

    def __init__(self) -> None:
        self.utterances: list[str] = []

    def add_utterance(self, text: str) -> None:
        self.utterances.append(text)


def _engine() -> AirDriveEngine:
    engine = AirDriveEngine(_Bridge())
    engine._shutdown_requested = False
    return engine


def _cfg():
    return SimpleNamespace(
        stt="",
        stt_language="en",
        provider="",
        reasoning_effort="",
        decider="local",
        display=None,
        exclude_bundle_ids=(),
        ring_size=8,
        max_edge=1280,
        jpeg_quality=70,
        change_threshold=2.0,
        heartbeat_s=2.0,
        fps=4.0,
        mask_sensitive_windows=False,
        sensitive_window_apps=[],
        risk_threshold=0.6,
        risk_timeout_s=2.5,
        risk_check="local",
        confirmations=False,
        risk_fast_path=False,
        max_seconds=10.0,
        public_dict=lambda: {},
    )


def _patch_capture(monkeypatch, engine, events: list[str]):
    class FakeCapturer:
        def __init__(self, *args, **kwargs):
            self.started = False

        def start(self):
            self.started = True
            events.append("capture started")

        def stop(self):
            events.append("capture stopped")

        def set_fps(self, fps):
            pass

    monkeypatch.setattr(engine_mod, "load_config", lambda path, overrides: _cfg())
    monkeypatch.setattr(engine_mod, "get_provider", lambda spec, cfg: SimpleNamespace(name="fake", base_url="", _key=None))
    monkeypatch.setattr(engine_mod, "get_decider", lambda name, cfg: SimpleNamespace(name="local"))
    monkeypatch.setattr(engine_mod, "pick_display", lambda display: DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0))
    monkeypatch.setattr(engine_mod, "make_backend", lambda kind, exclude: SimpleNamespace(name="fake-backend"))
    monkeypatch.setattr(engine_mod, "window_mask", SimpleNamespace(make_masker=lambda c: object()))
    monkeypatch.setattr(engine_mod, "Capturer", FakeCapturer)
    monkeypatch.setattr(engine_mod, "aclose_all", _async_noop)
    monkeypatch.setattr(engine_mod.services, "stop_services", lambda proc: None)


async def _async_noop(*args, **kwargs):
    return None


def test_capture_and_pi_warm_start_before_slow_services(monkeypatch):
    engine = _engine()
    events: list[str] = []
    _patch_capture(monkeypatch, engine, events)
    service_entered = threading.Event()
    release = threading.Event()

    def ensure_services(log, wait_s, engine_name, model, **kwargs):
        service_entered.set()
        release.wait(5.0)
        events.append("services done")
        return "PROC"

    monkeypatch.setattr(engine_mod.services, "ensure_services", ensure_services)
    engine._start_voice = lambda *a, **k: events.append("voice started")
    engine._idle_state = lambda: None
    engine._tick_elapsed = lambda: asyncio.sleep(60)

    async def go():
        boot = None
        pi_warmed = asyncio.Event()

        async def fake_warm():
            events.append("pi warmed")
            pi_warmed.set()

        engine._warm_pi_sidecar = fake_warm
        try:
            boot = asyncio.create_task(engine._bootstrap())
            for _ in range(200):
                if service_entered.is_set():
                    break
                await asyncio.sleep(0.005)
            assert service_entered.is_set()
            for _ in range(200):
                if "capture started" in events:
                    break
                await asyncio.sleep(0.005)
            assert "capture started" in events
            assert "services done" not in events
            await asyncio.wait_for(pi_warmed.wait(), timeout=1.0)
            assert "services done" not in events
            assert "voice started" not in events

            release.set()
            await asyncio.wait_for(boot, timeout=2.0)
            assert "capture started" in events
            assert events.index("capture started") < events.index("services done")
            assert events.index("pi warmed") < events.index("services done")
            assert events.index("services done") < events.index("voice started")
            assert engine._bootstrap_ok is True
            assert engine._services_proc == "PROC"

            logs = [str(c[0]) for c in engine.bridge.log.calls]
            for milestone in ("boot start", "capture ready", "services ready", "voice ready"):
                assert any(milestone in line and "ms)" in line for line in logs), (milestone, logs)
        finally:
            release.set()
            if boot is not None and not boot.done():
                boot.cancel()
                await asyncio.gather(boot, return_exceptions=True)
            await engine._teardown()

    asyncio.run(go())
    assert engine.capturer.started is True


def test_start_enables_eager_game_prewarm_during_bootstrap(monkeypatch):
    engine = _engine()
    events: list[str] = []
    _patch_capture(monkeypatch, engine, events)
    called: dict = {}

    def fake_services(*a, **k):
        return "PROC"

    async def fake_prewarm(timeout_s: float = 8.0, require_capture: bool = True):
        called["timeout_s"] = timeout_s
        called["require_capture"] = require_capture
        return True

    async def fake_warm():
        return None

    monkeypatch.setattr(engine_mod.services, "ensure_services", fake_services)
    engine._prewarm_game_controller = fake_prewarm
    engine._warm_pi_sidecar = fake_warm
    engine._start_voice = lambda *a, **k: None
    engine._idle_state = lambda: None
    engine._tick_elapsed = lambda: asyncio.sleep(60)
    assert engine._eager_game_prewarm is False

    async def go():
        engine._eager_game_prewarm = True  # what start() sets for real runs
        try:
            await engine._bootstrap()
            await asyncio.sleep(0)
            assert called.get("require_capture") is False
            assert called.get("timeout_s") == 10.0
        finally:
            await engine._teardown()

    asyncio.run(go())


def test_services_failure_is_nonfatal_and_logs_error(monkeypatch):
    engine = _engine()
    events: list[str] = []
    _patch_capture(monkeypatch, engine, events)

    def ensure_services(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(engine_mod.services, "ensure_services", ensure_services)
    engine._warm_pi_sidecar = lambda: asyncio.sleep(0)
    engine._start_voice = lambda *a, **k: events.append("voice started")
    engine._idle_state = lambda: None
    engine._tick_elapsed = lambda: asyncio.sleep(60)

    async def go():
        await engine._bootstrap()
        assert engine._bootstrap_ok is True
        assert engine.capturer.started is True
        assert "voice started" in events
        assert any("Local services: boom" in str(c[0]) for c in engine.bridge.error.calls)
        logs = [str(c[0]) for c in engine.bridge.log.calls]
        assert not any("services ready" in line for line in logs)
        await engine._teardown()

    asyncio.run(go())


def test_warm_pi_sidecar_logs_pi_ready_milestone(monkeypatch):
    engine = _engine()
    engine._boot_t0 = time.monotonic()

    async def fake_ensure():
        return object()

    engine._ensure_pi_service = fake_ensure
    monkeypatch.setattr(engine_mod, "pi_available", lambda: True)
    asyncio.run(engine._warm_pi_sidecar())
    logs = [str(c[0]) for c in engine.bridge.log.calls]
    assert any("pi ready" in line and "ms)" in line for line in logs)


def test_boot_submit_emits_immediately_and_flushes_latest_once(monkeypatch):
    engine = _engine()
    started: list[tuple] = []
    engine._start_task = lambda text, *, from_voice, from_partial: started.append(
        (text, from_voice, from_partial)
    )

    async def no_teardown():
        return None

    engine._teardown = no_teardown
    boot_entered = asyncio.Event()
    release_boot = asyncio.Event()

    async def fake_bootstrap():
        boot_entered.set()
        await release_boot.wait()
        engine._bootstrap_ok = True

    engine._bootstrap = fake_bootstrap

    async def go():
        main_task = asyncio.create_task(engine._main())
        await asyncio.wait_for(boot_entered.wait(), timeout=1.0)

        engine._submit_text("first request")
        assert engine.bridge.transcript.calls == [("you", "first request")]
        assert engine.bridge.state_changed.calls[-1] == ("thinking", "Starting AirDrive…")
        assert engine._boot_pending_text == "first request"
        assert started == []

        engine._submit_text("second request")
        assert engine.bridge.transcript.calls == [
            ("you", "first request"),
            ("you", "second request"),
        ]
        assert engine.bridge.state_changed.calls[-1] == ("thinking", "Starting AirDrive…")
        assert engine._boot_pending_text == "second request"
        assert started == []

        release_boot.set()
        for _ in range(100):
            if started:
                break
            await asyncio.sleep(0.01)
        assert started == [("second request", False, False)]
        # The optimistic echo was not duplicated when the pending text flushed.
        assert engine.bridge.transcript.calls == [
            ("you", "first request"),
            ("you", "second request"),
        ]
        engine._request_shutdown()
        await asyncio.wait_for(main_task, timeout=1.0)

    asyncio.run(go())


def test_submit_during_boot_with_active_task_steers_brain_safely():
    engine = _engine()
    engine._boot_done = False
    engine._task_active = True
    brain = _FakeBrain()
    engine._active_brain = brain

    engine._submit_text("steer now")

    assert engine.bridge.transcript.calls == [("you", "steer now")]
    assert engine.bridge.state_changed.calls == [("thinking", "Starting AirDrive…")]
    assert brain.utterances == ["steer now"]
    assert engine._boot_pending_text is None


def test_input_prewarm_waits_for_boot_and_failures_are_nonfatal(monkeypatch):
    engine = _engine()
    monkeypatch.setattr(engine_mod, "aclose_all", _async_noop)
    monkeypatch.setattr(engine_mod.services, "stop_services", lambda proc: None)
    calls: list[str] = []

    async def bad_ocr():
        calls.append("ocr")
        raise RuntimeError("ocr unavailable")

    async def good_uia():
        calls.append("uia")
        return object()

    engine._ensure_ocr_service_async = bad_ocr
    engine._ensure_uia_service_async = good_uia

    async def go():
        engine._boot_ready_event = asyncio.Event()
        engine._boot_done = False
        engine._bootstrap_ok = True
        engine._schedule_input_prewarm()
        await asyncio.sleep(0.02)
        assert calls == []
        engine._boot_done = True
        engine._boot_ready_event.set()
        await asyncio.wait_for(engine._input_warm_task, timeout=1.0)
        assert calls == ["ocr", "uia"]
        await engine._teardown()

    asyncio.run(go())


def test_teardown_cancels_background_boot_tasks(monkeypatch):
    engine = _engine()
    monkeypatch.setattr(engine_mod, "aclose_all", _async_noop)
    monkeypatch.setattr(engine_mod.services, "stop_services", lambda proc: None)

    async def go():
        engine._pi_warm_task = asyncio.create_task(asyncio.sleep(60))
        engine._services_task = asyncio.create_task(asyncio.sleep(60))
        engine._input_warm_task = asyncio.create_task(asyncio.sleep(60))
        engine._ticker = asyncio.create_task(asyncio.sleep(60))
        tasks = [
            engine._pi_warm_task,
            engine._services_task,
            engine._input_warm_task,
            engine._ticker,
        ]
        await asyncio.sleep(0)
        await engine._teardown()
        assert all(task.done() for task in tasks)
        assert engine._pi_warm_task is None
        assert engine._services_task is None
        assert engine._input_warm_task is None
        assert engine._ticker is None
        current = asyncio.current_task()
        assert [t for t in asyncio.all_tasks() if t is not current and not t.done()] == []

    asyncio.run(go())
