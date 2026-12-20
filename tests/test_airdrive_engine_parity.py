"""Skydive-parity engine behavior: fastpath precedence, OCR cache, voice steering."""
from __future__ import annotations

import asyncio

import airdrive.engine as engine_mod
from airdrive import ocr
from airdrive.core.types import Frame
from airdrive.engine import AirDriveEngine


class _Signal:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def emit(self, *args) -> None:
        self.calls.append(args)


class _FakeBridge:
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
        ):
            setattr(self, name, _Signal())


def _engine() -> AirDriveEngine:
    return AirDriveEngine(_FakeBridge())


def test_task_body_runs_local_fastpath_before_pi(monkeypatch):
    engine = _engine()
    calls: list[tuple] = []

    async def try_local(text, *, from_voice):
        calls.append(("local", text, from_voice))
        return True

    async def body_pi(text, *, from_voice, from_partial):
        calls.append(("pi", text, from_voice, from_partial))
        return True

    engine._try_local_task = try_local
    engine._task_body_pi = body_pi
    engine._shutdown_requested = False
    engine._task_active = True
    monkeypatch.setattr(engine_mod, "pi_available", lambda: True)

    engine._shutdown_requested = True
    asyncio.run(engine._task_body("scroll down", from_voice=True, from_partial=False))
    assert calls == [("local", "scroll down", True)]
    assert engine._task_active is False
    assert engine._pending_inputs == []


def test_task_body_local_failure_clears_task_active():
    engine = _engine()

    async def boom(text, *, from_voice):
        raise RuntimeError("local exploded")

    engine._try_local_task = boom
    engine._shutdown_requested = False
    engine._task_active = True
    import pytest

    with pytest.raises(RuntimeError, match="local exploded"):
        asyncio.run(engine._task_body("scroll down", from_voice=False, from_partial=False))
    assert engine._task_active is False


def test_local_screenshot_is_refused_in_guide_mode(monkeypatch):
    from types import SimpleNamespace

    engine = _engine()
    engine._bootstrap_ok = True
    engine.mode = "guide"
    engine._shutdown_requested = False
    called: list[str] = []

    async def screenshot(mode):
        called.append(mode)
        return True

    engine._handle_screenshot = screenshot
    monkeypatch.setattr(
        engine_mod.fastpath, "parse_local", lambda *args, **kwargs: SimpleNamespace(kind="screenshot")
    )
    assert asyncio.run(engine._try_local_task("take a screenshot", from_voice=True)) is engine_mod.LocalOutcome.MISS
    assert called == []


def test_local_fastpath_failure_before_action_falls_back_to_planner(monkeypatch):
    from types import SimpleNamespace

    engine = _engine()
    engine._bootstrap_ok = True
    engine.mode = "drive"
    engine._shutdown_requested = False
    engine.bridge.log.calls.clear()

    async def boom(parsed, mode):
        raise engine_mod._LocalFailure("No screen frame is available yet.")

    engine._handle_instant = boom
    parsed = SimpleNamespace(
        kind="instant", intent=SimpleNamespace(kind="scroll"), raw="scroll down"
    )
    monkeypatch.setattr(engine_mod.fastpath, "parse_local", lambda *args, **kwargs: parsed)
    monkeypatch.setattr(engine, "_numbers_active", lambda: False)
    assert asyncio.run(engine._try_local_task("scroll down", from_voice=True)) is engine_mod.LocalOutcome.MISS
    assert engine.bridge.error.calls == []
    assert any("using planner" in c[0] for c in engine.bridge.log.calls)


def test_local_fastpath_failure_after_action_stops_with_error(monkeypatch):
    from types import SimpleNamespace

    engine = _engine()
    engine._bootstrap_ok = True
    engine.mode = "drive"
    engine._shutdown_requested = False
    engine.bridge.log.calls.clear()

    async def boom(parsed, mode):
        raise engine_mod._LocalTerminalFailure("Executor failed")

    engine._handle_instant = boom
    parsed = SimpleNamespace(
        kind="instant", intent=SimpleNamespace(kind="scroll"), raw="scroll down"
    )
    monkeypatch.setattr(engine_mod.fastpath, "parse_local", lambda *args, **kwargs: parsed)
    monkeypatch.setattr(engine, "_numbers_active", lambda: False)
    assert asyncio.run(engine._try_local_task("scroll down", from_voice=True)) is engine_mod.LocalOutcome.FAILED
    assert engine.bridge.error.calls
    assert any("local task failed" in c[0] for c in engine.bridge.log.calls)


def test_unlisted_local_open_falls_through_to_planner(monkeypatch):
    from types import SimpleNamespace

    engine = _engine()
    engine._bootstrap_ok = True
    engine.mode = "drive"
    engine._shutdown_requested = False
    called: list[str] = []

    async def instant(parsed, mode):
        called.append(mode)
        return True

    engine._handle_instant = instant
    parsed = SimpleNamespace(
        kind="instant", intent=SimpleNamespace(kind="open", text="Some Unlisted App")
    )
    monkeypatch.setattr(engine_mod.fastpath, "parse_local", lambda *args, **kwargs: parsed)
    monkeypatch.setattr(
        engine_mod.open_targets,
        "resolve_target",
        lambda text: (_ for _ in ()).throw(engine_mod.open_targets.OpenTargetNotFound("not found")),
    )
    assert asyncio.run(engine._try_local_task("open Some Unlisted App", from_voice=True)) is engine_mod.LocalOutcome.MISS
    assert called == []


def test_task_body_falls_back_to_pi_when_local_returns_false(monkeypatch):
    engine = _engine()
    calls: list[tuple] = []

    async def try_local(text, *, from_voice):
        calls.append(("local", text))
        return False

    async def body_pi(text, *, from_voice, from_partial):
        calls.append(("pi", text, from_voice, from_partial))
        return True

    engine._try_local_task = try_local
    engine._task_body_pi = body_pi
    engine._shutdown_requested = False
    engine._task_active = True
    monkeypatch.setattr(engine_mod, "pi_available", lambda: True)

    asyncio.run(engine._task_body("open the settings and turn on dark mode",
                                  from_voice=False, from_partial=False))
    assert calls == [
        ("local", "open the settings and turn on dark mode"),
        ("pi", "open the settings and turn on dark mode", False, False),
    ]


def test_task_body_resolves_partial_final_before_local_and_pi(monkeypatch):
    engine = _engine()
    engine._queue_pending_input("open downloads")
    engine._shutdown_requested = False
    engine._task_active = True
    calls: list[tuple] = []

    async def try_local(text, *, from_voice):
        calls.append(("local", text, from_voice))
        return False

    async def body_pi(text, *, from_voice, from_partial):
        calls.append(("pi", text, from_voice, from_partial))
        return True

    engine._try_local_task = try_local
    engine._task_body_pi = body_pi
    monkeypatch.setattr(engine_mod, "pi_available", lambda: True)

    asyncio.run(engine._task_body("open down", from_voice=True, from_partial=True))
    assert calls == [
        ("local", "open downloads", True),
        ("pi", "open downloads", True, False),
    ]
    assert engine._pending_inputs == []
    assert engine.bridge.task_changed.calls == [("open downloads",)]


def test_read_ocr_caches_per_frame_seq_and_clears_stale():
    engine = _engine()

    class FakeOcr:
        def __init__(self):
            self.calls: list[tuple[bytes, int, int]] = []

        async def read(self, jpeg, width, height):
            self.calls.append((jpeg, width, height))
            line = ocr.OcrLine(words=(ocr.OcrWord("Save", 1, 2, 30, 10),))
            return ocr.OcrResult(lines=(line,), width=width, height=height)

    svc = FakeOcr()
    engine._ocr = svc
    frame = Frame(b"jpeg-1", 100, 50, 0.0, 1)
    same_frame_seq = Frame(b"jpeg-1", 100, 50, 0.1, 1)
    next_frame = Frame(b"jpeg-2", 100, 50, 0.2, 2)

    async def go():
        first = await engine._read_ocr(frame)
        second = await engine._read_ocr(same_frame_seq)
        assert first is second
        assert svc.calls == [(b"jpeg-1", 100, 50)]

        third = await engine._read_ocr(next_frame)
        assert third is not first
        assert svc.calls == [(b"jpeg-1", 100, 50), (b"jpeg-2", 100, 50)]
        assert (2, 100, 50) in engine._ocr_cache
        assert (1, 100, 50) not in engine._ocr_cache

        # A different size at the same seq is a distinct key.
        await engine._read_ocr(Frame(b"jpeg-3", 200, 50, 0.3, 2))
        assert svc.calls[-1] == (b"jpeg-3", 200, 50)

        # The cache is bounded.
        for width in range(10):
            await engine._read_ocr(Frame(b"jpeg-w", width + 1, 50, 0.4, 3))
        assert len(engine._ocr_cache) <= engine_mod._OCR_CACHE_MAX

    asyncio.run(go())


def test_read_ocr_fallback_is_not_cached():
    engine = _engine()

    class BrokenOcr:
        def __init__(self):
            self.calls = 0

        async def read(self, jpeg, width, height):
            self.calls += 1
            raise RuntimeError("ocr down")

    svc = BrokenOcr()
    engine._ocr = svc
    frame = Frame(b"jpeg", 64, 32, 0.0, 5)

    async def go():
        a = await engine._read_ocr(frame)
        b = await engine._read_ocr(frame)
        assert (a.width, a.height) == (64, 32)
        assert (b.width, b.height) == (64, 32)
        assert svc.calls == 2

    asyncio.run(go())


def test_voice_partial_steers_active_brain_and_final_dedups():
    engine = _engine()
    engine._shutdown_requested = False
    engine._task_active = True

    class FakeBrain:
        _running = True

        def __init__(self):
            self.utterances: list[str] = []

        def add_utterance(self, text: str) -> None:
            self.utterances.append(text)

    brain = FakeBrain()
    engine._active_brain = brain

    async def go():
        await engine._voice_intent("Open   Settings")
        assert brain.utterances == []  # coalesced briefly (newest wins)
        await asyncio.sleep(0.55)
        assert brain.utterances == ["Open   Settings"]

        # Same utterance, different case/whitespace: duplicate final is skipped.
        await engine._voice_final("open settings")
        assert brain.utterances == ["Open   Settings"]

        # A paraphrased final flushes the pending partial, then dedups.
        await engine._voice_intent("scroll down")
        await engine._voice_final("scroll down please")
        assert brain.utterances == [
            "Open   Settings",
            "scroll down",
        ]

    asyncio.run(go())


def test_voice_intent_stop_calls_stop_task_immediately():
    engine = _engine()
    engine._shutdown_requested = False
    engine._task_active = True
    engine._active_brain = None
    stops: list[bool] = []
    engine.stop_task = lambda: stops.append(True)

    async def go():
        await engine._voice_intent("Stop")
        await engine._voice_final("stop")

    asyncio.run(go())
    assert stops == [True]


def test_voice_level_emits_bridge_level():
    engine = _engine()
    engine._voice_level(0.42)
    assert engine.bridge.level.calls == [(0.42,)]


def test_warm_pi_sidecar_calls_ensure(monkeypatch):
    engine = _engine()
    engine._shutdown_requested = False
    calls: list[bool] = []

    async def fake_ensure():
        calls.append(True)
        return object()

    engine._ensure_pi_service = fake_ensure
    monkeypatch.setattr(engine_mod, "pi_available", lambda: True)
    asyncio.run(engine._warm_pi_sidecar())
    assert calls == [True]
