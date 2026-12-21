"""Wave 1 engine tests: S4/S6/S7/S8/S9, V3/V4/V6, F4/F8, S10 masker/fps."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

import airdrive.engine as engine_mod
from airdrive import fastpath, ocr, uia
from airdrive.core import instant
from airdrive.core.capture.displays import DisplayGeometry
from airdrive.core.clock import SessionClock
from airdrive.core.commands import parse_line
from airdrive.core.types import Frame
from airdrive.engine import AirDriveEngine, LocalOutcome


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
        ):
            setattr(self, name, _Signal())


def _engine() -> AirDriveEngine:
    engine = AirDriveEngine(_Bridge())
    engine._shutdown_requested = False
    return engine


def _frame(seq: int = 1) -> Frame:
    display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
    return Frame(b"jpeg", 1280, 720, 0.0, seq, display)


def _ocr_save(x: float, y: float) -> ocr.OcrResult:
    line = ocr.OcrLine(words=(ocr.OcrWord("Save", x, y, 80, 32, 0, True),))
    return ocr.OcrResult(lines=(line,), width=1280, height=720)


class _FakeBrain:
    _running = True

    def __init__(self) -> None:
        self.utterances: list[str] = []

    def add_utterance(self, text: str) -> None:
        self.utterances.append(text)


# ------------------------------------------------------------------ S7 voice steering
def test_s7_coalesces_partial_steers_newest_wins():
    engine = _engine()
    engine._task_active = True
    brain = _FakeBrain()
    engine._active_brain = brain

    async def go():
        await engine._voice_intent("open first")
        await asyncio.sleep(0.1)
        await engine._voice_intent("open newest")
        assert brain.utterances == []
        await asyncio.sleep(0.55)
        assert brain.utterances == ["open newest"]

    asyncio.run(go())


def test_s7_final_flushes_and_fuzzy_dedups_paraphrase():
    engine = _engine()
    engine._task_active = True
    brain = _FakeBrain()
    engine._active_brain = brain

    async def go():
        await engine._voice_intent("open the settings")
        await engine._voice_final("open settings")
        assert brain.utterances == ["open the settings"]

        await engine._voice_intent("scroll down")
        await engine._voice_final("scroll down a full page")
        assert brain.utterances == [
            "open the settings",
            "scroll down",
            "scroll down a full page",
        ]

    asyncio.run(go())


def test_s7_dedup_window_is_six_seconds():
    engine = _engine()
    engine._task_active = True
    brain = _FakeBrain()
    engine._active_brain = brain
    engine._last_voice_steer = ("open settings", time.monotonic() - 7.0)

    async def go():
        await engine._voice_final("open settings")
        assert brain.utterances == ["open settings"]

    asyncio.run(go())


def test_s7_spoken_stop_bypasses_coalescing_and_stops_immediately():
    engine = _engine()
    engine._task_active = True
    brain = _FakeBrain()
    engine._active_brain = brain
    stops: list[bool] = []
    engine.stop_task = lambda: stops.append(True)

    async def go():
        await engine._voice_intent("open something")
        assert engine._coalesced_steer is not None
        await engine._voice_intent("stop")
        assert stops == [True]
        assert engine._coalesced_steer is None
        await asyncio.sleep(0.6)
        assert brain.utterances == []

    asyncio.run(go())
    # Logs are redacted (transcript text is never written to the log).
    logs = [str(c[0]) for c in engine.bridge.log.calls]
    assert all("open something" not in line for line in logs)
    assert any("voice stop intent" in line and "redacted" in line for line in logs)


# ------------------------------------------------------------------ V3 fast stop
def test_v3_voice_fast_stop_only_with_active_task_and_redacts():
    engine = _engine()
    stops: list[bool] = []
    engine.stop_task = lambda: stops.append(True)

    assert engine._voice_fast_stop("stop") is False
    engine._task_active = True
    engine._coalesced_steer = ("hello", time.monotonic())
    assert engine._voice_fast_stop("scroll down") is False
    assert stops == []
    assert engine._voice_fast_stop("stop now") is True
    assert stops == [True]
    assert engine._coalesced_steer is None
    assert engine._last_voice_steer is not None
    logs = "\n".join(str(c[0]) for c in engine.bridge.log.calls)
    assert "stop now" not in logs
    assert "redacted" in logs


def test_voice_final_stop_without_partial_intent_stops_active_task():
    engine = _engine()
    engine._task_active = True
    brain = _FakeBrain()
    engine._active_brain = brain
    stops: list[bool] = []
    engine.stop_task = lambda: stops.append(True)

    asyncio.run(engine._voice_final("Stop"))

    assert stops == [True]
    assert brain.utterances == []
    assert engine._last_voice_steer is not None
    logs = [str(c[0]) for c in engine.bridge.log.calls]
    assert any("voice stop final" in line and "redacted" in line for line in logs)
    assert all("Stop" not in line for line in logs)


def test_v3_start_voice_passes_fast_stop_callback(monkeypatch):
    created: list[dict] = []

    class FakeVoice:
        def __init__(self, cfg, decider, **kwargs):
            created.append(kwargs)

        async def run(self):
            await asyncio.Event().wait()

        def set_stop(self):
            pass

        def set_muted(self, muted):
            pass

        def flush_now(self):
            pass

    monkeypatch.setattr(engine_mod, "VoiceController", FakeVoice)
    engine = _engine()
    engine.cfg = SimpleNamespace(stt="fake:x", partial_every_s=0.4, heartbeat_s=2.0)
    engine.decider = None

    async def go():
        engine._start_voice()
        await asyncio.sleep(0)
        await engine._stop_voice()

    asyncio.run(go())
    assert created and created[0]["fast_stop"] == engine._voice_fast_stop


# ------------------------------------------------------------------ V4 push-to-talk
class _FakeVoicePtt:
    def __init__(self) -> None:
        self.events: list[tuple] = []

    def set_ptt_held(self, held: bool, *, allow_preroll: bool = True) -> None:
        self.events.append(("ptt", held, allow_preroll))

    def set_muted(self, muted: bool) -> None:
        self.events.append(("muted", bool(muted)))

    def flush_now(self) -> None:
        self.events.append(("flush",))


def test_v4_apply_mute_and_ptt_up_call_set_ptt_held():
    engine = _engine()
    engine._task_active = True
    engine.talk_mode = "ptt"
    engine.voice_mode = "voice"
    engine.muted_user = False
    engine._ptt_held = True
    voice = _FakeVoicePtt()
    engine._voice = voice

    engine._apply_mute()
    assert voice.events == [("ptt", True, True), ("muted", False)]

    voice.events.clear()
    engine.muted_user = True
    engine._apply_mute()
    assert voice.events == [("ptt", True, False), ("muted", True)]

    voice.events.clear()
    engine.muted_user = False
    engine.voice_mode = "typing"
    engine._apply_mute()
    assert voice.events == [("ptt", True, False), ("muted", True)]

    voice.events.clear()
    engine.voice_mode = "voice"
    engine._ptt_held = True
    engine._ptt_up()
    assert engine._ptt_held is False
    assert voice.events == [("ptt", False, True), ("muted", True), ("flush",)]


# ------------------------------------------------------------------ V6 language
def test_mimo_stt_language_is_auto_detected():
    engine = _engine()
    engine.cfg = SimpleNamespace(stt="fake:x", stt_language="en")
    engine.stt_model = "mimo"
    assert engine._stt_language() == ""
    assert engine._stt_language("mimo") == ""
    assert engine._stt_language("parakeet") == "en"
    engine.stt_model = "parakeet"
    assert engine._stt_language() == "en"
    assert engine._stt_language("mimo") == ""


def test_v6_stt_language_normalized_and_forwarded_to_services(monkeypatch):
    engine = _engine()
    engine.cfg = SimpleNamespace(stt="fake:x", stt_language="ES", partial_every_s=0.4, heartbeat_s=2.0)
    assert engine._stt_language() == "es"
    engine.cfg.stt_language = "pt_BR"
    assert engine._stt_language() == "pt"

    engine.stt_model = "parakeet"
    engine.task_active = False  # keep attribute separate from _task_active
    engine._task_active = False
    engine._voice = None
    engine._voice_task = None
    engine._locks = {}
    seen: list[dict] = []

    monkeypatch.setattr(
        engine_mod.services,
        "ensure_model_ready",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(engine_mod.services, "stop_services", lambda proc: None)
    monkeypatch.setattr(engine_mod.services, "stop_all_servers", lambda: None)

    def ensure_services(log, wait_s, engine_name, model, **kwargs):
        seen.append({"engine": engine_name, "model": model, **kwargs})
        return "NEWPROC"

    monkeypatch.setattr(engine_mod.services, "ensure_services", ensure_services)
    monkeypatch.setattr(engine, "_start_voice", lambda *a, **k: None)
    engine._idle_state = lambda: None
    engine.mode = "drive"

    asyncio.run(engine._restart_voice_stack("gigaam"))
    assert engine.stt_model == "gigaam"
    assert seen and seen[0]["language"] == "pt"


def test_v6_bootstrap_passes_language_and_masker(monkeypatch):
    engine = _engine()
    cfg = SimpleNamespace(
        stt="",
        stt_language="ES",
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
        mask_sensitive_windows=True,
        sensitive_window_apps=["KeePass"],
        risk_threshold=0.6,
        risk_timeout_s=2.5,
        risk_check="local",
        confirmations=False,
        risk_fast_path=False,
        max_seconds=10.0,
        public_dict=lambda: {},
    )
    scheduler_seen: list[dict] = []
    monkeypatch.setattr(engine_mod, "load_config", lambda path, overrides: cfg)
    monkeypatch.setattr(engine_mod.services, "ensure_services", lambda *a, **k: scheduler_seen.append(k) or "PROC")
    monkeypatch.setattr(engine_mod, "get_provider", lambda spec, cfg: SimpleNamespace(name="fake", base_url="", _key=None))
    monkeypatch.setattr(engine_mod, "get_decider", lambda name, cfg: SimpleNamespace(name="local"))
    monkeypatch.setattr(engine_mod, "pick_display", lambda display: DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0))
    monkeypatch.setattr(engine_mod, "make_backend", lambda kind, exclude: SimpleNamespace(name="fake-backend"))
    monkeypatch.setattr(engine_mod, "pi_available", lambda: False)

    masker_sentinel = object()
    monkeypatch.setattr(
        engine_mod,
        "window_mask",
        SimpleNamespace(make_masker=lambda c: masker_sentinel),
    )
    created: list[dict] = []

    class FakeCapturer:
        def __init__(self, *args, **kwargs):
            created.append({"args": args, "kwargs": kwargs})
            self.started = False

        def start(self):
            self.started = True

        def stop(self):
            pass

        def set_fps(self, fps):
            self.fps = fps

    monkeypatch.setattr(engine_mod, "Capturer", FakeCapturer)
    monkeypatch.setattr(engine, "_start_voice", lambda *a, **k: None)
    monkeypatch.setattr(engine, "_warm_pi_sidecar", lambda: asyncio.sleep(0))
    monkeypatch.setattr(engine, "_tick_elapsed", lambda: asyncio.sleep(0))

    asyncio.run(engine._bootstrap())
    assert engine._bootstrap_ok is True
    assert scheduler_seen and scheduler_seen[0]["language"] == "es"
    assert created and created[0]["kwargs"]["masker"] is masker_sentinel
    assert engine.capturer.started is True


# ------------------------------------------------------------------ S9 stateful fast intent
def test_s9_reversible_first_partial_vs_consequential_two_partials():
    engine = _engine()
    engine.mode = "drive"
    # Reversible scroll/zoom/tab/page commands fire on the first partial.
    for text in ("scroll down", "zoom in", "next tab", "previous tab", "page down", "press pageup"):
        assert engine._voice_fast_intent(text) is True, text
    # Unsafe press chords and clicklabels never fast-fire.
    assert engine._voice_fast_intent("press ctrl+l") is False
    assert engine._voice_fast_intent("click the Save button") is False
    # Consequential open/point need two identical consecutive partials.
    assert engine._voice_fast_intent("open chrome") is False
    assert engine._voice_fast_intent("open chrome") is True
    assert engine._voice_fast_intent("point at Save") is False
    assert engine._voice_fast_intent("point at Save") is True
    # A changed clean text or parse result resets the pair.
    assert engine._voice_fast_intent("open chrome") is False
    assert engine._voice_fast_intent("open the chrome") is False
    assert engine._voice_fast_intent("open the chrome") is True


def test_s9_parsed_result_change_resets_and_final_resets_state(monkeypatch):
    engine = _engine()
    engine.mode = "drive"
    queue = iter(
        [
            fastpath.ParsedLocal("instant", intent=instant.Intent("open", text="chrome")),
            fastpath.ParsedLocal("instant", intent=instant.Intent("open", text="firefox")),
            fastpath.ParsedLocal("instant", intent=instant.Intent("open", text="firefox")),
        ]
    )
    monkeypatch.setattr(engine_mod.fastpath, "parse_local", lambda text, **kwargs: next(queue))
    assert engine._voice_fast_intent("open x") is False
    assert engine._voice_fast_intent("open x") is False
    assert engine._voice_fast_intent("open x") is True

    # Final transcript resets per-utterance state.
    engine._task_active = True
    brain = _FakeBrain()
    engine._active_brain = brain

    async def go():
        await engine._voice_final("open chrome")
        assert brain.utterances == ["open chrome"]
        monkeypatch.setattr(
            engine_mod.fastpath,
            "parse_local",
            lambda text, **kwargs: fastpath.ParsedLocal(
                "instant", intent=instant.Intent("open", text="chrome")
            ),
        )
        assert engine._voice_fast_intent("open chrome") is False
        assert engine._voice_fast_intent("open chrome") is True

    asyncio.run(go())


def test_s9_guide_allows_reversible_point_after_two_but_not_open_or_instant():
    engine = _engine()
    engine.mode = "guide"
    assert engine._voice_fast_intent("open chrome") is False
    assert engine._voice_fast_intent("open chrome") is False
    assert engine._voice_fast_intent("zoom in") is False
    assert engine._voice_fast_intent("point at Save") is False
    assert engine._voice_fast_intent("point at Save") is True


# ------------------------------------------------------------------ S8 clicklabel / outcomes
class _FakeExecutor:
    def __init__(self, *, events=None, error=None):
        self.events = events if events is not None else []
        self.error = error
        self.executed = []

    async def execute(self, cmd, frame):
        self.executed.append((cmd, frame))
        self.events.append(("exec", cmd.args.get("x"), cmd.args.get("y")))
        return SimpleNamespace(error=self.error)

    def release_all(self):
        pass


class _FakeKs:
    stopped = False


def _clicklabel_engine():
    engine = _engine()
    engine._bootstrap_ok = True
    engine.mode = "drive"
    engine.confirm_mode = "yolo"
    engine.decider = None
    engine.clock = SessionClock()
    engine.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
    engine.cfg = SimpleNamespace(
        heartbeat_s=2.0,
        confirmations=False,
        risk_threshold=0.6,
        risk_timeout_s=2.5,
        risk_check="local",
        risk_fast_path=False,
    )
    return engine


def test_s8_clicklabel_unique_ocr_gates_and_clicks_on_fresh_frame(monkeypatch):
    engine = _clicklabel_engine()
    frame1, frame2 = _frame(1), _frame(2)
    frames = [frame1, frame2]
    events: list[tuple] = []

    async def fresh(timeout=1.0):
        return frames.pop(0) if frames else frame2

    async def read_ocr(frame):
        return _ocr_save(100, 200) if frame is frame1 else _ocr_save(300, 400)

    async def gate(cmd, frame, *, label, live):
        events.append(("gate", cmd.args.get("x"), cmd.args.get("y"), label, live))

    executor = _FakeExecutor(events=events)
    ks = _FakeKs()
    engine._fresh_frame = fresh
    engine._read_ocr = read_ocr
    engine._read_ocr_native = lambda frame: asyncio.sleep(0, result=ocr.OcrResult())
    engine._read_uia_unique = lambda label, frame: asyncio.sleep(0, result=None)
    engine._gate_local_click = gate
    engine._make_local_executor = lambda *, live: (executor, ks)

    out = asyncio.run(engine._try_local_task("click the Save button", from_voice=True))
    assert out is LocalOutcome.HANDLED
    # Gate saw the first-frame target, then the click ran on fresh frame 2.
    assert events == [
        ("gate", 140, 216, "Save button", True),
        ("exec", 340, 416),
    ]
    assert executor.executed and executor.executed[0][1] is frame2
    assert executor.executed[0][0].verb == "click"


@pytest.mark.parametrize(
    ("action", "verb", "button"),
    [("double", "double", None), ("right", "click", "right")],
)
def test_s8_clicklabel_double_and_right_commands(action, verb, button):
    frame = _frame(1)
    cmd = AirDriveEngine._clicklabel_command(action, 140.0, 216.0, frame)
    assert cmd is not None and cmd.verb == verb
    if button is not None:
        assert cmd.args.get("button") == button


def test_s8_clicklabel_native_fallback_and_uia_unique(monkeypatch):
    engine = _clicklabel_engine()
    frame = _frame(1)

    async def empty_ocr(frame):
        return ocr.OcrResult(width=1280, height=720)

    async def native_ocr(frame):
        return _ocr_save(50, 60)

    async def never_uia(label, frame):
        raise AssertionError("unique native OCR should win before UIA")

    async def fresh(timeout=1.0):
        return frame

    engine._fresh_frame = fresh
    engine._read_ocr = empty_ocr
    engine._read_ocr_native = native_ocr
    engine._read_uia_unique = never_uia
    hit, used = asyncio.run(engine._locate_click_target("Save button", frame))
    assert hit is not None and used is frame and hit.text == "Save"
    engine._read_uia_unique = AirDriveEngine._read_uia_unique.__get__(engine, AirDriveEngine)

    # Unique UIA fallback.
    async def empty_native(frame):
        return ocr.OcrResult(width=1280, height=720)

    target = uia.UiaTarget(
        text="Save",
        x=10,
        y=20,
        w=30,
        h=40,
        automation_id="saveBtn",
        control_type="ButtonControl",
        score=100.0,
    )

    class FakeUia:
        async def candidates(self, query, **kwargs):
            return [target]

    async def ensure_uia():
        return FakeUia()

    engine._read_ocr_native = empty_native
    engine._ensure_uia_service_async = ensure_uia
    hit2, _ = asyncio.run(engine._locate_click_target("Save button", frame))
    assert hit2 is target


def test_s8_clicklabel_ambiguous_uia_is_miss_not_guess(monkeypatch):
    engine = _clicklabel_engine()
    frame = _frame(1)
    events: list[tuple] = []

    async def fresh(timeout=1.0):
        return frame

    async def empty(frame):
        return ocr.OcrResult(width=1280, height=720)

    targets = [
        uia.UiaTarget(text="Save", x=10, y=10, w=20, h=20, automation_id="a", control_type="ButtonControl", score=100.0),
        uia.UiaTarget(text="Save", x=100, y=100, w=20, h=20, automation_id="b", control_type="ButtonControl", score=100.0),
    ]

    class FakeUia:
        async def candidates(self, query, **kwargs):
            return targets

    async def ensure_uia():
        return FakeUia()

    async def gate(*args, **kwargs):
        events.append(("gate",))

    engine._fresh_frame = fresh
    engine._read_ocr = empty
    engine._read_ocr_native = empty
    engine._ensure_uia_service_async = ensure_uia
    engine._gate_local_click = gate
    executor = _FakeExecutor(events=events)
    engine._make_local_executor = lambda *, live: (executor, _FakeKs())

    out = asyncio.run(engine._try_local_task("click the Save button", from_voice=True))
    assert out is LocalOutcome.MISS
    assert events == []
    assert engine.bridge.error.calls == []


def test_s8_clicklabel_guide_is_miss_and_requires_final_transcript(monkeypatch):
    engine = _clicklabel_engine()
    engine.mode = "guide"

    async def boom(*a, **k):
        raise AssertionError("Guide mode must not resolve or click labels")

    engine._fresh_frame = boom
    engine._gate_local_click = boom
    out = asyncio.run(engine._try_local_task("click the Save button", from_voice=True))
    assert out is LocalOutcome.MISS
    assert engine._voice_fast_intent("click the Save button") is False
    assert engine._voice_fast_intent("click the Save button") is False

    # Voice partial intent for clicklabel waits for the final transcript.
    engine = _clicklabel_engine()
    awaitable = engine._voice_intent("click the Save button")
    asyncio.run(awaitable)
    assert engine._task_active is False
    assert engine._task_handle is None

    started: list[tuple] = []

    async def fake_body(text, *, from_voice, from_partial):
        started.append((text, from_voice, from_partial))

    engine._task_body = fake_body

    async def go_final():
        await engine._voice_final("click the Save button")
        assert engine._task_handle is not None
        await engine._task_handle

    asyncio.run(go_final())
    assert started == [("click the Save button", True, False)]


def test_s8_structured_outcomes_reserved_workflow_and_guide_defers(monkeypatch):
    engine = _clicklabel_engine()
    # Reserved malformed workflow is terminal FAILED, never planner miss.
    out = asyncio.run(engine._try_local_task("run workflow", from_voice=True))
    assert out is LocalOutcome.FAILED
    assert engine.bridge.error.calls
    assert any("local task failed" in str(c[0]) for c in engine.bridge.log.calls)

    # Guide mode defers screenshot/clicklabel/system/instant as MISS without
    # invoking any handlers.
    engine2 = _clicklabel_engine()
    engine2.mode = "guide"

    async def boom(*a, **k):
        raise AssertionError("handler must not run in guide mode")

    for name in ("_handle_screenshot", "_handle_clicklabel", "_handle_system", "_handle_instant"):
        setattr(engine2, name, boom)
    for text in ("take a screenshot", "click the Save button", "volume up", "scroll down"):
        assert asyncio.run(engine2._try_local_task(text, from_voice=True)) is LocalOutcome.MISS


def test_s8_bare_click_with_active_numbers_is_explicit_hint():
    engine = _clicklabel_engine()
    engine._numbers_targets = [
        ocr.OcrTarget(text="Save", x=10, y=10, w=20, h=20, number=1, badge_x=20, badge_y=20)
    ]
    engine._numbers_expires = time.monotonic() + 60.0

    out = asyncio.run(engine._try_local_task("click", from_voice=True))
    assert out is LocalOutcome.HANDLED
    assert engine._numbers_active() is True
    assert engine.bridge.error.calls == []
    assert any("click 1" in str(c[0]) for c in engine.bridge.say_text.calls)


def test_s8_numbers_click_not_found_is_miss():
    engine = _clicklabel_engine()
    engine._numbers_targets = [
        ocr.OcrTarget(text="Save", x=10, y=10, w=20, h=20, number=1, badge_x=20, badge_y=20)
    ]
    engine._numbers_expires = time.monotonic() + 60.0

    out = asyncio.run(engine._try_local_task("click 2", from_voice=True))
    assert out is LocalOutcome.MISS
    assert engine.bridge.error.calls == []


def test_s8_workflow_failure_after_action_is_terminal_not_planner(monkeypatch):
    engine = _clicklabel_engine()
    frame = _frame(1)

    async def fresh(timeout=1.0):
        return frame

    async def no_label(label, *, timeout=0.0):
        return None, None

    outcome = SimpleNamespace(
        kind="run",
        name="wf",
        steps=[
            {"kind": "instant", "line": "scroll down"},
            {"kind": "target", "action": "wait for", "text": "Save"},
        ],
    )
    monkeypatch.setattr(
        engine_mod.workflows,
        "execute_request",
        lambda req, path, voice=False: outcome,
    )
    monkeypatch.setattr(
        engine_mod.fastpath,
        "parse_local",
        lambda *a, **k: fastpath.ParsedLocal(
            "workflow",
            raw="run workflow wf",
            workflow_req=SimpleNamespace(
                op="run", name="wf", error="", raw="run workflow wf", argument=None
            ),
        ),
    )
    executor = _FakeExecutor()
    engine._fresh_frame = fresh
    engine._plan_instant_text = lambda line, frame: [
        parse_line("scroll 10 10 0 60", width=frame.width, height=frame.height)
    ]
    engine._make_local_executor = lambda *, live: (executor, _FakeKs())
    engine._find_label_current = no_label

    out = asyncio.run(engine._try_local_task("run workflow wf", from_voice=False))
    # One workflow step executed before the later pause/error: terminal FAILED.
    assert executor.executed
    assert out is LocalOutcome.FAILED
    assert any("local task failed" in str(c[0]) for c in engine.bridge.log.calls)
    assert not any("using planner" in str(c[0]) for c in engine.bridge.log.calls)


def test_s8_post_action_failure_is_terminal_in_run_command_list(monkeypatch):
    engine = _clicklabel_engine()
    frame = _frame(1)

    async def fresh(timeout=1.0):
        return frame

    engine._fresh_frame = fresh
    engine._plan_intent = lambda intent, frame: [
        parse_line("scroll 10 10 0 60", width=frame.width, height=frame.height)
    ]
    executor = _FakeExecutor(error="executor failed after posting")
    engine._make_local_executor = lambda *, live: (executor, _FakeKs())
    monkeypatch.setattr(
        engine_mod.fastpath,
        "parse_local",
        lambda *a, **k: fastpath.ParsedLocal(
            "instant", raw="scroll down", intent=instant.Intent("scroll", dy=600)
        ),
    )
    out = asyncio.run(engine._try_local_task("scroll down", from_voice=True))
    assert out is LocalOutcome.FAILED
    assert executor.executed
    assert any("executor failed" in str(c[0]) for c in engine.bridge.error.calls)


def test_s8_clicklabel_gate_fail_closed_confirm_and_deny():
    engine = _clicklabel_engine()
    frame = _frame(1)
    cmd = parse_line("click 10 20", width=1280, height=720)
    assert cmd is not None

    class Gate:
        def __init__(self, verdict=None, exc=None):
            self.verdict = verdict or SimpleNamespace(action="allow", reason="")
            self.exc = exc

        async def assess(self, *a, **k):
            if self.exc:
                raise self.exc
            return SimpleNamespace(action="allow", reason="")

        async def finalize(self, *a, **k):
            if self.exc:
                raise self.exc
            return self.verdict

    engine._local_safety_gate = lambda *, live: Gate(SimpleNamespace(action="deny", reason="dangerous"))
    with pytest.raises(engine_mod._LocalTerminalFailure):
        asyncio.run(engine._gate_local_click(cmd, frame, label="Save", live=True))

    engine._local_safety_gate = lambda *, live: Gate(exc=RuntimeError("gate crashed"))
    with pytest.raises(engine_mod._LocalTerminalFailure):
        asyncio.run(engine._gate_local_click(cmd, frame, label="Save", live=True))

    # Ask-when-risky reviews an otherwise allowed click; a decline stops.
    engine.confirm_mode = "risky"
    engine._local_safety_gate = lambda *, live: Gate()
    seen: list[str] = []

    async def decline(cmd, verdict):
        seen.append(str(getattr(verdict, "reason", "")))
        return False

    engine._gui_confirm = decline
    with pytest.raises(engine_mod._LocalStopped):
        asyncio.run(engine._gate_local_click(cmd, frame, label="Save", live=True))
    assert seen and "local click" in seen[0]


# ------------------------------------------------------------------ F4 system actions
class _FakeSystemModule:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.fail: str | None = None

    def perform(self, action: str, target: str = "") -> str:
        if self.fail:
            raise RuntimeError(self.fail)
        self.calls.append((action, target))
        return f"{action} ok"


def test_f4_system_drive_executes_dry_run_previews_guide_never(monkeypatch):
    engine = _clicklabel_engine()
    fake = _FakeSystemModule()
    monkeypatch.setattr(engine_mod, "system_actions", fake)
    parsed = fastpath.ParsedLocal("system", raw="volume up", action="volume_up", text="")

    out = asyncio.run(engine._handle_system(parsed, "drive"))
    assert out is LocalOutcome.HANDLED
    assert fake.calls == [("volume_up", "")]
    assert any("Volume up" in str(c[1]) for c in engine.bridge.steps_changed.calls if len(c) > 1) or any(
        step.get("label") == "Volume up"
        for calls in engine.bridge.steps_changed.calls
        for step in (calls[0] if calls and isinstance(calls[0], list) else [])
    )
    assert engine.bridge.say_text.calls

    fake.calls.clear()
    out = asyncio.run(engine._handle_system(parsed, "dry-run"))
    assert out is LocalOutcome.HANDLED
    assert fake.calls == []
    assert any("Dry-run" in str(c[0]) for c in engine.bridge.say_text.calls)

    out = asyncio.run(engine._handle_system(parsed, "guide"))
    assert out is LocalOutcome.MISS
    assert fake.calls == []

    # Engine path never forwards guide to perform either.
    engine.mode = "guide"
    assert asyncio.run(engine._try_local_task("volume up", from_voice=False)) is LocalOutcome.MISS
    assert fake.calls == []


def test_f4_system_command_partial_intent_waits_for_final(monkeypatch):
    engine = _clicklabel_engine()
    fake = _FakeSystemModule()
    monkeypatch.setattr(engine_mod, "system_actions", fake)

    async def go():
        await engine._voice_intent("volume up")
        assert engine._task_handle is None
        assert engine._task_active is False
        assert fake.calls == []

        await engine._voice_final("volume up")
        assert engine._task_handle is not None
        await engine._task_handle

    asyncio.run(go())
    assert fake.calls == [("volume_up", "")]


def test_f4_system_failure_is_terminal_failed(monkeypatch):
    engine = _clicklabel_engine()
    fake = _FakeSystemModule()
    fake.fail = "no volume control"
    monkeypatch.setattr(engine_mod, "system_actions", fake)
    parsed = fastpath.ParsedLocal("system", raw="mute", action="mute", text="")
    with pytest.raises(engine_mod._LocalTerminalFailure):
        asyncio.run(engine._handle_system(parsed, "drive"))
    out = asyncio.run(engine._try_local_task("mute", from_voice=False))
    assert out is LocalOutcome.FAILED
    assert any("no volume control" in str(c[0]) for c in engine.bridge.error.calls)


# ------------------------------------------------------------------ F8 sequence confirm
def test_f8_confirm_sequence_formats_numbered_steps_and_uses_confirm_future():
    engine = _engine()
    plan = [
        {"tool": "desktop_click", "args": {"x": 10, "y": 20}},
        {"tool": "desktop_type", "args": {"text": "hello world"}},
    ]
    cmd = parse_line("click 10 20", width=1280, height=720)

    async def go():
        task = asyncio.create_task(engine._confirm_sequence(plan, cmd, "types a password"))
        await asyncio.sleep(0.01)
        assert engine.bridge.confirm_request.calls
        text, reason, timeout = engine.bridge.confirm_request.calls[-1]
        engine._answer_confirm(True)
        return await task, text, reason, timeout

    ok, text, reason, timeout = asyncio.run(go())
    assert ok is True
    assert "1." in text and "desktop_click" in text and "x=10" in text
    assert "2." in text and "desktop_type" in text and "text=hello world" in text
    assert "types a password" in text
    assert reason == "types a password"
    assert timeout == engine_mod.CONFIRM_TIMEOUT_S
    assert engine.bridge.confirm_closed.calls


def test_f8_confirm_sequence_keeps_full_args_and_shows_dynamic_refs():
    engine = _engine()
    long_text = "S" * 240 + " sensitive-tail"
    plan = [
        {
            "tool": "desktop_type",
            "args": {"text": long_text, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6},
        },
        {
            "tool": "desktop_click",
            "args": {
                "target": {"$from_step": 1, "path": "details.candidates.0.id"},
                "control_id": "c9",
            },
        },
    ]
    text = AirDriveEngine._format_sequence_plan(plan)
    # No truncation of security-relevant arguments or omitted extra keys.
    assert long_text in text
    for key in ("a=1", "b=2", "c=3", "d=4", "e=5", "f=6"):
        assert key in text
    assert "<result of step 1: details.candidates.0.id>" in text
    assert "control_id=c9" in text


def test_f8_confirm_sequence_deny_and_timeout(monkeypatch):
    engine = _engine()
    plan = [{"tool": "desktop_click", "args": {"x": 1, "y": 2}}]

    async def go_deny():
        task = asyncio.create_task(engine._confirm_sequence(plan, None, "risky"))
        await asyncio.sleep(0.01)
        engine._answer_confirm(False)
        return await task

    assert asyncio.run(go_deny()) is False

    monkeypatch.setattr(engine_mod, "CONFIRM_TIMEOUT_S", 0.05)
    assert asyncio.run(engine._confirm_sequence(plan, None, "risky")) is False


# ------------------------------------------------------------------ S4/S6 Pi integration
class _FakePiService:
    def __init__(self, name: str = "svc") -> None:
        self.name = name
        self.closed = False
        self.started = 0

    async def close(self) -> None:
        self.closed = True

    async def ensure_started(self, *, model: str, effort: str) -> None:
        self.started += 1


class _FakePiHost:
    def __init__(self, engine, *, executor, killswitch, gate, mode, task_text):
        self.engine = engine
        self.executor = executor
        self.killswitch = killswitch
        self.gate = gate
        self.mode = mode
        self.task_text = task_text
        self.speculative = False
        self.spec: list[bool] = []
        self.mutated = False

    def set_speculative(self, enabled: bool) -> None:
        self.speculative = bool(enabled)
        self.spec.append(bool(enabled))

    async def call(self, name, args, tool_call_id=""):
        return {"text": "ok", "details": {}, "isError": False}


class _FakePiHarness:
    def __init__(self, service, *, engine, host, **kwargs):
        self.service = service
        self.engine = engine
        self.host = host
        self._running = False
        self._stopped = False
        self.utterances: list[str] = []
        self.steer_urgent_calls: list[str] = []
        self.steer_urgent_result = True
        self._late: list[str] = []
        driver = getattr(engine, "_test_pi_run", None)
        self._driver = driver

    async def run(self, text: str):
        self._running = True
        try:
            result = self._driver(self, text)
            if hasattr(result, "__await__"):
                result = await result
            return result
        finally:
            self._running = False

    def add_utterance(self, text: str) -> None:
        self.utterances.append(text)

    async def steer_urgent(self, text: str) -> bool:
        self.steer_urgent_calls.append(text)
        return bool(self.steer_urgent_result)

    def take_late_utterances(self):
        out = list(self._late)
        self._late.clear()
        return out

    def interrupt(self, reason: str = "user stopped") -> None:
        self._stopped = True


def _pi_result(status: str = "done", *, summary: str = "ok", error: str | None = None):
    return SimpleNamespace(
        status=status, summary=summary, error=error, turns=1, commands=0, elapsed=0.0
    )


def _pi_engine(monkeypatch, *, mode: str = "dry-run"):
    engine = _engine()
    engine._task_active = True
    engine._task_started = time.monotonic()
    engine.mode = mode
    engine.planner_model = "muse-ember-1.1"
    engine.reasoning_effort = ""
    engine.action_speed = "balanced"
    engine.confirm_mode = "yolo"
    engine.custom_instructions = ""
    engine.decider = None
    engine.clock = SessionClock()
    engine.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
    engine.cfg = SimpleNamespace(
        risk_threshold=0.6,
        risk_timeout_s=1.0,
        risk_check="local",
        confirmations=False,
        risk_fast_path=False,
        max_seconds=10.0,
        heartbeat_s=2.0,
        fps=6.0,
    )
    engine._shutdown_requested = False

    class FakeExecutor:
        def __init__(self, *a, **k):
            self.user_event_count = lambda: 14

        def release_all(self):
            pass

    monkeypatch.setattr(engine_mod, "AirDriveExecutor", FakeExecutor)
    monkeypatch.setattr(engine_mod, "PiToolHost", _FakePiHost)
    monkeypatch.setattr(engine_mod, "PiHarness", _FakePiHarness)
    monkeypatch.setattr(engine_mod, "make_input_backend", lambda live: SimpleNamespace())
    monkeypatch.setattr(engine_mod, "SafetyGate", lambda *a, **k: object())
    return engine


def test_s4_speculative_start_and_final_reconciliation(monkeypatch):
    engine = _pi_engine(monkeypatch)
    service = _FakePiService("s1")

    async def ensure_service():
        return service

    engine._ensure_pi_service = ensure_service
    seen: dict = {}

    async def driver(harness, text):
        seen["host"] = harness.host
        seen["spec_start"] = list(harness.host.spec)
        seen["speculative_start"] = harness.host.speculative
        await engine._voice_final("scroll down now")
        seen["spec_after"] = list(harness.host.spec)
        seen["speculative_after"] = harness.host.speculative
        seen["steer_urgent"] = list(harness.steer_urgent_calls)
        seen["utterances"] = list(harness.utterances)
        return _pi_result("done")

    engine._test_pi_run = driver
    assert asyncio.run(engine._task_body_pi("open chrome", from_voice=True, from_partial=True)) is True
    assert seen["spec_start"] == [True]
    assert seen["speculative_start"] is True
    # Urgent steer must land BEFORE set_speculative(False) unblocks tools.
    assert seen["steer_urgent"] == ["scroll down now"]
    assert seen["spec_after"] == [True, False]
    assert seen["speculative_after"] is False
    assert seen["utterances"] == []
    assert engine._task_active is False


def test_s4_differing_final_keeps_host_gated_when_steer_fails(monkeypatch):
    engine = _pi_engine(monkeypatch)

    async def ensure_service():
        return _FakePiService()

    engine._ensure_pi_service = ensure_service
    submitted: list[str] = []
    engine._submit_text = lambda text: submitted.append(text)
    seen: dict = {}

    async def go():
        async def driver(harness, text):
            harness.steer_urgent_result = False
            await engine._voice_final("scroll down now")
            seen["spec_during"] = list(harness.host.spec)
            seen["speculative_during"] = harness.host.speculative
            seen["pending"] = engine._pending_input_texts()
            return _pi_result("done")

        engine._test_pi_run = driver
        await engine._task_body_pi("open chrome", from_voice=True, from_partial=True)
        await asyncio.sleep(0.2)  # let the follow-up _submit_text fire

    asyncio.run(go())
    # Host stayed gated during the run; the final became a normal follow-up.
    assert seen["spec_during"] == [True]
    assert seen["speculative_during"] is True
    assert seen["pending"] == ["scroll down now"]
    assert submitted == ["scroll down now"]


def test_s4_speculative_ends_before_final_does_not_drop_final(monkeypatch):
    engine = _pi_engine(monkeypatch)

    async def ensure_service():
        return _FakePiService()

    engine._ensure_pi_service = ensure_service
    engine._partial_started = (fastpath.clean_spoken("open chrome"), time.monotonic())

    async def driver(harness, text):
        return _pi_result("done")

    engine._test_pi_run = driver
    asyncio.run(engine._task_body_pi("open chrome", from_voice=True, from_partial=True))
    # The speculative run ended while still gated, so the later final must
    # not be deduped against the provisional partial.
    assert engine._partial_started is None

    started: list[tuple] = []

    async def fake_body(text, *, from_voice, from_partial):
        started.append((text, from_voice, from_partial))

    engine._task_body = fake_body

    async def go_final():
        await engine._voice_final("open chrome")
        assert engine._task_handle is not None
        await engine._task_handle

    asyncio.run(go_final())
    assert started == [("open chrome", True, False)]


def test_s4_matching_final_unblocks_without_steer(monkeypatch):
    engine = _pi_engine(monkeypatch)

    async def ensure_service():
        return _FakePiService()

    engine._ensure_pi_service = ensure_service
    seen: dict = {}

    async def driver(harness, text):
        await engine._voice_final("open chrome please")
        seen["spec"] = list(harness.host.spec)
        seen["utterances"] = list(harness.utterances)
        return _pi_result("done")

    engine._test_pi_run = driver
    asyncio.run(engine._task_body_pi("open chrome", from_voice=True, from_partial=True))
    assert seen["spec"] == [True, False]
    assert seen["utterances"] == []


def test_s4_final_before_run_never_speculative(monkeypatch):
    engine = _pi_engine(monkeypatch)

    async def ensure_service():
        return _FakePiService()

    engine._ensure_pi_service = ensure_service
    engine._queue_pending_input("scroll down")  # final arrived before run
    seen: dict = {}

    async def driver(harness, text):
        seen["spec"] = list(harness.host.spec)
        seen["speculative"] = harness.host.speculative
        seen["text"] = text
        return _pi_result("done")

    engine._test_pi_run = driver
    asyncio.run(engine._task_body_pi("open chrom", from_voice=True, from_partial=True))
    assert seen["spec"] == []
    assert seen["speculative"] is False
    assert seen["text"] == "scroll down"


def test_s6_retries_once_with_clean_restart_without_mutation(monkeypatch):
    engine = _pi_engine(monkeypatch)
    s1, s2 = _FakePiService("s1"), _FakePiService("s2")
    services = iter([s1, s2])
    ensure_calls: list[str] = []

    async def ensure_service():
        svc = next(services)
        ensure_calls.append(svc.name)
        return svc

    old = _FakePiService("old")
    engine._pi_service = old
    engine._ensure_pi_service = ensure_service
    harnesses: list[_FakePiHarness] = []

    async def driver(harness, text):
        harnesses.append(harness)
        if len(harnesses) == 1:
            return _pi_result("error", summary="Pi harness error: sidecar crash", error="sidecar crash")
        return _pi_result("done", summary="Recovered")

    engine._test_pi_run = driver
    asyncio.run(engine._task_body_pi("click Save", from_voice=False, from_partial=False))
    assert len(harnesses) == 2
    assert harnesses[0].service is s1
    assert harnesses[1].service is s2
    assert old.closed is True
    assert ensure_calls == ["s1", "s2"]
    assert engine.bridge.say_text.calls


def test_s6_no_retry_after_mutation_or_second_error(monkeypatch):
    engine = _pi_engine(monkeypatch)
    s1 = _FakePiService("s1")

    async def ensure_service():
        return s1

    old = _FakePiService("old")
    engine._pi_service = old
    engine._ensure_pi_service = ensure_service
    runs: list[_FakePiHarness] = []

    async def mutating_driver(harness, text):
        runs.append(harness)
        harness.host.mutated = True
        return _pi_result("error", summary="Pi harness error", error="boom")

    engine._test_pi_run = mutating_driver
    asyncio.run(engine._task_body_pi("click Save", from_voice=False, from_partial=False))
    assert len(runs) == 1
    assert old.closed is False

    engine2 = _pi_engine(monkeypatch)
    s2 = _FakePiService("s2")
    calls: list[str] = []

    async def ensure2():
        calls.append("ensure")
        return s2

    engine2._ensure_pi_service = ensure2
    runs2: list[_FakePiHarness] = []

    async def always_error(harness, text):
        runs2.append(harness)
        return _pi_result("error", summary="Pi harness error", error="boom")

    engine2._test_pi_run = always_error
    asyncio.run(engine2._task_body_pi("click Save", from_voice=False, from_partial=False))
    assert len(runs2) == 2
    assert calls == ["ensure", "ensure"]


# ------------------------------------------------------------------ S10 capture fps
def test_s10_capturer_fps_high_on_task_start_and_low_when_idle(monkeypatch):
    engine = _engine()
    engine.cfg = SimpleNamespace(fps=8.0, heartbeat_s=2.0)
    fps_calls: list[float] = []
    engine.capturer = SimpleNamespace(set_fps=lambda fps: fps_calls.append(float(fps)))
    engine.voice_mode = "voice"
    engine.muted_user = False
    engine.talk_mode = "auto"
    engine._switching_stt = False
    engine._voice_processing_on = False
    engine._voice_ok = True

    async def fake_body(text, *, from_voice, from_partial):
        return None

    monkeypatch.setattr(engine, "_task_body", fake_body)

    async def go():
        engine._start_task("do it", from_voice=False, from_partial=False)
        await engine._task_handle
        assert fps_calls and fps_calls[-1] == 8.0
        engine._task_active = False
        engine._idle_state()
        assert fps_calls[-1] == 1.0

    asyncio.run(go())
