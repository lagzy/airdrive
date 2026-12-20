"""Wave 0 Pi harness tests: abort races, step references, fresh-frame checks,
native OCR fallback, and service-token wiring."""
from __future__ import annotations

import asyncio
import importlib
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

import airdrive.pi_harness as pi_harness
from airdrive import ocr, uia
from airdrive.core.clock import SessionClock
from airdrive.core.safety import KillSwitch, SafetyGate
from airdrive.core.safety.gate import Verdict
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.engine import AirDriveEngine, AirDriveExecutor
from airdrive.pi_harness import PiHarness
from airdrive.pi_tools import PiToolHost

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "airdrive" / "pi_runtime" / "bridge.mjs"


@pytest.fixture(autouse=True)
def _fixed_foreground(monkeypatch):
    monkeypatch.setattr(
        pi_harness, "foreground_window_info", lambda: {"app": "DemoApp", "title": "Demo Window"}
    )
    monkeypatch.setattr(
        "airdrive.pi_tools.open_targets.foreground_app_name", lambda: "DemoApp"
    )


# ---------------------------------------------------------------- shared fakes
class _Signal:
    def __init__(self, name, records):
        self.name = name
        self.records = records

    def emit(self, *args):
        self.records.append((self.name, args))


class _FakeBridge:
    def __init__(self):
        self.records: list[tuple[str, tuple]] = []
        for name in ("draw_cmd", "pointer", "agent_action", "answer_text", "say_text"):
            setattr(self, name, _Signal(name, self.records))


class _FakeBackend:
    max_type_chars = None

    def __init__(self):
        self.events = []

    def post(self, event):
        self.events.append(event)


class _FakeUiaService:
    def __init__(self, engine):
        self.engine = engine
        self.invalidate_calls = 0

    def invalidate(self):
        self.invalidate_calls += 1

    async def candidates(self, query, **kwargs):
        if self.engine.hide or "save" not in query.strip().lower():
            return []
        t = self.engine.uia
        return [
            uia.UiaTarget(
                text=t.text,
                x=t.x,
                y=t.y,
                w=t.w,
                h=t.h,
                automation_id=t.automation_id,
                control_type=t.control_type,
                score=t.score,
            )
        ]


class _Engine:
    """Configurable engine fake: UIA target, OCR results, sequences of frames."""

    def __init__(self, *, uia_target=None, ocr_result=None, native_result=None, has_native=True):
        self.bridge = _FakeBridge()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
        self._shutdown_requested = False
        self._last_scroll = None
        self.steps: list[tuple] = []
        self.hide = False
        self.ocr_result = ocr_result if ocr_result is not None else ocr.OcrResult()
        self.native_result = native_result
        self.native_calls = 0
        self.frame_calls = 0
        self.fresh_none_after: int | None = None
        if uia_target is None:
            uia_target = uia.UiaTarget(
                text="Save",
                x=100,
                y=200,
                w=80,
                h=32,
                automation_id="saveBtn",
                control_type="ButtonControl",
                score=100.0,
            )
        self.uia = uia_target
        self._uia_svc = _FakeUiaService(self)
        self.has_native = has_native
        if not has_native:
            self._read_ocr_native = None

    async def _read_ocr_native(self, frame):
        self.native_calls += 1
        return self.native_result

    async def _fresh_frame(self, timeout=1.0):
        self.frame_calls += 1
        if self.fresh_none_after is not None and self.frame_calls > self.fresh_none_after:
            return None
        return Frame(b"", 1280, 720, float(self.frame_calls), self.frame_calls, self.display)

    async def _read_ocr(self, frame):
        if self.hide:
            return ocr.OcrResult(width=1280, height=720)
        return self.ocr_result

    async def _read_uia(self, label, frame):
        if self.hide or "save" not in str(label).lower():
            return None
        t = self.uia
        return uia.UiaTarget(
            text=t.text,
            x=t.x,
            y=t.y,
            w=t.w,
            h=t.h,
            automation_id=t.automation_id,
            control_type=t.control_type,
            score=t.score,
        )

    def _uia_service(self):
        return self._uia_svc

    def _pointer_frame(self, frame):
        return (640, 360)

    def _step_start(self, label):
        self.steps.append(("start", label))

    def _step_end(self, ok, dur):
        self.steps.append(("end", ok))

    _point_arrow = staticmethod(AirDriveEngine._point_arrow)


def _make_host(engine=None, *, mode="dry-run", live=False, gate=None, executor=None):
    engine = engine if engine is not None else _Engine()
    ks = KillSwitch()
    backend = _FakeBackend()
    if executor is None:
        executor = AirDriveExecutor(
            backend,
            SessionClock(),
            ks,
            live=live,
            bridge=engine.bridge,
            step_start=engine._step_start,
            step_end=engine._step_end,
            display_rect=(0.0, 0.0, 1280.0, 720.0),
        )
    if gate is None:
        gate = SafetyGate(None, live=live, confirmations=False, platform="windows")
    host = PiToolHost(engine, executor=executor, killswitch=ks, gate=gate, mode=mode, task_text="test task")
    return host, engine, ks, backend


class _RecordingExecutor:
    def __init__(self):
        self.calls: list[tuple] = []

    async def execute(self, cmd, frame):
        self.calls.append((cmd, frame))
        return SimpleNamespace(error=None)


# ---------------------------------------------------------------- S3 references
def test_sequence_step_reference_resolves_control_id_and_coordinates():
    host, engine, _, backend = _make_host()

    async def go():
        r = await host.call(
            "desktop_sequence",
            {
                "steps": [
                    {"tool": "desktop_find_control", "args": {"query": "Save"}},
                    {
                        "tool": "desktop_click",
                        "args": {"control_id": {"$from_step": 1, "path": "details.candidates.0.id"}},
                    },
                    {
                        "tool": "desktop_click",
                        "args": {
                            "x": {"$from_step": 1, "path": "details.candidates.0.center.0"},
                            "y": {"$from_step": 1, "path": "details.candidates.0.center.1"},
                        },
                    },
                ]
            },
            "s1",
        )
        assert not r["isError"], r["text"]
        assert r["details"]["ok"] is True
        assert [s["ok"] for s in r["details"]["steps"]] == [True, True, True]
        clicks = [ev for ev in backend.events if ev.kind == "mouse_down"]
        assert len(clicks) == 2
        assert all((int(ev.x), int(ev.y)) == (140, 216) for ev in clicks)

    asyncio.run(go())


def test_sequence_rejects_forward_self_bad_paths_and_failed_step_refs():
    host, engine, _, backend = _make_host()

    async def go():
        # Forward, self and malformed references fail closed before executing.
        for ref in (
            {"$from_step": 2, "path": "details.ok"},
            {"$from_step": 1, "path": "details.ok"},
            {"$from_step": 0, "path": "details.ok"},
            {"$from_step": True, "path": "details.ok"},
            {"$from_step": "1", "path": "details.ok"},
        ):
            fresh, _, _, fresh_backend = _make_host()
            r = await fresh.call(
                "desktop_sequence",
                {
                    "steps": [
                        {"tool": "desktop_click", "args": ref},
                        {"tool": "desktop_wait", "args": {"ms": 1}},
                    ]
                },
                "bad",
            )
            assert r["isError"], (ref, r["text"])
            assert fresh_backend.events == []
            assert "steps" not in r["details"]

        # Malformed reference shape/path is rejected while planning.
        for bad_ref in (
            {"$from_step": 1},
            {"$from_step": 1, "path": "details.ok", "extra": 1},
            {"$from_step": 1, "path": "../details"},
            {"$from_step": 1, "path": ""},
        ):
            fresh, _, _, fresh_backend = _make_host()
            r = await fresh.call(
                "desktop_sequence",
                {
                    "steps": [
                        {"tool": "desktop_find_control", "args": {"query": "Save"}},
                        {"tool": "desktop_wait", "args": {"ms": bad_ref}},
                    ]
                },
                "badshape",
            )
            assert r["isError"] and "step 2" in r["text"], (bad_ref, r["text"])
            assert fresh_backend.events == []
            assert "steps" not in r["details"]

        # Valid-shaped paths that miss the prior result fail at the step and
        # respect stop_on_error.
        for bad_ref in (
            {"$from_step": 1, "path": "details.missing"},
            {"$from_step": 1, "path": "details.candidates.9.id"},
            {"$from_step": 1, "path": "details.candidates.0.id.extra"},
        ):
            fresh, _, _, fresh_backend = _make_host()
            r = await fresh.call(
                "desktop_sequence",
                {
                    "steps": [
                        {"tool": "desktop_find_control", "args": {"query": "Save"}},
                        {"tool": "desktop_wait", "args": {"ms": bad_ref}},
                    ]
                },
                "badpath",
            )
            assert r["isError"], (bad_ref, r["text"])
            assert fresh_backend.events == []
            steps = r["details"]["steps"]
            assert len(steps) == 2 and steps[0]["ok"] is True and steps[1]["ok"] is False

        # stop_on_error=false: a failed step's result cannot be referenced,
        # while later independent steps still run.
        r = await host.call(
            "desktop_sequence",
            {
                "stop_on_error": False,
                "steps": [
                    {"tool": "desktop_click", "args": {"control_id": "c999"}},
                    {
                        "tool": "desktop_wait",
                        "args": {"ms": {"$from_step": 1, "path": "details.ok"}},
                    },
                    {"tool": "desktop_wait", "args": {"ms": 1}},
                ],
            },
            "failedref",
        )
        assert r["isError"]
        steps = r["details"]["steps"]
        assert len(steps) == 3
        assert steps[0]["ok"] is False
        assert steps[1]["ok"] is False and "failed" in steps[1]["text"]
        assert steps[2]["ok"] is True
        assert backend.events == []

    asyncio.run(go())


# ---------------------------------------------------------------- G1 fresh revalidation
class _MovingGate:
    confirmations = True

    def __init__(self, on_assess):
        self.on_assess = on_assess
        self.assessed = 0

    async def assess(self, cmd, frame, task_text, under="", app=None):
        self.assessed += 1
        self.on_assess()
        return Verdict("allow", "", None, 0.0, "test")

    async def finalize(self, cmd, verdict):
        return verdict


def test_mutate_revalidates_on_fresh_frame_and_executes_fresh_coords():
    engine = _Engine()
    executor = _RecordingExecutor()
    host, _, _, _ = _make_host(engine, mode="drive", live=True, executor=executor)

    def move_target():
        engine.uia = uia.UiaTarget(
            text="Save",
            x=120,
            y=210,
            w=80,
            h=32,
            automation_id="saveBtn",
            control_type="ButtonControl",
            score=100.0,
        )

    gate = _MovingGate(move_target)
    host.gate = gate

    async def go():
        r = await host.call("desktop_find_control", {"query": "Save"}, "f1")
        assert not r["isError"], r["text"]
        cid = r["details"]["candidates"][0]["id"]
        r = await host.call("desktop_click", {"control_id": cid}, "c1")
        assert not r["isError"], r["text"]
        assert gate.assessed == 1
        assert len(executor.calls) == 1
        cmd, frame = executor.calls[0]
        assert cmd.verb == "click"
        # Target moved from center (140,216) to (160,226); the click uses fresh coords.
        assert (cmd.args["x"], cmd.args["y"]) == (160, 226)
        assert cmd.raw == "click 160 226"
        # Executed against the frame fetched after the gate, not the build-time frame.
        # (Outcome verification fetches additional post-action frames.)
        assert frame.seq == 3
        assert engine.frame_calls >= 3
        # UIA cache is cleared before and after post-gate revalidation so a
        # fast-path snapshot cannot replay pre-gate target coordinates.
        assert engine._uia_svc.invalidate_calls == 2

    asyncio.run(go())


def test_mutate_regrounds_both_drag_endpoints_after_gate():
    def ocr_two(a, b):
        return ocr.OcrResult(
            lines=(
                ocr.OcrLine(words=(ocr.OcrWord(*a, 0, True),)),
                ocr.OcrLine(words=(ocr.OcrWord(*b, 1, True),)),
            ),
            width=1280,
            height=720,
        )

    engine = _Engine(ocr_result=ocr_two(("Start", 100, 100, 80, 32), ("End", 500, 400, 80, 32)))
    executor = _RecordingExecutor()
    host, _, _, _ = _make_host(engine, mode="drive", live=True, executor=executor)
    host.gate = _MovingGate(
        lambda: setattr(
            engine,
            "ocr_result",
            # Both endpoints shifted but stay within revalidation distance.
            ocr_two(("Start", 130, 120, 80, 32), ("End", 540, 450, 80, 32)),
        )
    )

    async def go():
        r = await host.call("desktop_drag", {"from_target": "Start", "to_target": "End"}, "d1")
        assert not r["isError"], r["text"]
        assert len(executor.calls) == 1
        cmd, frame = executor.calls[0]
        assert cmd.verb == "drag"
        assert (cmd.args["x1"], cmd.args["y1"]) == (170, 136)
        assert (cmd.args["x2"], cmd.args["y2"]) == (580, 466)
        assert cmd.raw == "drag 170 136 580 466"
        assert frame.seq == 2
        assert engine.frame_calls >= 2

    asyncio.run(go())


def test_mutate_fails_closed_when_target_disappears_or_fresh_frame_missing():
    engine = _Engine()
    executor = _RecordingExecutor()
    host, _, _, _ = _make_host(engine, mode="drive", live=True, executor=executor)
    host.gate = _MovingGate(lambda: setattr(engine, "hide", True))

    async def go():
        r = await host.call("desktop_find_control", {"query": "Save"}, "f1")
        cid = r["details"]["candidates"][0]["id"]
        r = await host.call("desktop_click", {"control_id": cid}, "c1")
        assert r["isError"] and "moved or is no longer visible" in r["text"]
        assert executor.calls == []

        engine.hide = False
        engine.frame_calls = 0
        engine.fresh_none_after = 1  # build frame succeeds; post-gate fresh frame is None
        r = await host.call("desktop_click", {"control_id": cid}, "c2")
        assert r["isError"] and "frame" in r["text"].lower()
        assert executor.calls == []

    asyncio.run(go())


def test_uia_candidate_lookups_await_async_ensure_when_available():
    class _EnsureEngine(_Engine):
        def __init__(self):
            super().__init__()
            self.ensure_calls = 0

        def _uia_service(self):
            raise AssertionError("sync UIA service lookup must not run on the event loop")

        async def _ensure_uia_service_async(self):
            self.ensure_calls += 1
            return self._uia_svc

        async def _read_uia(self, label, frame):
            return None

    engine = _EnsureEngine()
    host, _, _, _ = _make_host(engine, mode="dry-run")

    async def go():
        r = await host.call("desktop_find_control", {"query": "Save"}, "f1")
        assert not r["isError"], r["text"]
        assert r["details"]["candidates"][0]["id"] == "c1"
        assert engine.ensure_calls == 1

        r = await host.call("desktop_point", {"target": "Save"}, "p1")
        assert not r["isError"], r["text"]
        assert engine.ensure_calls == 2

    asyncio.run(go())


# ---------------------------------------------------------------- G2 native OCR fallback
def _ocr_line(text, x, y, w=80, h=32, width=1280, height=720):
    return ocr.OcrResult(
        lines=(ocr.OcrLine(words=(ocr.OcrWord(text, x, y, w, h, 0, True),)),),
        width=width,
        height=height,
    )


def test_label_resolution_falls_back_to_native_ocr_on_miss():
    engine = _Engine(native_result=_ocr_line("Save", 300, 400))
    host, _, _, _ = _make_host(engine, mode="dry-run")

    async def go():
        r = await host.call("desktop_point", {"target": "Save"}, "p1")
        assert not r["isError"], r["text"]
        assert engine.native_calls == 1
        assert r["details"]["target"]["center"] == [340.0, 416.0]

    asyncio.run(go())


def test_ocr_revalidation_falls_back_to_native_ocr_on_miss():
    engine = _Engine(native_result=_ocr_line("Save", 110, 205))
    executor = _RecordingExecutor()
    host, _, _, _ = _make_host(engine, mode="dry-run", executor=executor)

    async def go():
        ref = host._from_ocr(ocr.OcrTarget(text="Save", x=100, y=200, w=80, h=32), score=99.0)
        r = await host.call("desktop_click", {"control_id": ref.id}, "c1")
        assert not r["isError"], r["text"]
        assert engine.native_calls >= 2  # resolve + post-gate fresh revalidation
        assert len(executor.calls) == 1
        cmd, _ = executor.calls[0]
        assert (cmd.args["x"], cmd.args["y"]) == (150, 221)

    asyncio.run(go())


def test_native_ocr_fallback_is_optional():
    engine = _Engine(has_native=False)
    engine.hide = True
    host, _, _, _ = _make_host(engine, mode="dry-run")

    async def go():
        r = await host.call("desktop_point", {"target": "Save"}, "p1")
        assert r["isError"] and "uniquely locate" in r["text"]

    asyncio.run(go())


# ---------------------------------------------------------------- R5 service token
def test_models_config_uses_service_token_when_available(monkeypatch):
    services = importlib.import_module("airdrive.services")
    monkeypatch.setattr(services, "service_token", lambda: "tok-test-123", raising=False)
    cfg = pi_harness.models_config()
    assert cfg["providers"]["airdrive-proxy"]["apiKey"] == "tok-test-123"


def test_models_config_falls_back_when_service_token_unavailable(monkeypatch):
    services = importlib.import_module("airdrive.services")
    monkeypatch.setattr(services, "service_token", None, raising=False)
    cfg = pi_harness.models_config()
    assert cfg["providers"]["airdrive-proxy"]["apiKey"] == "local-proxy"


# ---------------------------------------------------------------- R1 harness stop races
class _HarnessHost:
    def __init__(self):
        self.tool_calls = 0
        self.last_summary = ""

    async def call(self, name, args, tool_call_id=""):
        return {"text": "ok", "details": {}, "isError": False}


class _HarnessService:
    def __init__(self, done=None, *, block_abort=False):
        self.done = done or {"ok": True, "text": "Done."}
        self.started = 0
        self.aborts = 0
        self.block_abort = block_abort
        self._abort_gate = asyncio.Event()

    async def start_prompt(self, *, text, images, model, effort, event_callback, tool_handler):
        self.started += 1
        fut = asyncio.get_running_loop().create_future()
        fut.set_result(dict(self.done))
        return fut

    async def steer(self, *, text, images=None, timeout=8.0):
        return {"ok": True}

    async def abort(self, timeout=4.0):
        self.aborts += 1
        if self.block_abort:
            await self._abort_gate.wait()


def test_harness_checks_stop_after_frame_fetch_and_cleans_stale_abort_task():
    class StopEngine:
        _shutdown_requested = False
        _recent_tasks: list = []
        stop_once = True
        harness = None

        async def _fresh_frame(self, timeout=1.0):
            if self.stop_once and self.harness is not None:
                self.stop_once = False
                self.harness.interrupt("stop during frame fetch")
                await asyncio.sleep(0)  # let the abort task start before run returns
            return Frame(b"", 1280, 720, 0.0, 0, FrameDisplay)

    FrameDisplay = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
    service = _HarnessService(block_abort=True)
    engine = StopEngine()
    harness = PiHarness(
        service,
        engine=engine,
        host=_HarnessHost(),
        model="muse-ember-1.1",
        effort="low",
        mode="drive",
    )
    engine.harness = harness

    async def go():
        res = await asyncio.wait_for(harness.run("Click Save"), timeout=1.0)
        assert res.status == "stopped" and res.error is None
        assert service.started == 0
        assert harness._abort_task is None
        assert harness._running is False
        # A clean next run is not wedged or cancelled by the stale abort task.
        service.block_abort = False
        res2 = await asyncio.wait_for(harness.run("Open notepad"), timeout=1.0)
        assert res2.status == "done" and res2.summary == "Done."

    asyncio.run(go())


def test_models_json_with_service_token_uses_private_mode_on_posix(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("POSIX file modes only")
    monkeypatch.setattr(pi_harness, "pi_models_path", lambda: tmp_path / "pi-agent" / "models.json")
    monkeypatch.setattr(pi_harness, "models_config", lambda: {"providers": {}})
    path = pi_harness.ensure_models_json()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_bridge_run_prompt_rechecks_abort_after_model_setup():
    source = BRIDGE.read_text(encoding="utf-8")
    apply_at = source.index("await applyModelAndThinking(msg.model, msg.thinkingLevel);")
    check_at = source.index("if (marker.aborted)", apply_at)
    prompt_at = source.index("await session.prompt(msg.text", check_at)
    assert apply_at < check_at < prompt_at
    assert 'send({ type: "run_done", id: runId, ok: false, stopped: true' in source
    assert "$from_step" in source and "details.candidates.0.id" in source
    assert "AirDrive-Pi" in source
