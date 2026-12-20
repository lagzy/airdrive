"""Wave 1 Pi harness tests: speculative gating, session pruning, turn/loop
budgets, default thinking effort, hover, focus verification, and sequence
confirmation."""
from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import airdrive.pi_harness as pi_harness
import airdrive.pi_tools as pi_tools
from airdrive import ocr, uia
from airdrive.core.safety import KillSwitch
from airdrive.core.safety.gate import Verdict
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.pi_harness import PiHarness, PiService, pi_thinking_level, prune_pi_sessions
from airdrive.pi_tools import ControlRef, PiToolHost

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "airdrive" / "pi_runtime" / "bridge.mjs"


@pytest.fixture(autouse=True)
def _fixed_foreground(monkeypatch):
    monkeypatch.setattr(
        pi_harness,
        "foreground_window_info",
        lambda: {"app": "DemoApp", "title": "Demo Window"},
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
        for name in (
            "draw_cmd",
            "pointer",
            "agent_action",
            "agent_drag",
            "answer_text",
            "say_text",
            "clipboard_image",
            "confirm_request",
            "confirm_closed",
        ):
            setattr(self, name, _Signal(name, self.records))


class _FakeExecutor:
    def __init__(self):
        self.calls = []

    async def execute(self, cmd, frame):
        self.calls.append(cmd)
        return SimpleNamespace(error=None)


class _FocusService:
    def __init__(self, result=True):
        self.result = result
        self.calls = []

    async def focus_target(self, ref, *, display, frame_w, frame_h):
        self.calls.append((dict(ref), tuple(display), int(frame_w), int(frame_h)))
        return self.result


class _SequenceFocusService:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    async def focus_target(self, ref, *, display, frame_w, frame_h):
        self.calls.append((dict(ref), tuple(display), int(frame_w), int(frame_h)))
        return bool(self.results.pop(0)) if self.results else False


class _NoFocusService:
    def invalidate(self):
        return None


class _FakeEngine:
    def __init__(self, *, ocr_results=None, uia_target=None, svc=None):
        self.bridge = _FakeBridge()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
        self._shutdown_requested = False
        self._last_scroll = None
        self._recent_tasks = []
        self.loop = None
        self.ocr_results = list(ocr_results or [])
        self.uia_target = uia_target
        self.svc = svc if svc is not None else _FocusService()
        self.frame_calls = 0
        self.steps = []

    async def _fresh_frame(self, timeout=1.0):
        self.frame_calls += 1
        return Frame(b"", 1280, 720, float(self.frame_calls), self.frame_calls, self.display)

    async def _read_ocr(self, frame):
        if self.ocr_results:
            return self.ocr_results.pop(0)
        return ocr.OcrResult(width=1280, height=720)

    async def _read_uia(self, label, frame):
        if self.uia_target is None:
            return None
        return self.uia_target

    async def _ensure_uia_service_async(self):
        return self.svc

    def _uia_service(self):
        return self.svc

    def _pointer_frame(self, frame):
        return (0, 0)

    def _step_start(self, label):
        self.steps.append(("start", label))

    def _step_end(self, ok, elapsed):
        self.steps.append(("end", bool(ok)))

    def _point_arrow(self, ref, fw, fh, label):
        return f"arrow 10 10 {int(ref.center[0])} {int(ref.center[1])}"

    def _log(self, msg):
        return None


def _line(text, x, y, w=80, h=20):
    return ocr.OcrLine(words=(ocr.OcrWord(text=text, x=x, y=y, w=w, h=h, last=True),))


def _ocr_result(*lines):
    return ocr.OcrResult(lines=tuple(lines), width=1280, height=720)


class _ResizeEngine(_FakeEngine):
    async def _fresh_frame(self, timeout=1.0):
        self.frame_calls += 1
        w, h = (1280, 720) if self.frame_calls == 1 else (1920, 1080)
        return Frame(b"", w, h, float(self.frame_calls), self.frame_calls, self.display)


def _make_host(*, engine=None, mode="drive", gate=None, executor=None):
    engine = engine if engine is not None else _FakeEngine()
    ks = KillSwitch()
    executor = executor if executor is not None else _FakeExecutor()
    host = PiToolHost(engine, executor=executor, killswitch=ks, gate=gate, mode=mode, task_text="test task")
    return host, engine, executor, ks


# ---------------------------------------------------------------- S7 thinking
def test_thinking_level_empty_and_none_use_model_default_effort():
    assert pi_thinking_level("muse-ember-1.1", "") == "low"
    assert pi_thinking_level("muse-ember-1.1", None) == "low"
    assert pi_thinking_level("kimi-k3.1-pro", "") == "high"
    assert pi_thinking_level("kimi-k3.1-pro", None) == "high"
    assert pi_thinking_level("gpt-6-luna", None) == "low"
    assert pi_thinking_level("gpt-6-luna", "none") == "off"
    assert pi_thinking_level("muse-ember-1.1", "bogus") == "low"
    assert pi_thinking_level("muse-ember-1.1", "minimal") == "minimal"


def test_child_env_maps_empty_effort_to_default(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRDRIVE_PI_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AIRDRIVE_PI_WORKSPACE_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("AIRDRIVE_PI_SESSION_DIR", str(tmp_path / "sessions"))
    env = pi_harness._child_env(model="kimi-k3.1-pro", effort="")
    assert env["AIRDRIVE_PI_THINKING"] == "high"


# ---------------------------------------------------------------- S4 speculative
def test_speculative_host_allows_only_observation_annotation_and_safe_sequences():
    host, engine, executor, _ = _make_host()
    assert host.mutated is False
    host.set_speculative(True)

    async def go():
        r = await host.call("desktop_observe", {"include_image": False}, "o")
        assert not r["isError"], r
        r = await host.call("desktop_wait", {"ms": 1}, "w")
        assert not r["isError"], r
        r = await host.call("desktop_answer", {"text": "Working on it"}, "a")
        assert not r["isError"], r

        blocked = [
            ("desktop_click", {"x": 10, "y": 10}),
            ("desktop_drag", {"from_x": 1, "from_y": 1, "to_x": 5, "to_y": 5}),
            ("desktop_scroll", {"direction": "down"}),
            ("desktop_type", {"text": "hello"}),
            ("desktop_keys", {"keys": "return"}),
            ("desktop_open", {"target": "notepad"}),
            ("desktop_draw", {"kind": "box", "x": 1, "y": 1, "w": 10, "h": 10}),
            ("desktop_hover", {"x": 10, "y": 10}),
        ]
        before = len(executor.calls)
        for tool, args in blocked:
            res = await host.call(tool, args, tool)
            assert res["isError"] and "Speculative" in res["text"], (tool, res)
        assert len(executor.calls) == before
        assert host.mutated is False

        seq_blocked = await host.call(
            "desktop_sequence",
            {
                "steps": [
                    {"tool": "desktop_wait", "args": {"ms": 1}},
                    {"tool": "desktop_click", "args": {"x": 10, "y": 10}},
                ]
            },
            "sb",
        )
        assert seq_blocked["isError"] and "Speculative" in seq_blocked["text"]
        assert len(executor.calls) == before

        seq_ok = await host.call(
            "desktop_sequence",
            {
                "steps": [
                    {"tool": "desktop_wait", "args": {"ms": 1}},
                    {"tool": "desktop_answer", "args": {"text": "Still reading"}},
                ]
            },
            "sa",
        )
        assert not seq_ok["isError"], seq_ok
        assert [c.verb for c in executor.calls[-2:]] == ["wait", "answer"]

        # Leaving speculative mode restores normal mutation and records mutated.
        host.set_speculative(False)
        r = await host.call("desktop_click", {"x": 10, "y": 10}, "c")
        assert not r["isError"], r
        assert host.mutated is True

    asyncio.run(go())


# ---------------------------------------------------------------- G5 focus
def test_desktop_type_and_keys_verify_focus_before_input():
    svc = _FocusService(True)
    engine = _FakeEngine(ocr_results=[_ocr_result(_line("Save", 100, 100))], svc=svc)
    host, _, executor, _ = _make_host(engine=engine)

    async def go():
        r = await host.call("desktop_type", {"text": "hello", "target": "Save"}, "t1")
        assert not r["isError"], r
        assert [c.verb for c in executor.calls] == ["type"]
        assert r["details"]["focus_target"]["text"] == "Save"
        # Verified once before the gate and again on the fresh frame right before input.
        assert len(svc.calls) == 2
        ref, display, fw, fh = svc.calls[0]
        assert ref["text"] == "Save" and ref["control_type"] == "Text"
        assert ref["x"] == 100.0 and ref["y"] == 100.0
        assert display == (0.0, 0.0, 1280.0, 720.0)
        assert (fw, fh) == (1280, 720)
        assert svc.calls[1][0] == ref

        engine.ocr_results = [_ocr_result(_line("Save", 100, 100))]
        r = await host.call("desktop_keys", {"keys": "return", "target": "Save"}, "k1")
        assert not r["isError"], r
        assert [c.verb for c in executor.calls] == ["type", "press"]
        assert len(svc.calls) == 4

    asyncio.run(go())


def test_focus_refusal_blocks_input_and_missing_resolver_fails_closed():
    svc = _FocusService(False)
    engine = _FakeEngine(ocr_results=[_ocr_result(_line("Save", 100, 100))], svc=svc)
    host, _, executor, _ = _make_host(engine=engine)

    async def go():
        r = await host.call("desktop_type", {"text": "hello", "target": "Save"}, "t1")
        assert r["isError"] and "focus" in r["text"].lower()
        assert executor.calls == []

        missing_engine = _FakeEngine(
            ocr_results=[_ocr_result(_line("Save", 100, 100))], svc=_NoFocusService()
        )
        missing_host, _, missing_executor, _ = _make_host(engine=missing_engine)
        r = await missing_host.call("desktop_type", {"text": "hello", "target": "Save"}, "t2")
        assert r["isError"] and "focus" in r["text"].lower()
        assert missing_executor.calls == []

        # Dry-run grounds the target but never touches real focus.
        dry_svc = _FocusService(True)
        dry_engine = _FakeEngine(
            ocr_results=[_ocr_result(_line("Save", 100, 100))], svc=dry_svc
        )
        dry_host, _, dry_executor, _ = _make_host(engine=dry_engine, mode="dry-run")
        r = await dry_host.call("desktop_type", {"text": "hello", "target": "Save"}, "t3")
        assert not r["isError"], r
        assert dry_svc.calls == []
        assert [c.verb for c in dry_executor.calls] == ["type"]

    asyncio.run(go())


def test_focus_is_reverified_on_fresh_frame_before_input():
    ok_svc = _SequenceFocusService([True, True])
    engine = _ResizeEngine(ocr_results=[_ocr_result(_line("Save", 100, 100))], svc=ok_svc)
    host, _, executor, _ = _make_host(engine=engine)

    async def go():
        r = await host.call("desktop_type", {"text": "hello", "target": "Save"}, "t1")
        assert not r["isError"], r
        assert [c.verb for c in executor.calls] == ["type"]
        assert len(ok_svc.calls) == 2
        assert ok_svc.calls[0][2:] == (1280, 720)
        assert ok_svc.calls[1][2:] == (1920, 1080)

        lost_svc = _SequenceFocusService([True, False])
        lost_engine = _ResizeEngine(
            ocr_results=[_ocr_result(_line("Save", 100, 100))], svc=lost_svc
        )
        lost_host, _, lost_executor, _ = _make_host(engine=lost_engine)
        r = await lost_host.call("desktop_keys", {"keys": "return", "target": "Save"}, "k1")
        assert r["isError"] and "focus" in r["text"].lower()
        assert lost_executor.calls == []
        assert len(lost_svc.calls) == 2

    asyncio.run(go())


def test_coordinate_targets_pass_coords_ref_to_focus_target():
    svc = _FocusService(True)
    engine = _FakeEngine(svc=svc)
    host, _, executor, _ = _make_host(engine=engine)

    async def go():
        r = await host.call("desktop_type", {"text": "hello", "x": 100, "y": 200}, "tc")
        assert not r["isError"], r
        assert [c.verb for c in executor.calls] == ["type"]
        # Verified before the gate and re-verified after; both carry the coords ref.
        assert len(svc.calls) == 2
        payload = svc.calls[0][0]
        assert payload["automation_id"] == ""
        assert payload["text"] == ""
        assert payload["control_type"] == ""
        assert payload["x"] == 100.0 and payload["y"] == 200.0
        assert payload["w"] == 1.0 and payload["h"] == 1.0
        assert payload.get("source") == "coords"

        r = await host.call("desktop_keys", {"keys": "return", "x": 50, "y": 60}, "kc")
        assert not r["isError"], r
        assert [c.verb for c in executor.calls] == ["type", "press"]
        payload = svc.calls[2][0]
        assert payload["x"] == 50.0 and payload["y"] == 60.0
        assert payload["text"] == "" and payload["automation_id"] == ""

    asyncio.run(go())


# ---------------------------------------------------------------- G4 hover
def test_desktop_hover_dwells_and_returns_new_tooltip_text(monkeypatch):
    monkeypatch.setattr(pi_tools, "HOVER_DWELL_S", 0.01)
    engine = _FakeEngine(
        ocr_results=[
            _ocr_result(_line("Background", 50, 50)),
            _ocr_result(
                _line("Background", 50, 50),
                _line("Save changes (Ctrl+S)", 220, 310, w=150, h=20),
            ),
        ]
    )
    host, _, executor, _ = _make_host(engine=engine, mode="drive")

    async def go():
        r = await host.call("desktop_hover", {"x": 300, "y": 300}, "h1")
        assert not r["isError"], r
        assert r["details"]["tooltip"] == "Save changes (Ctrl+S)"
        assert "Save changes (Ctrl+S)" in r["text"]
        assert executor.calls and executor.calls[-1].verb == "move"
        assert executor.calls[-1].raw == "move 300 300"
        assert host.mutated is True

        # A hover with no new OCR text reports no tooltip.
        engine.ocr_results = [
            _ocr_result(_line("Background", 50, 50)),
            _ocr_result(_line("Background", 50, 50)),
        ]
        r = await host.call("desktop_hover", {"x": 300, "y": 300}, "h2")
        assert not r["isError"], r
        assert r["details"]["tooltip"] == ""
        assert "no new tooltip" in r["text"].lower()

        # Guide and dry-run hosts refuse hover.
        guide_host, _, _, _ = _make_host(mode="guide")
        r = await guide_host.call("desktop_hover", {"x": 10, "y": 10}, "h3")
        assert r["isError"]
        dry_host, _, _, _ = _make_host(mode="dry-run")
        r = await dry_host.call("desktop_hover", {"x": 10, "y": 10}, "h4")
        assert r["isError"] and "Drive" in r["text"]

    asyncio.run(go())


# ---------------------------------------------------------------- F8 sequence confirm
class _SeqGate:
    confirmations = True
    live = True

    def __init__(self):
        async def original(cmd, verdict):
            return False

        self.confirm = original
        self.original = original
        self.reasons = []

    async def assess(self, cmd, frame, task_text, **kwargs):
        return Verdict("confirm", "needs sequence approval", None, 0.0, "test")

    async def finalize(self, cmd, v):
        if v.action == "confirm" and self.live:
            ok = False
            if self.confirm is not None:
                try:
                    ok = await self.confirm(cmd, v)
                except Exception:
                    ok = False
            if ok:
                v.action = "allow"
            else:
                v.action = "deny"
        return v


class _ConfirmEngine(_FakeEngine):
    def __init__(self, grant=True):
        super().__init__()
        self.grant = grant
        self.confirm_calls = []

    async def _confirm_sequence(self, plan, cmd, reason):
        self.confirm_calls.append((plan, cmd, reason))
        return self.grant


def test_sequence_confirmation_is_asked_once_cached_and_restored():
    gate = _SeqGate()
    engine = _ConfirmEngine(True)
    host, _, executor, _ = _make_host(engine=engine, gate=gate)

    async def go():
        r = await host.call(
            "desktop_sequence",
            {
                "stop_on_error": False,
                "steps": [
                    {"tool": "desktop_click", "args": {"x": 10, "y": 10}},
                    {"tool": "desktop_click", "args": {"x": 40, "y": 40}},
                ],
            },
            "s1",
        )
        assert not r["isError"], r
        assert len(engine.confirm_calls) == 1
        plan, cmd, reason = engine.confirm_calls[0]
        assert [step["tool"] for step in plan] == ["desktop_click", "desktop_click"]
        assert plan[0]["args"] == {"x": 10, "y": 10}
        assert cmd.raw == "click 10 10"
        assert reason == "needs sequence approval"
        assert [c.raw for c in executor.calls] == ["click 10 10", "click 40 40"]
        assert gate.confirm is gate.original

        # Denying aborts even when stop_on_error is false.
        deny_gate = _SeqGate()
        deny_engine = _ConfirmEngine(False)
        deny_host, _, deny_executor, _ = _make_host(engine=deny_engine, gate=deny_gate)
        r = await deny_host.call(
            "desktop_sequence",
            {
                "stop_on_error": False,
                "steps": [
                    {"tool": "desktop_click", "args": {"x": 10, "y": 10}},
                    {"tool": "desktop_click", "args": {"x": 40, "y": 40}},
                ],
            },
            "s2",
        )
        assert r["isError"]
        assert len(deny_engine.confirm_calls) == 1
        assert len(r["details"]["steps"]) == 1
        assert "confirmation declined" in r["text"]
        assert deny_executor.calls == []
        assert deny_gate.confirm is deny_gate.original

    asyncio.run(go())


# ---------------------------------------------------------------- S6 harness budgets
class _HarnessEngine:
    _shutdown_requested = False
    _recent_tasks: list = []

    def __init__(self, cfg=None):
        self.cfg = cfg
        self.loop = None
        self._steps = []

    async def _fresh_frame(self, timeout=1.0):
        return None

    def _pointer_frame(self, frame):
        return (0, 0)

    def _log(self, msg):
        return None


class _SteerService:
    def __init__(self, ack=None, gate=None):
        self.ack = ack or {"ok": True}
        self.gate = gate
        self.steered = []
        self.aborts = 0

    async def steer(self, *, text, images=None, timeout=8.0):
        self.steered.append(text)
        if self.gate is not None:
            await self.gate.wait()
        return dict(self.ack)

    async def abort(self, timeout=4.0):
        self.aborts += 1


class _LiveService:
    def __init__(self):
        self.cb = None
        self.tool_handler = None
        self.fut = None
        self.started = None
        self.aborts = 0

    async def start_prompt(self, *, text, images, model, effort, event_callback, tool_handler):
        self.cb = event_callback
        self.tool_handler = tool_handler
        self.fut = asyncio.get_running_loop().create_future()
        if self.started is not None:
            self.started.set()
        return self.fut

    async def abort(self, timeout=4.0):
        self.aborts += 1
        if self.fut is not None and not self.fut.done():
            self.fut.set_result({"ok": False, "stopped": True, "error": "stopped"})


class _Cfg:
    def __init__(self, turns):
        self.turns = turns

    def turns_for(self, mode):
        return self.turns


class _Host:
    last_summary = ""
    tool_calls = 0

    async def call(self, name, args, tool_call_id=""):
        return {"text": "ok", "details": {}, "isError": False}


async def _run_with_events(limit, events, done_text=None, max_seconds=10.0):
    service = _LiveService()
    service.started = asyncio.Event()
    harness = PiHarness(
        service,
        engine=_HarnessEngine(_Cfg(limit) if limit is not None else None),
        host=_Host(),
        model="muse-ember-1.1",
        effort="low",
        mode="drive",
        max_seconds=max_seconds,
    )
    task = asyncio.create_task(harness.run("do the task"))
    await asyncio.wait_for(service.started.wait(), timeout=2.0)
    for ev in events:
        service.cb(ev)
    if done_text is not None and service.fut is not None and not service.fut.done():
        service.fut.set_result({"ok": True, "text": done_text})
    result = await asyncio.wait_for(task, timeout=5.0)
    return result, service, harness


def test_limit_hook_blocks_dispatch_synchronously_before_abort_completes():
    async def go():
        engine = _FakeEngine()
        engine.cfg = _Cfg(1)
        host, _, executor, _ = _make_host(engine=engine)
        service = _LiveService()
        service.started = asyncio.Event()
        harness = PiHarness(
            service,
            engine=engine,
            host=host,
            model="muse-ember-1.1",
            effort="low",
            mode="drive",
            max_seconds=10.0,
        )
        task = asyncio.create_task(harness.run("do the task"))
        await asyncio.wait_for(service.started.wait(), timeout=2.0)
        service.cb({"kind": "tool_start", "tool": "desktop_wait", "args": {"ms": 1}})
        service.cb({"kind": "tool_start", "tool": "desktop_wait", "args": {"ms": 2}})
        # The hook is set synchronously; a racing side-effect call fails closed.
        r = await host.call("desktop_click", {"x": 10, "y": 10}, "race")
        assert r["isError"] and "turn budget" in r["text"]
        assert executor.calls == []
        assert host.mutated is False
        result = await asyncio.wait_for(task, timeout=5.0)
        assert result.status == "max_turns"

        # Repeat-loop limit uses the same synchronous gate.
        engine2 = _FakeEngine()
        host2, _, executor2, _ = _make_host(engine=engine2)
        service2 = _LiveService()
        service2.started = asyncio.Event()
        harness2 = PiHarness(
            service2,
            engine=engine2,
            host=host2,
            model="muse-ember-1.1",
            effort="low",
            mode="drive",
            max_seconds=10.0,
        )
        task2 = asyncio.create_task(harness2.run("do the task"))
        await asyncio.wait_for(service2.started.wait(), timeout=2.0)
        same = {"kind": "tool_start", "tool": "desktop_observe", "args": {"include_image": False}}
        for _ in range(3):
            service2.cb(same)
        r = await host2.call("desktop_click", {"x": 10, "y": 10}, "race2")
        assert r["isError"] and "repeat loop" in r["text"]
        assert executor2.calls == []
        assert host2.mutated is False
        result2 = await asyncio.wait_for(task2, timeout=5.0)
        assert result2.status == "error"

    asyncio.run(go())


def test_steer_urgent_direct_delivery_and_dedup():
    async def go():
        service = _SteerService({"ok": True})
        harness = PiHarness(
            service, engine=_HarnessEngine(), host=_Host(), model="muse-ember-1.1",
            effort="low", mode="drive",
        )
        assert await harness.steer_urgent("open the second tab") is True
        assert service.steered == [pi_harness._STEERING_MARKER + "open the second tab"]
        # Direct duplicate within the recent window is not resent.
        assert await harness.steer_urgent("open the second tab") is True
        assert len(service.steered) == 1

        fail_service = _SteerService({"ok": False, "idle": True})
        fail = PiHarness(
            fail_service, engine=_HarnessEngine(), host=_Host(), model="muse-ember-1.1",
            effort="low", mode="drive",
        )
        assert await fail.steer_urgent("switch tab") is False
        assert fail.take_late_utterances() == []
        fail._stopped = True
        assert await fail.steer_urgent("again") is False
        assert len(fail_service.steered) == 1

    asyncio.run(go())


def test_steer_urgent_does_not_duplicate_add_utterance_delivery():
    async def go():
        gate = asyncio.Event()
        service = _SteerService({"ok": True}, gate=gate)
        harness = PiHarness(
            service, engine=_HarnessEngine(), host=_Host(), model="muse-ember-1.1",
            effort="low", mode="drive",
        )
        harness._running = True
        harness.add_utterance("open the second tab")
        await asyncio.sleep(0)
        assert len(service.steered) == 1
        urgent_task = asyncio.create_task(harness.steer_urgent("open the second tab"))
        await asyncio.sleep(0)
        gate.set()
        assert await asyncio.wait_for(urgent_task, timeout=2.0) is True
        await asyncio.gather(*list(harness._bg_tasks))
        assert len(service.steered) == 1

        service2 = _SteerService({"ok": True})
        harness2 = PiHarness(
            service2, engine=_HarnessEngine(), host=_Host(), model="muse-ember-1.1",
            effort="low", mode="drive",
        )
        harness2._running = True
        assert await harness2.steer_urgent("change it") is True
        harness2.add_utterance("change it")
        await asyncio.gather(*list(harness2._bg_tasks))
        assert len(service2.steered) == 1

    asyncio.run(go())


def test_turn_budget_aborts_with_max_turns():
    events = [
        {"kind": "tool_start", "tool": "desktop_wait", "args": {"ms": 1}},
        {"kind": "tool_start", "tool": "desktop_wait", "args": {"ms": 2}},
        {"kind": "tool_start", "tool": "desktop_wait", "args": {"ms": 3}},
    ]
    result, service, harness = asyncio.run(_run_with_events(2, events))
    assert result.status == "max_turns"
    assert result.error and "turn budget" in result.error and "2 tool turns" in result.error
    assert result.turns == 3
    assert service.aborts >= 1


def test_repeat_loop_aborts_with_error():
    same = {"kind": "tool_start", "tool": "desktop_observe", "args": {"include_image": False}}
    result, service, _ = asyncio.run(_run_with_events(30, [same, same, same]))
    assert result.status == "error"
    assert result.error and "repeated" in result.error
    assert service.aborts >= 1


def test_non_looping_turns_still_finish_done():
    events = [
        {"kind": "tool_start", "tool": "desktop_observe", "args": {"include_image": False}},
        {"kind": "tool_start", "tool": "desktop_observe", "args": {"include_image": False}},
        {"kind": "tool_start", "tool": "desktop_wait", "args": {"ms": 1}},
        {"kind": "tool_start", "tool": "desktop_wait", "args": {"ms": 1}},
    ]
    result, service, _ = asyncio.run(_run_with_events(30, events, done_text="Done"))
    assert result.status == "done"
    assert service.aborts == 0


def test_turn_budget_defaults_to_unlimited():
    drive = PiHarness(
        _LiveService(), engine=_HarnessEngine(), host=_Host(), model="muse-ember-1.1",
        effort="low", mode="drive",
    )
    guide = PiHarness(
        _LiveService(), engine=_HarnessEngine(), host=_Host(), model="muse-ember-1.1",
        effort="low", mode="guide",
    )
    assert drive._turn_budget() == 0
    assert guide._turn_budget() == 0
    assert PiHarness(
        _LiveService(), engine=_HarnessEngine(_Cfg(0)), host=_Host(), model="muse-ember-1.1",
        effort="low", mode="drive",
    )._turn_budget() == 0
    assert PiHarness(
        _LiveService(), engine=_HarnessEngine(_Cfg(7)), host=_Host(), model="muse-ember-1.1",
        effort="low", mode="drive",
    )._turn_budget() == 7


def test_unlimited_turn_budget_never_aborts():
    events = [
        {"kind": "tool_start", "tool": "desktop_wait", "args": {"ms": i % 2}}
        for i in range(40)
    ]
    result, service, _ = asyncio.run(_run_with_events(0, events, done_text="Done"))
    assert result.status == "done"
    assert result.turns == 40
    assert service.aborts == 0


def test_config_and_legacy_brain_default_to_unlimited_turns():
    from airdrive.core.brain.loop import BrainConfig
    from airdrive.core.config import Config

    assert Config().turns_for("drive") == 0
    assert Config().turns_for("dry-run") == 0
    assert Config(max_turns=12).turns_for("drive") == 12
    assert BrainConfig().max_turns == 0
    assert Config().max_seconds == 0.0
    assert Config(max_seconds=30.0).max_seconds == 30.0
    assert BrainConfig().max_seconds == 0.0


def test_unlimited_time_budget_never_times_out():
    result, service, harness = asyncio.run(
        _run_with_events(None, [], done_text="Done", max_seconds=0.0)
    )
    assert result.status == "done"
    assert harness.max_seconds == 0.0
    assert service.aborts == 0


def test_desktop_click_refuses_airdrive_own_window(monkeypatch):
    monkeypatch.setattr(pi_tools, "point_is_own_window", lambda x, y, pid: True)
    host, _, executor, _ = _make_host()
    result = asyncio.run(host.call("desktop_click", {"x": 100, "y": 100}, "own"))
    assert result["isError"] is True
    assert "AirDrive's own window" in result["text"]
    assert executor.calls == []


def test_pi_service_restart_cleans_state_and_restarts():
    async def go():
        service = PiService()
        calls = []
        service.session_id = "old-session"
        service.session_file = "/tmp/old.jsonl"
        service.ready_info = {"old": True}

        async def fake_close():
            calls.append("close")
            service.session_id = None

        async def fake_start(*, model, effort):
            calls.append(("start", model, effort))
            service.session_id = "new-session"

        service.close = fake_close
        service.ensure_started = fake_start
        await service.restart(model="muse-ember-1.1", effort="high")
        assert calls == ["close", ("start", "muse-ember-1.1", "high")]
        assert service.session_id == "new-session"
        assert service.session_file is None
        assert service.ready_info == {}

    asyncio.run(go())


# ---------------------------------------------------------------- S5 session pruning
def test_prune_pi_sessions_keeps_newest_and_active(tmp_path):
    now = time.time()
    files = []
    for i in range(4):
        path = tmp_path / f"s{i}.jsonl"
        path.write_text("{}\n", encoding="utf-8")
        os.utime(path, (now - (4 - i) * 3600, now - (4 - i) * 3600))
        files.append(path)
    # files[0] oldest, files[3] newest.
    deleted = prune_pi_sessions(tmp_path, keep=2, max_age_s=None)
    assert deleted == 2
    assert not files[0].exists() and not files[1].exists()
    assert files[2].exists() and files[3].exists()

    active = files[2]
    deleted = prune_pi_sessions(tmp_path, keep=1, max_age_s=None, keep_active=str(active))
    assert files[3].exists() and active.exists()
    assert deleted == 0

    aged_dir = tmp_path / "aged"
    aged_dir.mkdir()
    old = aged_dir / "ancient.jsonl"
    old.write_text("{}\n", encoding="utf-8")
    old_mtime = now - 10 * 24 * 3600
    os.utime(old, (old_mtime, old_mtime))
    fresh = aged_dir / "fresh.jsonl"
    fresh.write_text("{}\n", encoding="utf-8")
    os.utime(fresh, (now, now))
    deleted = prune_pi_sessions(aged_dir, keep=10, max_age_s=3600)
    assert deleted == 1 and not old.exists() and fresh.exists()


def _node() -> str:
    node = pi_harness.pi_node_path()
    if not node:
        pytest.skip("Node.js not installed")
    return node


def _run_node(node: str, script: str) -> str:
    proc = subprocess.run(
        [node, "-e", script], capture_output=True, text=True, timeout=30
    )
    assert proc.returncode == 0, (proc.stderr or proc.stdout).strip()
    return proc.stdout


def _extract_function(source: str, name: str) -> str:
    match = re.search(rf"  function {re.escape(name)}\([\s\S]*?\n  \}}\n", source)
    assert match, f"{name} helper not found in bridge.mjs"
    return match.group(0)


def test_bridge_session_image_and_file_pruning_helpers(tmp_path):
    node = _node()
    source = BRIDGE.read_text(encoding="utf-8")
    assert "rotateSession" in source and "session_rotated" in source
    assert "sessionTaskCount" in source and "sessionRotationReason" in source
    helper = "\n".join(
        _extract_function(source, name)
        for name in ("scrubMessageContent", "pruneSessionImages", "pruneOldSessions")
    )
    dir_literal = json.dumps(str(tmp_path))
    script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const SESSION_KEEP_FILES = 2;
const SESSION_KEEP_RECENT_IMAGES = 2;
let session = null;
""" + helper + r"""
const sessionDir = """ + dir_literal + r""";
const file = path.join(sessionDir, "active.jsonl");
const entries = [
  { type: "session", id: "s" },
  { type: "message", id: "m1", message: { role: "user", content: [
    { type: "text", text: "one" },
    { type: "image", data: "AAAA", mimeType: "image/jpeg" },
  ] } },
  { type: "message", id: "m2", message: { role: "user", content: [
    { type: "image", data: "BBBB", mimeType: "image/jpeg" },
  ] } },
  { type: "message", id: "m3", message: { role: "user", content: [
    { type: "image", data: "CCCC", mimeType: "image/jpeg" },
  ] } },
];
fs.writeFileSync(file, entries.map((e) => JSON.stringify(e)).join("\n") + "\n");
const stripped = pruneSessionImages(file, 1);
assert.equal(stripped, 2);
const out = fs.readFileSync(file, "utf8").trim().split("\n").map((l) => JSON.parse(l));
assert.equal(out[0].id, "s");
assert.equal(out[1].message.content[1].type, "text");
assert.equal(out[1].message.content[1].text, "[screenshot omitted]");
assert.equal(out[2].message.content[0].type, "text");
assert.equal(out[3].message.content[0].type, "image");
assert.equal(out[3].message.content[0].data, "CCCC");

// Session file pruning keeps the newest N plus the active file.
for (let i = 0; i < 4; i++) {
  const p = path.join(sessionDir, `old${i}.jsonl`);
  fs.writeFileSync(p, "{}\n");
  const t = new Date(Date.now() - (4 - i) * 60000);
  fs.utimesSync(p, t, t);
}
const newestActive = path.join(sessionDir, "active.jsonl");
const future = new Date(Date.now() + 60000);
fs.utimesSync(newestActive, future, future);
const deleted = pruneOldSessions(2, newestActive);
assert.equal(deleted, 3);
assert.equal(fs.existsSync(newestActive), true);
assert.equal(fs.existsSync(path.join(sessionDir, "old3.jsonl")), true);
assert.equal(fs.existsSync(path.join(sessionDir, "old2.jsonl")), false);
assert.equal(fs.existsSync(path.join(sessionDir, "old1.jsonl")), false);
assert.equal(fs.existsSync(path.join(sessionDir, "old0.jsonl")), false);
"""
    # node script needs require in CJS mode (node -e default) and pass sessionDir path.
    _run_node(node, script)


def test_bridge_has_hover_focus_schema_and_bridge_syntax():
    node = _node()
    source = BRIDGE.read_text(encoding="utf-8")
    assert "desktop_hover" in source
    assert "desktop_hover: \"Hover over control\"" in source
    assert "Use desktop_hover" in source
    type_block = source[source.index('name: "desktop_type"') : source.index('name: "desktop_type"') + 700]
    assert "...targetProps" in type_block
    keys_block = source[source.index('name: "desktop_keys"') : source.index('name: "desktop_keys"') + 700]
    assert "...targetProps" in keys_block
    hover_block = source[source.index('name: "desktop_hover"') : source.index('name: "desktop_hover"') + 500]
    assert "...targetProps" in hover_block
    assert "confirmed once" in source
    proc = subprocess.run(
        [node, "--check", str(BRIDGE)], capture_output=True, text=True, timeout=30
    )
    assert proc.returncode == 0, (proc.stderr or proc.stdout).strip()
