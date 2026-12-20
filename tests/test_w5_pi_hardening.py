"""Wave 5 Pi-tool hardening: sequence takeover / dialog guard and secure-field
typing refusal, plus prompt/schema wiring."""
from __future__ import annotations

import asyncio
import base64
import io
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

import airdrive.pi_harness as pi_harness
import airdrive.pi_tools as pi_tools
from airdrive import ocr, uia
from airdrive.core.safety import KillSwitch
from airdrive.core.safety.gate import Verdict
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.pi_tools import ControlRef, PiToolHost

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "airdrive" / "pi_runtime" / "bridge.mjs"


def _jpeg(color=(255, 255, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (320, 200), color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class _Service:
    def __init__(self, targets=None):
        self.targets = list(targets or [])
        self.focus_results: list[bool] = []
        self.focus_calls: list[dict] = []
        self.invalidated = 0

    async def candidates(self, query, **kwargs):
        return list(self.targets)

    async def focus_target(self, ref, *, display, frame_w, frame_h):
        self.focus_calls.append(dict(ref))
        return self.focus_results.pop(0) if self.focus_results else True

    def invalidate(self):
        self.invalidated += 1


class _Engine:
    def __init__(
        self,
        *,
        ocr_result=None,
        targets=None,
        varying=True,
        monitor=None,
    ):
        self.bridge = SimpleNamespace()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
        self._shutdown_requested = False
        self._last_scroll = None
        self._recent_tasks = []
        self._step_calls = []
        self.ocr_result = ocr_result if ocr_result is not None else ocr.OcrResult()
        self.service = _Service(targets)
        self.uia_targets = list(targets or [])
        self.varying = varying
        self.frame_calls = 0
        self._static_frame = Frame(
            _jpeg(),
            320,
            200,
            0.0,
            1,
            self.display,
            changed=True,
            meta={"frame_seq": 1, "changed": True},
        )
        self._active_monitor = monitor
        self._active_brain = None
        self.brain = None
        self.pause_calls = 0

    async def _fresh_frame(self, timeout=1.0):
        self.frame_calls += 1
        if not self.varying:
            return self._static_frame
        palette = [(250, 250, 250), (15, 15, 15), (180, 80, 40), (40, 90, 200), (230, 230, 20)]
        color = palette[(self.frame_calls - 1) % len(palette)]
        return Frame(
            _jpeg(color),
            320,
            200,
            float(self.frame_calls),
            self.frame_calls,
            self.display,
            changed=True,
            meta={"frame_seq": self.frame_calls, "changed": True},
        )

    async def _read_ocr(self, frame):
        return self.ocr_result

    async def _read_uia(self, label, frame):
        if not self.uia_targets:
            return None
        return self.uia_targets[0]

    async def _ensure_uia_service_async(self):
        return self.service

    def _uia_service(self):
        return self.service

    def _pointer_frame(self, frame):
        return (10, 10)

    def _step_start(self, label):
        self._step_calls.append(("start", label))

    def _step_end(self, ok, dur):
        self._step_calls.append(("end", bool(ok)))

    async def _wait_if_paused(self):
        self.pause_calls += 1

    def _log(self, msg):
        return None


class _Executor:
    def __init__(self, engine=None, on_execute=None):
        self.engine = engine
        self.on_execute = on_execute
        self.calls = []

    async def execute(self, cmd, frame):
        self.calls.append(cmd)
        if self.on_execute is not None:
            self.on_execute(self.engine, cmd)
        return SimpleNamespace(error=None)


def _line(text, x, y, w=80, h=20):
    return ocr.OcrLine(
        words=(ocr.OcrWord(text=text, x=x, y=y, w=w, h=h, last=True),)
    )


def _ocr_result(*lines):
    return ocr.OcrResult(lines=tuple(lines), width=320, height=200)


def _make_host(engine, *, executor=None, mode="drive", gate=None):
    executor = executor or _Executor(engine)
    host = PiToolHost(
        engine,
        executor=executor,
        killswitch=KillSwitch(),
        gate=gate,
        mode=mode,
        task_text="hardening test",
    )
    return host, executor


@pytest.fixture(autouse=True)
def _fast_and_foreground(monkeypatch):
    state = {"info": {"app": "DemoApp", "title": "Demo Window", "pid": 12345}}
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: dict(state["info"]))
    monkeypatch.setattr(pi_tools, "VERIFY_SETTLE_S", 0.0)
    monkeypatch.setattr(pi_tools, "VERIFY_RETRY_SETTLE_S", 0.0)
    return state


# ---------------------------------------------------------------- secure refs
def test_control_ref_secure_flag_from_uia_and_ocr_labels():
    engine = _Engine(varying=False)
    host, _ = _make_host(engine)

    target = uia.UiaTarget(
        text="Account",
        x=10,
        y=20,
        w=100,
        h=30,
        automation_id="pwd",
        control_type="EditControl",
        password=True,
    )
    ref = host._from_uia(target)
    assert ref.password is True and ref.secure is True
    assert host._as_details(ref)["password"] is True
    assert "protected" in host._as_line(ref).lower()

    label_ref = host._from_ocr(ocr.OcrTarget(text="Password", x=10, y=20, w=80, h=20))
    assert label_ref.password is True
    pin_ref = host._from_ocr(ocr.OcrTarget(text="PIN", x=10, y=60, w=40, h=20))
    assert pin_ref.password is True
    plain_ref = host._from_ocr(ocr.OcrTarget(text="Search", x=10, y=100, w=80, h=20))
    assert plain_ref.password is False
    assert host._as_details(plain_ref)["password"] is False

    explicit = ControlRef("", "Password", 1, 2, 3, 4, "uia", control_type="EditControl", password=True)
    assert explicit.password is True and explicit.secure is True


def test_find_control_marks_protected_and_observe_mentions_and_redacts():
    target = uia.UiaTarget(
        text="Password",
        x=100,
        y=100,
        w=100,
        h=30,
        automation_id="passwordField",
        control_type="EditControl",
        password=True,
    )
    engine = _Engine(
        ocr_result=_ocr_result(_line("Password", 100, 100, 100, 30)),
        targets=[target],
        varying=False,
    )
    host, _ = _make_host(engine)

    async def go():
        found = await host.call("desktop_find_control", {"query": "Password"}, "f1")
        assert not found["isError"], found
        cand = found["details"]["candidates"][0]
        assert cand["password"] is True and cand["secure"] is True
        assert "protected" in found["text"].lower()
        assert found["details"].get("secure_candidates", 0) >= 1

        observed = await host.call("desktop_observe", {"include_image": True}, "o1")
        assert not observed["isError"], observed
        assert "protected" in observed["text"].lower()
        assert "password" in observed["text"].lower()
        assert observed["details"]["secure_redacted"] is True
        img = Image.open(io.BytesIO(base64.b64decode(observed["images"][0]["data"]))).convert("RGB")
        # The OCR secure label rect (100,100,100,30) is painted black.
        inner = img.getpixel((140, 112))
        far = img.getpixel((10, 10))
        assert max(inner) < 30, inner
        assert min(far) > 200, far

        focused = await host.call(
            "desktop_type", {"text": "hunter2", "control_id": cand["id"]}, "t0"
        )
        assert focused["isError"]
        assert "refused" in focused["text"].lower()
        assert "hunter2" not in focused["text"]
        assert "images" not in focused

    asyncio.run(go())


# ---------------------------------------------------------------- secure refusal
def test_desktop_type_and_keys_refuse_secure_label_control_and_coords():
    engine = _Engine(
        ocr_result=_ocr_result(_line("Password", 100, 100, 100, 30)),
        varying=False,
    )
    host, executor = _make_host(engine)

    async def go():
        typed = await host.call("desktop_type", {"text": "hunter2", "target": "Password"}, "t1")
        assert typed["isError"]
        assert "refused" in typed["text"].lower() and "password" in typed["text"].lower()
        assert "hunter2" not in typed["text"]
        assert "images" not in typed
        assert engine.service.focus_calls == []
        assert executor.calls == []

        pressed = await host.call("desktop_keys", {"keys": "return", "target": "Password"}, "k1")
        assert pressed["isError"]
        assert "refused" in pressed["text"].lower() and "password" in pressed["text"].lower()
        assert executor.calls == []

        # A raw coordinate below the "Password" label targets that field.
        coord = await host.call("desktop_type", {"text": "hunter2", "x": 140, "y": 150}, "t2")
        assert coord["isError"]
        assert "refused" in coord["text"].lower()
        assert "hunter2" not in coord["text"]
        assert executor.calls == []

    asyncio.run(go())


def test_secure_coord_detection_uses_uia_password_rows_and_allows_plain_fields():
    target = uia.UiaTarget(
        text="Account",
        x=100,
        y=100,
        w=100,
        h=30,
        automation_id="pwd",
        control_type="EditControl",
        password=True,
    )
    engine = _Engine(targets=[target], varying=True)
    host, executor = _make_host(engine)

    async def go():
        denied = await host.call("desktop_type", {"text": "s3cret", "x": 150, "y": 115}, "c1")
        assert denied["isError"]
        assert "refused" in denied["text"].lower()
        assert "s3cret" not in denied["text"]
        assert executor.calls == []

        # No secure rows: an ordinary coordinate field still types normally.
        plain_engine = _Engine(targets=[], varying=True)
        plain_host, plain_executor = _make_host(plain_engine)
        ok = await plain_host.call("desktop_type", {"text": "hello", "x": 150, "y": 115}, "c2")
        assert not ok["isError"], ok
        assert [c.verb for c in plain_executor.calls] == ["type"]

    asyncio.run(go())


# ---------------------------------------------------------------- sequence guard
def _seq(*steps):
    return {"steps": [{"tool": tool, "args": args} for tool, args in steps]}


def test_sequence_halts_on_physical_user_takeover_before_next_mutating_step(_fast_and_foreground):
    monitor = SimpleNamespace(user_events=0, last_user_input=None)
    engine = _Engine(varying=True, monitor=monitor)

    def on_execute(eng, cmd):
        monitor.user_events += 1
        monitor.last_user_input = time.monotonic()

    executor = _Executor(engine, on_execute=on_execute)
    host, _ = _make_host(engine, executor=executor)

    async def go():
        res = await host.call(
            "desktop_sequence",
            _seq(("desktop_click", {"x": 10, "y": 10}), ("desktop_type", {"text": "hello"})),
            "s-takeover",
        )
        assert res["isError"]
        assert "halted: user took over" in res["text"].lower()
        assert res["details"]["halted"] is True
        assert res["details"]["halted_at_step"] == 2
        assert [c.verb for c in executor.calls] == ["click"]

    asyncio.run(go())


def test_sequence_ignores_approval_clicks_and_keeps_going():
    class _Gate:
        confirmations = True
        live = True

        def __init__(self):
            async def deny(cmd, verdict):
                return False

            self.confirm = deny

        async def assess(self, cmd, frame, task_text, **kwargs):
            return Verdict("confirm", "needs approval", None, 0.0, "test")

        async def finalize(self, cmd, verdict):
            if verdict.action == "confirm" and self.live:
                ok = await self.confirm(cmd, verdict) if self.confirm is not None else False
                verdict.action = "allow" if ok else "deny"
            return verdict

    monitor = SimpleNamespace(user_events=0, last_user_input=None)
    engine = _Engine(varying=True, monitor=monitor)

    async def confirm_sequence(plan, cmd, reason):
        # The physical click on the approval dialog is counted by the monitor.
        monitor.user_events += 1
        monitor.last_user_input = time.monotonic()
        return True

    engine._confirm_sequence = confirm_sequence
    executor = _Executor(engine)
    host, _ = _make_host(engine, executor=executor, gate=_Gate())

    async def go():
        res = await host.call(
            "desktop_sequence",
            _seq(
                ("desktop_click", {"x": 10, "y": 10}),
                ("desktop_click", {"x": 40, "y": 40}),
            ),
            "s-approval",
        )
        assert not res["isError"], res["text"]
        assert [c.verb for c in executor.calls] == ["click", "click"]
        assert monitor.user_events == 1

    asyncio.run(go())


@pytest.mark.parametrize(
    "fg_label, expected_phrase",
    [
        ({"app": "consent", "title": "User Account Control", "pid": 999}, "unexpected dialog"),
        ({"app": "explorer", "title": "Save As", "pid": 999}, "open/save dialog"),
        ({"app": "python", "title": "AirDrive", "pid": os.getpid()}, "airdrive's own window"),
    ],
)
def test_sequence_halts_on_unexpected_foreground_dialog(
    _fast_and_foreground, fg_label, expected_phrase
):
    engine = _Engine(varying=True)

    def on_execute(eng, cmd):
        _fast_and_foreground["info"] = dict(fg_label)

    executor = _Executor(engine, on_execute=on_execute)
    host, _ = _make_host(engine, executor=executor)

    async def go():
        res = await host.call(
            "desktop_sequence",
            _seq(("desktop_click", {"x": 10, "y": 10}), ("desktop_type", {"text": "hello"})),
            "s-dialog",
        )
        assert res["isError"]
        assert "halted" in res["text"].lower()
        assert expected_phrase in res["text"].lower()
        assert res["details"]["halted"] is True
        assert [c.verb for c in executor.calls] == ["click"]

    asyncio.run(go())


def test_sequence_does_not_false_halt_click_to_type_same_app(_fast_and_foreground):
    engine = _Engine(varying=True)
    executor = _Executor(engine)
    host, _ = _make_host(engine, executor=executor)

    async def go():
        res = await host.call(
            "desktop_sequence",
            _seq(
                ("desktop_click", {"x": 10, "y": 10}),
                ("desktop_type", {"text": "hello"}),
            ),
            "s-same-app",
        )
        assert not res["isError"], res["text"]
        assert [c.verb for c in executor.calls] == ["click", "type"]

    asyncio.run(go())


def test_sequence_does_not_false_halt_desktop_open_followed_by_typing(_fast_and_foreground):
    engine = _Engine(varying=True)

    def on_execute(eng, cmd):
        if cmd.verb == "open":
            _fast_and_foreground["info"] = {
                "app": "notepad",
                "title": "Untitled - Notepad",
                "pid": 555,
            }

    executor = _Executor(engine, on_execute=on_execute)
    host, _ = _make_host(engine, executor=executor)

    async def go():
        res = await host.call(
            "desktop_sequence",
            _seq(
                ("desktop_open", {"target": "notepad"}),
                ("desktop_type", {"text": "hello"}),
            ),
            "s-open",
        )
        assert not res["isError"], res["text"]
        assert [c.verb for c in executor.calls] == ["open", "type"]

    asyncio.run(go())


# ---------------------------------------------------------------- prompt / schema
def test_prompt_and_bridge_include_sequence_dialog_and_password_rule():
    harness = pi_harness.PiHarness(
        SimpleNamespace(started=True),
        engine=SimpleNamespace(_pointer_frame=lambda frame: None, _recent_tasks=[]),
        host=SimpleNamespace(),
        model="muse-ember-1.1",
        effort="low",
        mode="drive",
    )
    prompt = harness._compose_prompt("Fill the form", None)
    assert "never approve security dialogs" in prompt
    assert "password fields" in prompt
    source = BRIDGE.read_text(encoding="utf-8")
    assert "shared live screen frames" in source
    assert "never approve security dialogs" in source
    assert "password fields" in source
