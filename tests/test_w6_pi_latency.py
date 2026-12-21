"""Wave 6 Pi/tool latency regression tests.

Covers the latency-critical paths found in real session logs:
* desktop_observe / sequence screenshots skip a 2s+ full UIA walk on ordinary
  screens while still redacting secure fields and guarding coordinate input;
* desktop_find_control races OCR against UIA and caps slow UIA lookups;
* desktop_open / mutations skip redundant settle waits and wait for the
  post-action frame instead of spending an extra verify retry;
* PiHarness prewarms OCR/UIA/controller worker on the first task;
* desktop_controller starts a cold worker in parallel with shared capture.
"""
from __future__ import annotations

import asyncio
import base64
import io
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

import airdrive.pi_harness as pi_harness
import airdrive.pi_tools as pi_tools
from airdrive import ocr, uia
from airdrive.core.safety import KillSwitch
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.pi_tools import PiToolHost

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "airdrive" / "pi_runtime" / "bridge.mjs"


def _jpeg(*, box=None) -> bytes:
    img = Image.new("RGB", (320, 200), "white")
    if box is not None:
        ImageDraw.Draw(img).rectangle(box, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _frame(jpeg: bytes, seq: int = 1, meta=None) -> Frame:
    return Frame(
        jpeg,
        320,
        200,
        float(seq),
        seq,
        DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0),
        changed=True,
        meta=dict(meta or {}),
    )


def _line(text: str, x: float, y: float, w: float = 80.0, h: float = 20.0):
    return ocr.OcrLine(words=(ocr.OcrWord(text=text, x=x, y=y, w=w, h=h, last=True),))


def _ocr_result(*lines) -> ocr.OcrResult:
    return ocr.OcrResult(lines=tuple(lines), width=320, height=200)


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


class _Bridge:
    def __init__(self):
        self.records = []


class _UiaService:
    def __init__(self, *, targets=None, delay: float = 0.0):
        self.targets = list(targets or [])
        self.delay = delay
        self.calls = []
        self.invalidated = 0

    def invalidate(self):
        self.invalidated += 1

    async def candidates(self, query, **kwargs):
        self.calls.append((query, dict(kwargs)))
        if self.delay > 0:
            timeout = kwargs.get("timeout")
            try:
                await asyncio.wait_for(asyncio.Event().wait(), timeout=timeout or self.delay)
            except asyncio.TimeoutError:
                return []
        for target in self.targets:
            return [target]
        return []

    async def focus_target(self, ref, *, display, frame_w, frame_h):
        return True


class _Engine:
    def __init__(
        self,
        *,
        ocr_result=None,
        frames=None,
        targets=None,
        uia_delay: float = 0.0,
        capturer=None,
        ring=None,
    ):
        self.bridge = _Bridge()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
        self._shutdown_requested = False
        self._last_scroll = None
        self._recent_tasks = []
        self.ocr_result = ocr_result if ocr_result is not None else _ocr_result()
        self.frames = list(frames or [_frame(_jpeg(), 1)])
        self._frame_idx = 0
        self.frame_calls = 0
        self.service = _UiaService(targets=targets, delay=uia_delay)
        self.capturer = capturer
        self.ring = ring
        self.began = 0
        self.ended = 0
        self.steps = []
        self.ocr_reads = 0
        self.ensures = []
        self.foreground = {"app": "DemoApp", "title": "Demo Window", "pid": 12345}

    async def _fresh_frame(self, timeout=1.0):
        self.frame_calls += 1
        idx = min(self._frame_idx, len(self.frames) - 1)
        if self._frame_idx < len(self.frames) - 1 and self.frame_calls > 1:
            self._frame_idx += 1
            idx = self._frame_idx
        return self.frames[idx]

    def advance(self):
        self._frame_idx = min(self._frame_idx + 1, len(self.frames) - 1)

    async def _read_ocr(self, frame):
        self.ocr_reads += 1
        return self.ocr_result

    async def _ensure_ocr_service_async(self):
        self.ensures.append("ocr")
        return object()

    async def _ensure_uia_service_async(self):
        self.ensures.append("uia")
        return self.service

    def _uia_service(self):
        return self.service

    def _read_uia(self, label, frame):
        return None

    def _pointer_frame(self, frame):
        return (10, 10)

    def _step_start(self, label):
        self.steps.append(("start", label))

    def _step_end(self, ok, dur):
        self.steps.append(("end", bool(ok)))

    def _log(self, msg):
        return None

    def _set_state(self, state, detail=""):
        return None

    async def begin_controller_capture(self):
        self.began += 1
        return {"name": "shared-test-buffer", "width": 320, "height": 200}

    async def end_controller_capture(self, token=None):
        self.ended += 1


def _host(engine, *, executor=None, mode="drive", task_text="ordinary task"):
    return PiToolHost(
        engine,
        executor=executor or _Executor(engine),
        killswitch=KillSwitch(),
        gate=None,
        mode=mode,
        task_text=task_text,
    )


@pytest.fixture(autouse=True)
def _fast_foreground(monkeypatch):
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: {"app": "chrome", "title": "Snake"})
    monkeypatch.setattr(pi_tools, "point_is_own_window", lambda x, y, pid: False)
    monkeypatch.setattr(pi_tools, "VERIFY_SETTLE_S", 0.0)
    monkeypatch.setattr(pi_tools, "VERIFY_RETRY_SETTLE_S", 0.0)


# ---------------------------------------------------------------- observe / redaction
def test_observe_skips_slow_uia_secure_walk_on_ordinary_screen():
    engine = _Engine(
        ocr_result=_ocr_result(_line("Play", 100, 100, 60, 20)),
        targets=[
            uia.UiaTarget(
                text="Password",
                x=100,
                y=100,
                w=80,
                h=20,
                automation_id="pwd",
                control_type="EditControl",
                password=True,
            )
        ],
        uia_delay=5.0,
    )
    host = _host(engine, task_text="Play Snake")

    async def go():
        t0 = time.monotonic()
        res = await host.call("desktop_observe", {"include_image": False}, "o1")
        elapsed = time.monotonic() - t0
        assert not res["isError"], res
        assert elapsed < 0.5, elapsed
        # At most one short probe of the slow UIA walk; never the full 5s.
        assert len(engine.service.calls) <= 1
        assert "Play" in res["text"]
        assert res["details"]["ocr_lines"] == 1
        # Once UIA is known slow, later observes skip it entirely.
        calls = len(engine.service.calls)
        t1 = time.monotonic()
        res2 = await host.call("desktop_observe", {"include_image": False}, "o2")
        assert time.monotonic() - t1 < 0.2
        assert not res2["isError"] and len(engine.service.calls) == calls

    asyncio.run(go())


def test_observe_still_redacts_secure_context_and_ocr_password_labels():
    target = uia.UiaTarget(
        text="Account",
        x=40,
        y=30,
        w=80,
        h=30,
        automation_id="passwordField",
        control_type="EditControl",
        password=True,
    )
    engine = _Engine(ocr_result=_ocr_result(), targets=[target])
    host = _host(engine, task_text="log in to my account")

    async def go():
        res = await host.call("desktop_observe", {"include_image": True}, "o1")
        assert not res["isError"], res
        assert engine.service.calls, "secure context must scan UIA"
        assert res["details"]["secure_redacted"] is True
        img = Image.open(io.BytesIO(base64.b64decode(res["images"][0]["data"]))).convert("RGB")
        assert max(img.getpixel((70, 40))) < 30
        assert min(img.getpixel((5, 5))) > 200

    asyncio.run(go())

    # An OCR password label is redacted even without any UIA/secure context.
    plain_engine = _Engine(ocr_result=_ocr_result(_line("Password", 100, 100, 80, 20)))
    plain_host = _host(plain_engine, task_text="ordinary task")
    res = asyncio.run(plain_host.call("desktop_observe", {"include_image": True}, "o2"))
    assert res["details"]["secure_redacted"] is True
    img = Image.open(io.BytesIO(base64.b64decode(res["images"][0]["data"]))).convert("RGB")
    assert max(img.getpixel((120, 110))) < 30


def test_coordinate_typing_still_uses_full_uia_password_guard():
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
    engine = _Engine(targets=[target])
    executor = _Executor(engine)
    host = _host(engine, executor=executor, task_text="ordinary task")

    async def go():
        res = await host.call("desktop_type", {"text": "s3cret", "x": 150, "y": 115}, "t1")
        assert res["isError"] and "refused" in res["text"].lower()
        assert engine.service.calls, "coordinate input must scan UIA regardless of task text"
        assert executor.calls == []

    asyncio.run(go())


def test_sequence_final_screenshot_skips_uia_walk_on_ordinary_screen():
    engine = _Engine(
        ocr_result=_ocr_result(_line("Play", 100, 100)),
        targets=[
            uia.UiaTarget(
                text="Password",
                x=100,
                y=100,
                w=80,
                h=20,
                automation_id="pwd",
                control_type="EditControl",
                password=True,
            )
        ],
        uia_delay=5.0,
    )
    host = _host(engine, task_text="Play Snake")

    async def go():
        t0 = time.monotonic()
        res = await host.call(
            "desktop_sequence",
            {"steps": [{"tool": "desktop_wait", "args": {"ms": 0}}]},
            "s1",
        )
        elapsed = time.monotonic() - t0
        assert not res["isError"], res
        assert elapsed < 0.5, elapsed
        assert len(engine.service.calls) <= 1
        assert res.get("images")

    asyncio.run(go())


# ---------------------------------------------------------------- find_control race
def test_find_control_returns_ocr_without_waiting_for_slow_uia(monkeypatch):
    monkeypatch.setattr(pi_tools, "UIA_OCR_GRACE_S", 0.02)
    engine = _Engine(ocr_result=_ocr_result(_line("Play", 100, 100, 60, 20)), uia_delay=5.0)
    host = _host(engine)

    async def go():
        t0 = time.monotonic()
        res = await host.call("desktop_find_control", {"query": "Play"}, "f1")
        elapsed = time.monotonic() - t0
        assert not res["isError"], res
        assert elapsed < 0.3, elapsed
        assert res["details"]["candidates"]
        assert res["details"]["candidates"][0]["source"] == "ocr"
        assert res["details"]["candidates"][0]["text"] == "Play"

    asyncio.run(go())


def test_find_control_prefers_fast_uia_and_caps_slow_uia_timeout(monkeypatch):
    target = uia.UiaTarget(
        text="Play",
        x=100,
        y=100,
        w=60,
        h=20,
        automation_id="play",
        control_type="ButtonControl",
        score=100.0,
    )
    engine = _Engine(ocr_result=_ocr_result(_line("Play", 100, 100, 60, 20)), targets=[target])
    host = _host(engine)

    async def go():
        res = await host.call("desktop_find_control", {"query": "Play"}, "f1")
        assert not res["isError"], res
        assert res["details"]["candidates"][0]["source"] == "uia"

    asyncio.run(go())

    assert pi_tools.UIA_CANDIDATE_TIMEOUT_S <= 1.5
    monkeypatch.setattr(pi_tools, "UIA_CANDIDATE_TIMEOUT_S", 0.05)
    slow_engine = _Engine(ocr_result=_ocr_result(), uia_delay=5.0)
    slow_host = _host(slow_engine)

    async def slow():
        t0 = time.monotonic()
        res = await slow_host.call("desktop_find_control", {"query": "Play"}, "f2")
        elapsed = time.monotonic() - t0
        assert not res["isError"], res
        assert elapsed < 0.35, elapsed
        assert "No matching controls" in res["text"]

    asyncio.run(slow())


# ---------------------------------------------------------------- open / mutation waits
def test_desktop_open_matched_skips_verification_settle(monkeypatch):
    monkeypatch.setattr(pi_tools, "VERIFY_SETTLE_S", 0.4)
    monkeypatch.setattr(pi_tools, "VERIFY_RETRY_SETTLE_S", 0.4)
    engine = _Engine()
    engine.foreground = {"app": "explorer", "title": "Home"}

    def on_open(eng, cmd):
        eng.foreground = {"app": "notepad", "title": "Untitled - Notepad"}

    monkeypatch.setattr(
        pi_tools, "foreground_window_info", lambda: dict(engine.foreground)
    )
    sleeps = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay, *args, **kwargs):
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(pi_tools.asyncio, "sleep", fake_sleep)
    host = _host(engine, executor=_Executor(engine, on_execute=on_open))

    async def go():
        t0 = time.monotonic()
        res = await host.call("desktop_open", {"target": "notepad"}, "o1")
        elapsed = time.monotonic() - t0
        assert not res["isError"], res
        assert elapsed < 0.3, elapsed
        assert res["details"]["matched_target"] is True
        assert 0.4 not in sleeps
        assert res["details"]["verification"]["status"] == "verified"
        assert res.get("images")

    asyncio.run(go())


def test_mutation_waits_for_newer_ring_frame_instead_of_retry_settle(monkeypatch):
    monkeypatch.setattr(pi_tools, "VERIFY_SETTLE_S", 0.0)
    monkeypatch.setattr(pi_tools, "VERIFY_RETRY_SETTLE_S", 5.0)
    monkeypatch.setattr(pi_tools, "POST_ACTION_FRAME_POLL_S", 0.001)
    old = _frame(_jpeg(), 1)
    new = _frame(_jpeg(box=(20, 20, 160, 120)), 2)
    engine = _Engine(frames=[old], ring=object())
    # Simulate capture lag: the first post-action reads still return the
    # pre-action frame; a newer ring frame arrives during the brief wait.
    seq = {"calls": 0}

    async def frame_source(timeout=1.0):
        seq["calls"] += 1
        if seq["calls"] <= 3:
            return old
        return new

    engine._fresh_frame = frame_source
    sleeps = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay, *args, **kwargs):
        sleeps.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(pi_tools.asyncio, "sleep", fake_sleep)
    host = _host(engine, executor=_Executor(engine))

    async def go():
        res = await host.call("desktop_click", {"x": 10, "y": 10}, "c1")
        assert not res["isError"], res
        assert res["details"]["verification"]["status"] == "verified"
        assert base64.b64decode(res["images"][0]["data"]) == new.jpeg
        assert 5.0 not in sleeps

    asyncio.run(go())


# ---------------------------------------------------------------- prewarm
class _PrewarmHost:
    def __init__(self, engine):
        self.engine = engine
        self.live = True
        self.tool_calls = 0
        self.last_summary = ""
        self.prewarmed = 0
        self.probed = 0
        self.steer_signal = None
        self.limit_check = None

    async def call(self, name, args, tool_call_id=""):
        return {"text": "ok", "details": {}, "isError": False}

    async def _prewarm_uia_probe(self, frame=None):
        self.probed += 1

    async def _prewarm_controller_worker(self):
        self.prewarmed += 1
        return True

    async def close_browser(self):
        return None


class _PrewarmService:
    started = True

    def __init__(self):
        self.prompt_text = ""

    async def start_prompt(self, *, text, images, model, effort, event_callback, tool_handler):
        self.prompt_text = text
        await asyncio.sleep(0.05)
        fut = asyncio.get_running_loop().create_future()
        fut.set_result({"ok": True, "text": "Done."})
        return fut

    async def abort(self, timeout=4.0):
        return None

    def set_handlers(self, **kwargs):
        return None


def test_pi_harness_prewarms_ocr_uia_and_controller_worker_on_first_task():
    engine = _Engine(capturer=object(), ring=object())
    engine.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
    host = _PrewarmHost(engine)
    service = _PrewarmService()
    harness = pi_harness.PiHarness(
        service,
        engine=engine,
        host=host,
        model="muse-ember-1.1",
        effort="low",
        mode="drive",
        max_seconds=5.0,
    )

    res = asyncio.run(harness.run("Play Snake"))

    assert res.status == "done"
    assert "ocr" in engine.ensures and "uia" in engine.ensures
    assert engine.ocr_reads >= 1
    assert host.probed == 1
    assert host.prewarmed == 1


# ---------------------------------------------------------------- controller setup
def test_controller_prewarm_helper_reuses_worker_key(monkeypatch):
    engine = _Engine(capturer=object())
    host = _host(engine)
    calls = []

    async def fake_run(code, config, *, timeout_s=None, progress_cb=None, cancel_event=None):
        calls.append((code, dict(config)))
        return {"ok": True, "status": "done", "result": "warm"}

    monkeypatch.setattr(pi_tools.script_runner, "run_controller_subprocess", fake_run)

    async def go():
        assert await host._prewarm_controller_worker() is True
        assert await host._prewarm_controller_worker() is True
        assert len(calls) == 1
        code, config = calls[0]
        assert "def run(api)" in code
        assert config["worker_key"] == f"airdrive-{__import__('os').getpid()}-{id(engine)}"

    asyncio.run(go())


def test_desktop_controller_prewarms_worker_before_user_run_and_fresh_screenshot(monkeypatch):
    old = _frame(_jpeg(), 1)
    new = _frame(_jpeg(box=(30, 30, 120, 100)), 2)
    engine = _Engine(frames=[old, new], capturer=object())
    engine.begin_controller_capture = lambda: asyncio.sleep(0, result={"name": "shared", "width": 320, "height": 200})

    async def end_capture(token=None):
        engine.ended += 1

    engine.end_controller_capture = end_capture
    host = _host(engine, task_text="play a game")
    calls = []

    async def fake_run(code, config, *, timeout_s=None, progress_cb=None, cancel_event=None):
        calls.append((code, dict(config)))
        if "warm" in code:
            return {"ok": True, "status": "done", "result": "warm", "counts": {}, "stats": {}}
        return {
            "ok": True,
            "status": "done",
            "result": "played",
            "error": "",
            "logs": [],
            "counts": {"frames": 1, "keys": 1, "mouse": 0, "typed_chars": 0, "scrolls": 0},
            "stats": {"fps": 10, "grab_ms_p50": 1, "grab_ms_p95": 2, "backend": "shared"},
            "input_events": [],
            "state_keys": [],
            "stdout": "",
            "stderr": "",
            "exit_code": 0,
            "duration_ms": 50.0,
            "timed_out": False,
        }

    monkeypatch.setattr(pi_tools.script_runner, "run_controller_subprocess", fake_run)

    async def go():
        res = await host.call(
            "desktop_controller",
            {"code": "def run(api):\n    api.press('right')\n", "seconds": 5},
            "c1",
        )
        assert not res["isError"], res
        assert res["details"]["ok"] is True
        assert host._controller_worker_warmed is True
        assert len(calls) == 2
        assert "warm" in calls[0][0]
        assert "api.press('right')" in calls[1][0]
        assert calls[0][1]["worker_key"] == calls[1][1]["worker_key"]
        # Final screenshot must be the new post-controller frame, not stale.
        assert base64.b64decode(res["images"][0]["data"]) == new.jpeg

    asyncio.run(go())


# ---------------------------------------------------------------- prompt / bridge
def test_prompt_and_bridge_include_batching_and_wait_guidance():
    harness = pi_harness.PiHarness(
        SimpleNamespace(started=True),
        engine=SimpleNamespace(_pointer_frame=lambda frame: None, _recent_tasks=[]),
        host=SimpleNamespace(),
        model="muse-ember-1.1",
        effort="low",
        mode="drive",
        max_seconds=90.0,
    )
    prompt = harness._compose_prompt("Play Snake", None)
    assert len(prompt.split()) < 900
    assert "standalone desktop_wait turn" in prompt
    assert "desktop_open returns a fresh screenshot" in prompt
    assert "Include the start/Play click and any wait inside ONE controller run" in prompt
    assert "Handle any start/play/continue/game-over/menu prompt" in prompt
    assert "desktop_find_control/control_id" in prompt
    assert "only when the target is unambiguous" in prompt
    assert "Verify the result after navigation, sending, deleting, payments, or dismissing dialogs" in prompt
    assert "never approve security dialogs" in prompt
    assert "password fields" in prompt

    source = BRIDGE.read_text(encoding="utf-8")
    assert "fold waits into desktop_sequence" in source
    assert "skip observe unless you need OCR/state details" in source
    assert "Include the start/Play click, wait and play loop in ONE run" in source
    assert "inspect it instead of calling desktop_observe" in source
    assert "desktop_controller" in source and "desktop_sequence" in source
    assert "re-observe when a ref is stale" in source
    assert "confirmed once" in source
    assert "auto-stopped as stalled" in source and "10-15s run" in source


def test_bridge_syntax_checks_with_node():
    node = pi_harness.pi_node_path()
    if not node:
        pytest.skip("Node.js not installed")
    import subprocess

    proc = subprocess.run([node, "--check", str(BRIDGE)], capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, (proc.stderr or proc.stdout).strip()
