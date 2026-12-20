"""Wave 2 post-review regressions: verification baselines, checkpoints, undo,
routing, sequence recovery and benchmark budgets."""
from __future__ import annotations

import asyncio
import io
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

import airdrive.pi_tools as pi_tools
from airdrive import benchmarks
from airdrive.core.safety import KillSwitch
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.engine import AirDriveEngine
from airdrive.model_routing import FAST_MODEL, route_for_task
from airdrive.verification import verify_action, verify_expectations


class _Signal:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def emit(self, *args) -> None:
        self.calls.append(args)


class _Bridge:
    def __init__(self) -> None:
        for name in (
            "transcript", "log", "level", "task_changed", "state_changed",
            "steps_changed", "elapsed", "error", "say_text", "numbers",
            "pointer", "draw_cmd", "agent_action", "agent_drag", "answer_text",
            "clipboard_image", "confirm_request", "confirm_closed",
            "stt_model_changed", "paused_changed", "history_changed",
        ):
            setattr(self, name, _Signal())


def _engine(tmp_path, *, mode: str = "drive") -> AirDriveEngine:
    engine = AirDriveEngine(_Bridge(), mode=mode)
    engine._shutdown_requested = False
    engine._boot_done = True
    engine._bootstrap_ok = True
    engine.cfg = SimpleNamespace(
        data_dir=str(tmp_path),
        adaptive_routing=True,
        heartbeat_s=2.0,
        fps=6.0,
        risk_threshold=0.6,
        risk_timeout_s=1.0,
        risk_check="local",
        confirmations=False,
        risk_fast_path=False,
        max_seconds=10.0,
    )
    return engine


def _jpeg(*, box=None) -> bytes:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (320, 200), "white")
    if box is not None:
        ImageDraw.Draw(img).rectangle(box, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _frame(jpeg: bytes, seq: int = 1) -> Frame:
    return Frame(jpeg, 320, 200, float(seq), seq)


# --------------------------------------------------------------- verification
def test_type_ocr_must_be_new_and_absent_text_needs_readable_ocr():
    blank = _jpeg()
    same = verify_action(
        "desktop_type",
        {"text": "Settings"},
        _frame(blank, 1),
        _frame(blank, 2),
        {},
        {},
        extra={"pre_ocr_text": "Settings menu", "post_ocr_text": "Settings menu"},
    )
    assert same["status"] == "unverified"

    appeared = verify_action(
        "desktop_type",
        {"text": "Settings"},
        _frame(blank, 1),
        _frame(blank, 2),
        {},
        {},
        extra={"pre_ocr_text": "Menu", "post_ocr_text": "Menu Settings"},
    )
    assert appeared["status"] == "verified" and appeared["method"] == "ocr"

    empty = verify_expectations(expect_absent_text="Error", ocr_lines=[], ocr_text="")
    assert empty["verified"] is False
    assert "expect_absent_text" in empty["missing"]
    readable = verify_expectations(expect_absent_text="Error", ocr_text="All good")
    assert readable["verified"] is True


# --------------------------------------------------------------- Pi sequence
class _VerifyBridge:
    def __init__(self) -> None:
        for name in ("say_text", "draw_cmd", "pointer", "agent_action", "agent_drag",
                     "steps_changed", "answer_text", "clipboard_image", "level"):
            setattr(self, name, _Signal())


class _VerifyEngine:
    def __init__(self, frames):
        self.bridge = _VerifyBridge()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
        self._shutdown_requested = False
        self._last_scroll = None
        self.frames = list(frames)
        self._idx = 0
        self.frame_calls = 0
        self.record_calls = []
        self.pause_calls = 0

    async def _fresh_frame(self, timeout=1.0):
        self.frame_calls += 1
        return self.frames[min(self._idx, len(self.frames) - 1)]

    async def _read_ocr(self, frame):
        return pi_tools.ocr.OcrResult(width=320, height=200)

    def _pointer_frame(self, frame):
        return (10, 10)

    def _step_start(self, label):
        return None

    def _step_end(self, ok, dur):
        return None

    async def _wait_if_paused(self):
        self.pause_calls += 1

    async def _record_action(self, tool, args, details, verification):
        self.record_calls.append((tool, args, details, verification))


class _FakeExecutor:
    def __init__(self) -> None:
        self.calls = []

    async def execute(self, cmd, frame):
        self.calls.append(cmd)
        return SimpleNamespace(error=None)


def test_live_sequence_stops_after_unverified_mutating_step(monkeypatch):
    blank = _jpeg()
    engine = _VerifyEngine([_frame(blank, 1), _frame(blank, 2)])
    monkeypatch.setattr(pi_tools, "VERIFY_SETTLE_S", 0.0)
    monkeypatch.setattr(pi_tools, "VERIFY_RETRY_SETTLE_S", 0.0)
    monkeypatch.setattr(
        pi_tools, "foreground_window_info", lambda: {"app": "DemoApp", "title": "Demo"}
    )
    host = pi_tools.PiToolHost(
        engine,
        executor=_FakeExecutor(),
        killswitch=KillSwitch(),
        gate=None,
        mode="drive",
        task_text="sequence test",
    )

    async def go():
        res = await host.call(
            "desktop_sequence",
            {
                "steps": [
                    {"tool": "desktop_click", "args": {"x": 10, "y": 10}},
                    {"tool": "desktop_wait", "args": {"ms": 1}},
                ]
            },
            "seq1",
        )
        steps = res["details"]["steps"]
        assert res["isError"] is True
        assert res["details"]["ok"] is False
        assert res["details"]["stopped"] is True
        assert len(steps) == 1 and steps[0]["unverified"] is True
        assert steps[0]["ok"] is False
        assert steps[0]["verification"]["status"] == "unverified"
        assert "outcome unverified" in res["text"]

    asyncio.run(go())


# --------------------------------------------------------------- checkpoints
def test_checkpoint_never_persists_typed_text_and_preserves_prior_steps(tmp_path):
    engine = _engine(tmp_path)
    engine._begin_checkpoint("open settings")
    engine._steps = [
        {"label": 'Type "hunter2secret"', "done": True, "icon": "✓"},
        {"label": "Click Save", "done": True, "icon": "✓"},
    ]
    engine._checkpoint_touch(last_action='Type "hunter2secret"')
    cp = engine.get_latest_checkpoint()
    assert [step["label"] for step in cp["steps"]] == ["Type text", "Click Save"]
    assert cp["last_action"] == "Type text"
    assert "hunter2secret" not in (tmp_path / "checkpoints.json").read_text(encoding="utf-8")

    prior = engine._checkpoint_store().save({
        "task": "deploy",
        "mode": "drive",
        "status": "paused",
        "steps": [{"label": "Open Downloads", "done": True}],
    })
    # Legacy/directly seeded prior steps may still contain typed text; merging
    # them must scrub labels too, not just new steps.
    engine._checkpoint_prior_steps = [
        {"label": 'Type "prior-secret"', "done": True},
        *prior["steps"],
    ]
    engine._begin_checkpoint("continuation prompt", {
        "id": prior["id"], "task": "deploy", "steps": prior["steps"],
    })
    engine._steps = [{"label": "Download file", "done": True, "icon": "✓"}]
    engine._checkpoint_touch()
    latest = engine.get_latest_checkpoint()
    assert latest["task"] == "deploy"
    assert [step["label"] for step in latest["steps"]] == [
        "Type text", "Open Downloads", "Download file",
    ]
    assert "prior-secret" not in (tmp_path / "checkpoints.json").read_text(encoding="utf-8")


def test_resume_preserves_steps_restores_mode_and_records_epoch_history(tmp_path):
    engine = _engine(tmp_path, mode="drive")
    cp = engine._checkpoint_store().save({
        "task": "send report",
        "mode": "dry-run",
        "status": "stopped",
        "steps": [{"label": "Open mail", "done": True}],
    })
    submitted = []
    engine._submit_text = lambda text: submitted.append(text)
    assert asyncio.run(engine._resume_checkpoint_async()) is True
    assert engine.mode == "dry-run"
    assert engine._resume_prev_mode == "drive"
    assert submitted and "Open mail" in submitted[0]
    assert engine._adopt_checkpoint["id"] == cp["id"]
    assert engine._adopt_checkpoint["steps"] == [{"label": "Open mail", "done": True}]

    # Finishing the resumed leg restores the user's selected mode and records a
    # real epoch started_at plus the original task text (not the continuation text).
    engine._task_text = "send report"
    engine._task_started = time.monotonic() - 2.0
    engine._finish_task("continuation prompt", "done", "Sent", engine._task_started)
    assert engine.mode == "drive"
    assert engine._resume_prev_mode is None
    row = engine.get_history()[0]
    assert row["task"] == "send report"
    assert row["started_at"] > 1_700_000_000
    assert abs(row["started_at"] - (time.time() - row["duration"])) < 3.0


def test_partial_final_correction_updates_task_checkpoint_and_context(tmp_path):
    engine = _engine(tmp_path)
    engine._begin_checkpoint("open paint")
    engine._partial_started = ("open paint", time.monotonic())
    engine._queue_pending_input("open payments")
    text, from_partial, changed = engine._consume_partial_pending("open paint", True)
    assert changed and text == "open payments" and from_partial is False
    assert engine._task_text == "open payments"
    assert engine.get_latest_checkpoint()["task"] == "open payments"
    engine._task_active = True
    engine._set_authoritative_task_text("open pay bills")
    assert engine.get_latest_checkpoint()["task"] == "open pay bills"


# --------------------------------------------------------------- routing/undo
def test_destructive_verbs_stay_primary_and_scroll_anchor_rect_center_parsed(tmp_path):
    base = dict(base_model="muse-ember-1.1", base_effort="high")
    for prompt in ("delete the downloads folder", "send the email now", "empty the trash"):
        decision = route_for_task(prompt, **base)
        assert decision.tier == "primary", prompt
    assert route_for_task("open downloads", **base).model == FAST_MODEL

    engine = _engine(tmp_path)
    engine._record_action(
        "desktop_scroll",
        {"direction": "down", "target": "page"},
        {"live": True, "dx": 0, "dy": 120, "anchor": {"center": [300, 400], "rect": [250, 350, 100, 100]}},
    )
    entry = engine._undo_journal().last()
    assert entry is not None
    assert entry.payload["x"] == 300 and entry.payload["y"] == 400

    engine._undo_journal().clear()
    engine._record_action(
        "desktop_scroll",
        {"direction": "down"},
        {"live": True, "dx": 0, "dy": 120, "anchor": {"rect": [10, 20, 100, 40]}},
    )
    entry = engine._undo_journal().last()
    assert entry is not None
    assert entry.payload["x"] == 60 and entry.payload["y"] == 40


# --------------------------------------------------------------- benchmark
def test_benchmark_enforces_latency_budget_and_handles_empty_selection(monkeypatch):
    real = benchmarks._HANDLERS["fastpath"]
    monkeypatch.setitem(
        benchmarks._HANDLERS,
        "fastpath",
        lambda case, spec: (time.sleep(0.01) or real(case, spec)),
    )
    case = replace(benchmarks.get_case("browser-open-url"), budget_s=0.001)
    result = benchmarks._run_case(case)
    assert result["passed"] is False
    assert "exceeded budget" in (result["error"] or "")
    assert result["within_budget"] is False

    empty = benchmarks.run_suite(case_ids=[])
    assert empty["summary"]["total"] == 0
    assert empty["cases"] == []


def test_explicit_adaptive_routing_setting_is_authoritative():
    explicit = AirDriveEngine(_Bridge(), adaptive_routing=False)
    assert explicit.adaptive_routing is False
    assert explicit._adaptive_routing_override is True
    deferred = AirDriveEngine(_Bridge())
    assert deferred._adaptive_routing_override is False


def test_benchmark_report_write_is_atomic(tmp_path):
    target = tmp_path / "report.json"
    target.write_text("previous-report", encoding="utf-8")
    result = benchmarks.run_suite(case_ids=["browser-open-url"], out_path=target)
    assert result["report_format"] == "json"
    assert '"suite": "wave2-offline-desktop"' in target.read_text(encoding="utf-8")
    assert not list(tmp_path.glob("*.tmp"))
