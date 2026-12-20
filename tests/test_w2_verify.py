"""Wave 2 verification/recovery tests: frame diff, action verification,
desktop_verify expectations, and PiToolHost integration hooks."""
from __future__ import annotations

import asyncio
import copy
import io
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

import airdrive.pi_tools as pi_tools
from airdrive import ocr
from airdrive.core.safety import KillSwitch
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.verification import compare_frames, verify_action, verify_expectations

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "airdrive" / "pi_runtime" / "bridge.mjs"


def _jpeg(*, box=None, quality=90):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (320, 200), "white")
    if box is not None:
        ImageDraw.Draw(img).rectangle(box, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _frame(jpeg: bytes = b"", seq: int = 1) -> Frame:
    return Frame(jpeg, 320, 200, float(seq), seq)


def _ocr_result(*texts: str) -> ocr.OcrResult:
    return ocr.OcrResult(
        lines=tuple(
            ocr.OcrLine(words=(ocr.OcrWord(text=text, x=10, y=10 + i * 20, w=120, h=16, last=True),))
            for i, text in enumerate(texts)
        ),
        width=320,
        height=200,
    )


@pytest.fixture(autouse=True)
def _fast_settle(monkeypatch):
    monkeypatch.setattr(pi_tools, "VERIFY_SETTLE_S", 0.0)
    monkeypatch.setattr(pi_tools, "VERIFY_RETRY_SETTLE_S", 0.0)


# ---------------------------------------------------------------- pure frame/action
def test_compare_frames_change_no_change_and_hash_fallback():
    blank = _jpeg()
    blank2 = _jpeg(quality=80)
    changed = _jpeg(box=(30, 30, 170, 120))

    same = compare_frames(_frame(blank, 1), _frame(blank, 2))
    assert same["method"] == "pixels"
    assert same["changed"] is False and same["diff"] == 0.0

    reencoded = compare_frames(_frame(blank, 1), _frame(blank2, 2))
    assert reencoded["changed"] is False, reencoded

    diff = compare_frames(_frame(blank, 1), _frame(changed, 2))
    assert diff["method"] == "pixels"
    assert diff["changed"] is True and diff["diff"] > 0.0

    # Empty/undecodable frames never raise and fall back cleanly.
    assert compare_frames(_frame(b""), _frame(b""))["method"] == "unavailable"
    hashed = compare_frames(_frame(b"before"), _frame(b"after"))
    assert hashed["method"] == "hash" and hashed["changed"] is True and hashed["diff"] > 0.0
    same_hash = compare_frames(_frame(b"same"), _frame(b"same"))
    assert same_hash["method"] == "hash" and same_hash["changed"] is False


def test_verify_action_dry_run_and_never_raises():
    blank = _jpeg()
    changed = _jpeg(box=(10, 10, 90, 80))
    res = verify_action(
        "desktop_click", {"x": 1, "y": 2}, _frame(blank), _frame(changed), {}, {}, dry_run=True
    )
    assert res["status"] == "unverified"
    assert res["method"] == "dry-run"
    assert res["changed"] is False and res["diff"] == 0.0
    assert "desktop_verify" in res["hint"]

    # Garbage inputs and invalid frame bytes must not throw.
    for bad_frame in (None, object(), _frame(b""), _frame(b"not-jpeg")):
        out = verify_action("desktop_click", None, bad_frame, bad_frame, None, None)
        assert out["status"] in ("verified", "unverified")
        assert out["method"] in ("pixels", "ocr", "foreground", "dry-run", "unavailable")


def test_verify_action_no_visible_change_hints_and_never_logs_typed_text(caplog):
    blank = _jpeg()
    typed = "TopSecret-Value-42"
    res = verify_action(
        "desktop_type",
        {"text": typed},
        _frame(blank),
        _frame(blank),
        {"app": "Demo", "title": "Demo"},
        {"app": "Demo", "title": "Demo"},
        extra={"pre_ocr_text": "Name:", "post_ocr_text": "Name:"},
    )
    assert res["status"] == "unverified"
    assert res["changed"] is False
    assert "desktop_verify" in res["hint"] and "desktop_observe" in res["hint"]
    assert typed not in res["hint"]
    assert typed not in caplog.text


def test_verify_action_type_ocr_match_and_frame_fallback():
    blank = _jpeg()
    changed = _jpeg(box=(20, 20, 200, 120))

    matched = verify_action(
        "desktop_type",
        {"text": "hello world"},
        _frame(blank),
        _frame(blank),
        {},
        {},
        extra={"post_ocr_text": "Input shows Hello World!"},
    )
    assert matched["status"] == "verified" and matched["method"] == "ocr"

    mismatch = verify_action(
        "desktop_type",
        {"text": "not present"},
        _frame(blank),
        _frame(blank),
        {},
        {},
        extra={"post_ocr_text": "something else"},
    )
    assert mismatch["status"] == "unverified"

    frame_fallback = verify_action(
        "desktop_type", {"text": "not present"}, _frame(blank), _frame(changed), {}, {}
    )
    assert frame_fallback["status"] == "verified"
    assert frame_fallback["method"] == "pixels" and frame_fallback["changed"] is True


def test_verify_action_open_foreground_change_and_title_change():
    blank = _jpeg()
    app_change = verify_action(
        "desktop_open",
        {"target": "notepad"},
        _frame(blank),
        _frame(blank),
        {"app": "explorer", "title": "Home"},
        {"app": "notepad", "title": "Untitled - Notepad"},
    )
    assert app_change["status"] == "verified"
    assert app_change["method"] == "foreground"
    assert "foreground" in app_change["hint"].lower()

    title_change = verify_action(
        "desktop_open",
        {"target": "downloads"},
        _frame(blank),
        _frame(blank),
        {"app": "explorer", "title": "Home"},
        {"app": "explorer", "title": "Downloads"},
    )
    assert title_change["status"] == "verified" and title_change["method"] == "foreground"

    unchanged = verify_action(
        "desktop_open",
        {"target": "notepad"},
        _frame(blank),
        _frame(blank),
        {"app": "explorer", "title": "Home"},
        {"app": "explorer", "title": "Home"},
    )
    assert unchanged["status"] == "unverified"

    changed = _jpeg(box=(40, 40, 180, 140))
    frame_only = verify_action(
        "desktop_open",
        {"target": "notepad"},
        _frame(blank),
        _frame(changed),
        {"app": "explorer", "title": "Home"},
        {"app": "explorer", "title": "Home"},
    )
    assert frame_only["status"] == "verified" and frame_only["method"] == "pixels"


def test_verify_action_hover_tooltip_or_frame():
    blank = _jpeg()
    changed = _jpeg(box=(20, 20, 120, 90))

    tooltip = verify_action(
        "desktop_hover",
        {"x": 100, "y": 100},
        _frame(blank),
        _frame(blank),
        {},
        {},
        extra={"tooltip": "Save changes (Ctrl+S)"},
    )
    assert tooltip["status"] == "verified" and tooltip["method"] == "ocr"

    new_ocr = verify_action(
        "desktop_hover",
        {"x": 100, "y": 100},
        _frame(blank),
        _frame(blank),
        {},
        {},
        extra={"pre_ocr_lines": ["Background"], "post_ocr_lines": ["Background", "Tooltip text"]},
    )
    assert new_ocr["status"] == "verified" and new_ocr["method"] == "ocr"

    no_tip = verify_action(
        "desktop_hover",
        {"x": 100, "y": 100},
        _frame(blank),
        _frame(blank),
        {},
        {},
        extra={"tooltip": ""},
    )
    assert no_tip["status"] == "unverified"

    frame_changed = verify_action(
        "desktop_hover", {"x": 100, "y": 100}, _frame(blank), _frame(changed), {}, {}
    )
    assert frame_changed["status"] == "verified" and frame_changed["method"] == "pixels"


def test_verify_action_click_drag_scroll_keys_require_frame_change():
    blank = _jpeg()
    changed = _jpeg(box=(50, 50, 150, 130))
    for tool in ("desktop_click", "desktop_drag", "desktop_scroll", "desktop_keys"):
        unchanged = verify_action(tool, {}, _frame(blank), _frame(blank), {}, {})
        assert unchanged["status"] == "unverified"
        assert "no visible change" in unchanged["hint"]
        verified = verify_action(tool, {}, _frame(blank), _frame(changed), {}, {})
        assert verified["status"] == "verified" and verified["method"] == "pixels"


# ---------------------------------------------------------------- expectations
def test_verify_expectations_all_match_partial_and_mismatch():
    lines = [_ocr_result("Document saved", "Ready").lines[0], _ocr_result("OK").lines[0]]
    all_match = verify_expectations(
        expect_text="document SAVED",
        expect_absent_text="error",
        expect_app="note",
        expect_title="notes.txt",
        ocr_lines=lines,
        active_app="Notepad",
        window_title="notes.txt - Notepad",
    )
    assert all_match["verified"] is True and all_match["status"] == "verified"
    assert all_match["matches"] == ["expect_text", "expect_absent_text", "expect_app", "expect_title"]
    assert all_match["missing"] == []
    assert all_match["active_app"] == "Notepad"
    assert all_match["window_title"] == "notes.txt - Notepad"
    assert all_match["ocr_count"] == 2

    partial = verify_expectations(
        expect_text="saved",
        expect_absent_text="saved",
        expect_app="chrome",
        expect_title="other",
        ocr_text="Document saved",
        active_app="Notepad",
        window_title="notes.txt - Notepad",
    )
    assert partial["verified"] is False and partial["status"] == "failed"
    assert partial["matches"] == ["expect_text"]
    assert partial["missing"] == ["expect_absent_text", "expect_app", "expect_title"]
    assert partial["ocr_count"] == 1

    miss = verify_expectations(
        expect_text="missing",
        expect_app="note",
        ocr_lines=lines,
        active_app="Notepad",
    )
    assert miss["status"] == "failed" and "expect_text" in miss["missing"]
    assert miss["matches"] == ["expect_app"]

    no_expect = verify_expectations(ocr_text="anything")
    assert no_expect["verified"] is False and no_expect["status"] == "failed"

    # Mapping form and garbage inputs do not raise.
    mapped = verify_expectations(
        {"expect_text": "ok", "expect_app": "note"},
        ocr_text="OK",
        active_app="Notepad",
    )
    assert mapped["verified"] is True
    bad = verify_expectations(expect_text=None, ocr_lines=object(), active_app=object())
    assert bad["status"] in ("verified", "failed")


# ---------------------------------------------------------------- tool integration fakes
class _FakeSignal:
    def __init__(self, name, records):
        self.name = name
        self.records = records

    def emit(self, *args):
        self.records.append((self.name, args))


class _FakeBridge:
    def __init__(self):
        self.records = []
        for name in ("draw_cmd", "pointer", "agent_action", "answer_text"):
            setattr(self, name, _FakeSignal(name, self.records))


class _FakeExecutor:
    def __init__(self, engine=None, *, on_execute=None):
        self.engine = engine
        self.on_execute = on_execute
        self.calls = []

    async def execute(self, cmd, frame):
        self.calls.append((cmd, frame))
        if self.on_execute is not None:
            self.on_execute(self.engine, cmd)
        elif self.engine is not None and cmd.verb != "wait":
            self.engine.advance()
        return SimpleNamespace(error=None)


class _VerifyEngine:
    def __init__(self, *, frames=None, ocr_results=None, fg=None):
        self.bridge = _FakeBridge()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
        self._shutdown_requested = False
        self._last_scroll = None
        self.frames = list(frames or [_frame(_jpeg())])
        self._frame_idx = 0
        self.frame_calls = 0
        self.ocr_results = deque(ocr_results or [])
        self.fg = dict(fg or {"app": "DemoApp", "title": "Demo Window"})
        self.pause_calls = 0
        self.record_calls = []
        self.record_error = None

    async def _fresh_frame(self, timeout=1.0):
        self.frame_calls += 1
        return self.frames[min(self._frame_idx, len(self.frames) - 1)]

    def advance(self):
        self._frame_idx = min(self._frame_idx + 1, len(self.frames) - 1)

    async def _read_ocr(self, frame):
        if self.ocr_results:
            return self.ocr_results.popleft()
        return ocr.OcrResult(width=320, height=200)

    def _pointer_frame(self, frame):
        return (10, 10)

    def _step_start(self, label):
        return None

    def _step_end(self, ok, dur):
        return None

    async def _wait_if_paused(self):
        self.pause_calls += 1

    async def _record_action(self, tool, args, details, verification):
        if self.record_error is not None:
            raise self.record_error
        self.record_calls.append(
            {
                "tool": tool,
                "args": copy.deepcopy(args),
                "details": copy.deepcopy(details),
                "verification": copy.deepcopy(verification),
            }
        )


def _host(engine, *, mode="drive", executor=None):
    ks = KillSwitch()
    executor = executor or _FakeExecutor(engine)
    host = pi_tools.PiToolHost(
        engine,
        executor=executor,
        killswitch=ks,
        gate=None,
        mode=mode,
        task_text="verify test",
    )
    return host, executor


def test_tool_click_attaches_verification_and_records_action(monkeypatch):
    blank, changed = _jpeg(), _jpeg(box=(30, 30, 200, 140))
    engine = _VerifyEngine(frames=[_frame(blank, 1), _frame(changed, 2)])
    executor = _FakeExecutor(engine)
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: dict(engine.fg))
    host, _ = _host(engine, executor=executor)

    async def go():
        res = await host.call("desktop_click", {"x": 10, "y": 10}, "c1")
        assert not res["isError"], res
        verification = res["details"]["verification"]
        assert verification["status"] == "verified"
        assert verification["method"] == "pixels"
        assert verification["changed"] is True and verification["diff"] > 0.0
        assert "Verification:" not in res["text"]
        assert engine.pause_calls >= 2
        assert len(engine.record_calls) == 1
        rec = engine.record_calls[0]
        assert rec["tool"] == "desktop_click"
        assert rec["args"] == {"x": 10, "y": 10}
        assert rec["details"]["verification"] == verification
        assert rec["verification"] == verification

    asyncio.run(go())


def test_tool_unchanged_appends_suffix_and_record_error_is_ignored(monkeypatch):
    blank = _jpeg()
    same = _frame(blank, 1)
    engine = _VerifyEngine(frames=[same, _frame(blank, 2)])
    engine.record_error = RuntimeError("record hook failed")
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: dict(engine.fg))
    host, _ = _host(engine)

    async def go():
        res = await host.call("desktop_click", {"x": 10, "y": 10}, "c1")
        assert not res["isError"], res
        verification = res["details"]["verification"]
        assert verification["status"] == "unverified"
        assert verification["method"] == "pixels"
        assert verification["changed"] is False
        assert "Verification:" in res["text"]
        assert "no visible change" in res["text"]
        assert "desktop_verify" in res["text"] and "desktop_observe" in res["text"]

    asyncio.run(go())


def test_tool_type_verifies_via_post_ocr(monkeypatch):
    blank = _jpeg()
    same = _frame(blank, 1)
    engine = _VerifyEngine(
        frames=[same, _frame(blank, 2)],
        ocr_results=[
            _ocr_result("Name:"),
            _ocr_result("Name: hello world"),
        ],
    )
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: dict(engine.fg))
    host, _ = _host(engine)

    async def go():
        res = await host.call("desktop_type", {"text": "hello world"}, "t1")
        assert not res["isError"], res
        verification = res["details"]["verification"]
        assert verification["status"] == "verified"
        assert verification["method"] == "ocr"
        assert "Verification:" not in res["text"]

    asyncio.run(go())


def test_tool_open_verifies_foreground_change_and_hover_tooltip(monkeypatch):
    blank = _jpeg()
    engine = _VerifyEngine(frames=[_frame(blank, 1), _frame(blank, 2)])
    engine.fg = {"app": "Explorer", "title": "Home"}

    def on_open(eng, cmd):
        eng.fg = {"app": "Notepad", "title": "Untitled - Notepad"}
        eng.advance()

    executor = _FakeExecutor(engine, on_execute=on_open)
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: dict(engine.fg))
    host, _ = _host(engine, executor=executor)

    async def go():
        res = await host.call("desktop_open", {"target": "notepad"}, "o1")
        assert not res["isError"], res
        verification = res["details"]["verification"]
        assert verification["status"] == "verified"
        assert verification["method"] == "foreground"
        assert "Verification:" not in res["text"]

    asyncio.run(go())

    # Hover: identical frames, new tooltip OCR text verifies it.
    monkeypatch.setattr(pi_tools, "HOVER_DWELL_S", 0.0)
    hover_engine = _VerifyEngine(
        frames=[_frame(blank, 1), _frame(blank, 2)],
        ocr_results=[
            _ocr_result("Background"),
            _ocr_result("Background", "Save changes (Ctrl+S)"),
        ],
    )
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: dict(hover_engine.fg))
    hover_host, hover_executor = _host(hover_engine)

    async def go_hover():
        res = await hover_host.call("desktop_hover", {"x": 100, "y": 100}, "h1")
        assert not res["isError"], res
        assert res["details"]["tooltip"] == "Save changes (Ctrl+S)"
        verification = res["details"]["verification"]
        assert verification["status"] == "verified"
        assert verification["method"] == "ocr"
        assert hover_executor.calls and hover_executor.calls[-1][0].verb == "move"
        assert len(hover_engine.record_calls) == 1
        assert hover_engine.record_calls[0]["tool"] == "desktop_hover"

    asyncio.run(go_hover())


def test_desktop_verify_expectations_mismatch_and_invalid_args(monkeypatch):
    blank = _jpeg()
    engine = _VerifyEngine(
        frames=[_frame(blank, 7)],
        ocr_results=[_ocr_result("Document saved", "OK"), _ocr_result("Document saved", "OK")],
        fg={"app": "Notepad", "title": "notes.txt - Notepad"},
    )
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: dict(engine.fg))
    host, _ = _host(engine)

    async def go():
        res = await host.call(
            "desktop_verify",
            {
                "expect_text": "document",
                "expect_absent_text": "error",
                "expect_app": "notepad",
                "expect_title": "notes.txt",
            },
            "v1",
        )
        assert not res["isError"], res
        d = res["details"]
        assert d["verified"] is True and d["status"] == "verified"
        assert d["matches"] == ["expect_text", "expect_absent_text", "expect_app", "expect_title"]
        assert d["missing"] == []
        assert d["active_app"] == "Notepad"
        assert d["window_title"] == "notes.txt - Notepad"
        assert d["ocr_lines"] == 2
        assert isinstance(d["freshness"], dict) and d["freshness"]["frame_seq"] == 7
        assert "Verification passed" in res["text"]

        mismatch = await host.call(
            "desktop_verify", {"expect_text": "missing text", "expect_app": "chrome"}, "v2"
        )
        assert not mismatch["isError"], mismatch
        assert mismatch["details"]["verified"] is False
        assert mismatch["details"]["status"] == "failed"
        assert mismatch["details"]["missing"] == ["expect_text", "expect_app"]
        assert "Verification failed" in mismatch["text"]

        for bad in ({}, {"expect_text": 123}, {"expect_app": "  "}):
            r = await host.call("desktop_verify", bad, "bad")
            assert r["isError"], (bad, r)

        img = await host.call("desktop_verify", {"expect_app": "notepad", "include_image": True}, "v3")
        assert not img["isError"] and img["images"]

        # Read-only: allowed in speculative mode and inside a sequence.
        host.set_speculative(True)
        spec = await host.call("desktop_verify", {"expect_app": "notepad"}, "v4")
        assert not spec["isError"], spec
        host.set_speculative(False)

    asyncio.run(go())


def test_dry_run_verification_has_no_added_latency_or_extra_frames(monkeypatch):
    blank = _jpeg()
    changed = _jpeg(box=(20, 20, 120, 100))
    engine = _VerifyEngine(frames=[_frame(blank, 1), _frame(changed, 2)])
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: dict(engine.fg))
    monkeypatch.setattr(pi_tools, "VERIFY_SETTLE_S", 2.0)
    monkeypatch.setattr(pi_tools, "VERIFY_RETRY_SETTLE_S", 2.0)
    host, _ = _host(engine, mode="dry-run")

    async def go():
        t0 = time.monotonic()
        res = await host.call("desktop_click", {"x": 10, "y": 10}, "d1")
        elapsed = time.monotonic() - t0
        assert not res["isError"], res
        assert elapsed < 0.5, f"dry-run added latency: {elapsed:.3f}s"
        assert res["details"]["verification"]["method"] == "dry-run"
        assert res["details"]["verification"]["status"] == "unverified"
        # One frame for grounding + one fresh frame inside _mutate; no verification frame.
        assert engine.frame_calls == 2
        assert not engine.record_calls or engine.record_calls[0]["tool"] == "desktop_click"

    asyncio.run(go())


def test_sequence_runs_verification_and_records_each_mutating_step(monkeypatch):
    frames = [
        _frame(_jpeg(), 1),
        _frame(_jpeg(box=(10, 10, 80, 60)), 2),
        _frame(_jpeg(box=(40, 40, 160, 120)), 3),
    ]
    engine = _VerifyEngine(frames=frames)
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: dict(engine.fg))
    host, _ = _host(engine)

    async def go():
        res = await host.call(
            "desktop_sequence",
            {
                "steps": [
                    {"tool": "desktop_click", "args": {"x": 10, "y": 10}},
                    {"tool": "desktop_wait", "args": {"ms": 1}},
                    {"tool": "desktop_type", "args": {"text": "hi"}},
                    {"tool": "desktop_verify", "args": {"expect_app": "DemoApp"}},
                ]
            },
            "s1",
        )
        assert not res["isError"], res
        steps = res["details"]["steps"]
        assert [s["tool"] for s in steps] == [
            "desktop_click",
            "desktop_wait",
            "desktop_type",
            "desktop_verify",
        ]
        assert steps[0]["verification"]["status"] == "verified"
        assert steps[2]["verification"]["status"] == "verified"
        assert [rec["tool"] for rec in engine.record_calls] == ["desktop_click", "desktop_type"]
        for rec in engine.record_calls:
            assert rec["details"]["verification"] == rec["verification"]
        # Each mutating step records a copy, not the same dict as the result.
        assert engine.record_calls[0]["args"] == {"x": 10, "y": 10}

    asyncio.run(go())


def test_sequence_unverified_final_step_is_warning_not_failure(monkeypatch):
    blank = _jpeg()
    changed_a = _jpeg(box=(10, 10, 80, 60))
    changed_b = _jpeg(box=(40, 40, 160, 120))
    frames = [
        _frame(blank, 1),
        _frame(changed_a, 2),
        _frame(changed_b, 3),
        _frame(changed_b, 4),
    ]
    engine = _VerifyEngine(
        frames=frames,
        ocr_results=[_ocr_result("Name:"), _ocr_result("Name: hello")],
    )
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: dict(engine.fg))
    executor = _FakeExecutor(engine)
    host, _ = _host(engine, executor=executor)

    async def go():
        res = await host.call(
            "desktop_sequence",
            {
                "steps": [
                    {"tool": "desktop_click", "args": {"x": 10, "y": 10}},
                    {"tool": "desktop_type", "args": {"text": "hello"}},
                    {"tool": "desktop_keys", "args": {"keys": "return"}},
                ]
            },
            "s-final",
        )
        assert not res["isError"], res
        assert res["details"]["ok"] is True
        assert res["details"]["stopped"] is False
        steps = res["details"]["steps"]
        assert len(steps) == 3
        assert all(step["ok"] for step in steps)
        assert steps[0]["verification"]["status"] == "verified"
        assert steps[1]["verification"]["status"] == "verified"
        last = steps[2]
        assert last["tool"] == "desktop_keys"
        assert last["unverified"] is True
        assert last["verification"]["status"] == "unverified"
        assert last["warning"]
        assert "error" not in last
        assert "ERROR" not in res["text"]
        assert "ok (unverified)" in res["text"]
        assert "stopped" not in res["text"].lower()
        assert [c[0].verb for c in executor.calls] == ["click", "type", "press"]

    asyncio.run(go())


def test_sequence_unverified_non_final_step_still_stops(monkeypatch):
    blank = _jpeg()
    same = _frame(blank, 1)
    engine = _VerifyEngine(frames=[same, _frame(blank, 2)])
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: dict(engine.fg))
    executor = _FakeExecutor(engine)
    host, _ = _host(engine, executor=executor)

    async def go():
        res = await host.call(
            "desktop_sequence",
            {
                "steps": [
                    {"tool": "desktop_click", "args": {"x": 10, "y": 10}},
                    {"tool": "desktop_keys", "args": {"keys": "return"}},
                ]
            },
            "s-nonfinal",
        )
        assert res["isError"] is True
        assert res["details"]["ok"] is False
        assert res["details"]["stopped"] is True
        steps = res["details"]["steps"]
        assert len(steps) == 1
        assert steps[0]["unverified"] is True and steps[0]["ok"] is False
        assert steps[0]["verification"]["status"] == "unverified"
        assert "Sequence stopped at step 1 of 2" in res["text"]
        assert "outcome unverified" in res["text"]
        assert [c[0].verb for c in executor.calls] == ["click"]

    asyncio.run(go())


def test_pause_hook_runs_before_alive_check_and_after_gate():
    class _PauseStopEngine(_VerifyEngine):
        async def _wait_if_paused(self):
            self.pause_calls += 1
            self._shutdown_requested = True

    engine = _PauseStopEngine()
    host, _ = _host(engine)

    async def go():
        res = await host.call("desktop_wait", {"ms": 1}, "p1")
        assert res["isError"] and "stopped" in res["text"].lower()
        assert engine.pause_calls == 1

    asyncio.run(go())

    class _SecondPauseStopEngine(_VerifyEngine):
        def __init__(self):
            super().__init__(frames=[_frame(_jpeg(), 1)])
            self._seen = 0

        async def _wait_if_paused(self):
            self.pause_calls += 1
            self._seen += 1
            if self._seen >= 2:
                self._shutdown_requested = True

    engine2 = _SecondPauseStopEngine()
    executor2 = _FakeExecutor(engine2)
    host2, _ = _host(engine2, executor=executor2)

    async def go2():
        res = await host2.call("desktop_click", {"x": 10, "y": 10}, "p2")
        assert res["isError"] and "stopped" in res["text"].lower()
        assert engine2.pause_calls >= 2
        assert executor2.calls == []

    asyncio.run(go2())


def test_display_tuple_prefers_live_engine_display_and_frame_fallback():
    engine = _VerifyEngine()
    engine.display = None
    host, _ = _host(engine)
    assert host._display_tuple() == (0.0, 0.0, 0.0, 0.0)

    live = DisplayGeometry(1, 10.0, 20.0, 800.0, 600.0, 1.0)
    engine.display = live
    assert host._display_tuple() == (10.0, 20.0, 800.0, 600.0)

    # A later engine.display change is not hidden by the __init__ snapshot.
    engine.display = DisplayGeometry(2, 30.0, 40.0, 1280.0, 720.0, 1.0)
    assert host._display_tuple() == (30.0, 40.0, 1280.0, 720.0)

    # Frame display is the fallback when the engine has no live display.
    frame = Frame(b"", 800, 600, 1.0, 1, live)
    engine.display = None
    assert host._display_tuple(frame) == (10.0, 20.0, 800.0, 600.0)
    host._last_frame = frame
    assert host._display_tuple() == (10.0, 20.0, 800.0, 600.0)

    # UIA/focus lookup receives the late-assigned live display, not the snapshot.
    class _FocusSvc:
        def __init__(self):
            self.displays = []

        async def focus_target(self, payload, *, display, frame_w, frame_h):
            self.displays.append((tuple(display), int(frame_w), int(frame_h)))
            return True

    svc = _FocusSvc()
    engine._uia_service = lambda: svc
    engine.display = DisplayGeometry(3, 1.0, 2.0, 1000.0, 500.0, 1.0)
    ref = pi_tools.ControlRef(
        id="c1", text="Save", x=1.0, y=2.0, w=10.0, h=10.0, source="coords"
    )
    ok = asyncio.run(host._focus_target_ok(ref, frame))
    assert ok is True
    assert svc.displays == [((1.0, 2.0, 1000.0, 500.0), 800, 600)]

    # Preserve the original snapshot fallback when no live engine/frame exists.
    snapshot_engine = _VerifyEngine()
    snapshot_engine.display = DisplayGeometry(4, 7.0, 8.0, 640.0, 480.0, 1.0)
    snapshot_host, _ = _host(snapshot_engine)
    snapshot_engine.display = None
    assert snapshot_host._display_tuple() == (7.0, 8.0, 640.0, 480.0)


def test_bridge_has_desktop_verify_schema_and_recovery_prompt():
    source = BRIDGE.read_text(encoding="utf-8")
    assert 'desktop_verify: "Verify screen expectations"' in source
    assert 'name: "desktop_verify"' in source
    assert "expect_text" in source and "expect_absent_text" in source
    assert "details.verification" in source
    assert "desktop_verify or desktop_observe" in source
    assert "Never blindly repeat clicks/typing" in source
    assert "unless verified or observed" in source
