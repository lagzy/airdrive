"""Focused tests for faster app use in Pi desktop tools: desktop_open polling,
post-action screenshots on mutations, wait freshness, and one final sequence
screenshot."""
from __future__ import annotations

import asyncio
import base64
import io
import time
from types import SimpleNamespace

import pytest

import airdrive.pi_tools as pi_tools
from airdrive import ocr
from airdrive.core.safety import KillSwitch
from airdrive.core.types import DisplayGeometry, Frame


def _jpeg(*, box=None) -> bytes:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (320, 200), "white")
    if box is not None:
        ImageDraw.Draw(img).rectangle(box, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _frame(jpeg: bytes, seq: int = 1, *, changed: bool = True, meta=None) -> Frame:
    return Frame(
        jpeg,
        320,
        200,
        float(seq),
        seq,
        DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0),
        changed=changed,
        meta=dict(meta or {}),
    )


class _Executor:
    def __init__(self, engine=None, *, advance_on_wait: bool = True, on_execute=None):
        self.engine = engine
        self.advance_on_wait = advance_on_wait
        self.on_execute = on_execute
        self.calls = []

    async def execute(self, cmd, frame):
        self.calls.append(cmd)
        if self.on_execute is not None:
            self.on_execute(self.engine, cmd)
        elif self.engine is not None and (cmd.verb != "wait" or self.advance_on_wait):
            self.engine.advance()
        return SimpleNamespace(error=None)


class _Engine:
    def __init__(self, frames, *, fg=None):
        self.bridge = SimpleNamespace()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
        self._shutdown_requested = False
        self._last_scroll = None
        self.frames = list(frames or [_frame(_jpeg())])
        self.idx = 0
        self.frame_calls = 0
        self.fg = dict(fg or {"app": "DemoApp", "title": "Demo Window"})
        self.pause_calls = 0

    async def _fresh_frame(self, timeout=1.0):
        self.frame_calls += 1
        return self.frames[min(self.idx, len(self.frames) - 1)]

    def advance(self):
        self.idx = min(self.idx + 1, len(self.frames) - 1)

    async def _read_ocr(self, frame):
        return ocr.OcrResult(width=320, height=200)

    def _pointer_frame(self, frame):
        return (10, 10)

    def _step_start(self, label):
        return None

    def _step_end(self, ok, dur):
        return None

    async def _wait_if_paused(self):
        self.pause_calls += 1


def _host(engine, *, executor=None, mode="drive"):
    return pi_tools.PiToolHost(
        engine,
        executor=executor or _Executor(engine),
        killswitch=KillSwitch(),
        gate=None,
        mode=mode,
        task_text="fast app test",
    )


def _fg_from(monkeypatch, engine):
    monkeypatch.setattr(pi_tools, "foreground_window_info", lambda: dict(engine.fg))


@pytest.fixture(autouse=True)
def _no_verify_settle(monkeypatch):
    monkeypatch.setattr(pi_tools, "VERIFY_SETTLE_S", 0.0)
    monkeypatch.setattr(pi_tools, "VERIFY_RETRY_SETTLE_S", 0.0)


# ---------------------------------------------------------------- desktop_open
def test_desktop_open_returns_as_soon_as_expected_app_appears(monkeypatch):
    engine = _Engine([_frame(_jpeg(), 1)], fg={"app": "explorer", "title": "Home"})

    def on_open(eng, cmd):
        eng.fg = {"app": "notepad", "title": "Untitled - Notepad"}

    executor = _Executor(engine, on_execute=on_open)
    _fg_from(monkeypatch, engine)
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(pi_tools.asyncio, "sleep", fake_sleep)
    host = _host(engine, executor=executor)

    async def go():
        t0 = time.monotonic()
        res = await host.call("desktop_open", {"target": "notepad"}, "o1")
        elapsed = time.monotonic() - t0
        assert not res["isError"], res
        assert elapsed < 0.3
        assert pi_tools.OPEN_FOREGROUND_POLL_S not in sleeps
        assert 0.08 not in sleeps
        d = res["details"]
        assert d["live"] is True
        assert d["matched_target"] is True
        assert d["foreground"]["app"] == "notepad"
        assert "Untitled - Notepad" in d["foreground"]["title"]
        assert isinstance(d["elapsed_ms"], float) and d["elapsed_ms"] >= 0.0
        assert "Foreground now" in res["text"]
        assert "notepad" in res["text"].lower()
        assert res.get("images") and res["images"][0]["mimeType"] == "image/jpeg"

    asyncio.run(go())


def test_desktop_open_breaks_when_foreground_app_changes(monkeypatch):
    engine = _Engine([_frame(_jpeg(), 1)], fg={"app": "explorer", "title": "Home"})

    def on_open(eng, cmd):
        eng.fg = {"app": "chrome", "title": "New Tab"}

    executor = _Executor(engine, on_execute=on_open)
    _fg_from(monkeypatch, engine)
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(pi_tools.asyncio, "sleep", fake_sleep)
    host = _host(engine, executor=executor)

    async def go():
        res = await host.call("desktop_open", {"target": "notepad"}, "o2")
        assert not res["isError"], res
        assert pi_tools.OPEN_FOREGROUND_POLL_S not in sleeps
        d = res["details"]
        assert d["matched_target"] is False
        assert d["foreground"]["app"] == "chrome"
        assert "chrome" in res["text"].lower()

    asyncio.run(go())


def test_desktop_open_polling_is_capped(monkeypatch):
    assert 1.0 <= pi_tools.OPEN_FOREGROUND_WAIT_S <= 2.5
    monkeypatch.setattr(pi_tools, "OPEN_FOREGROUND_WAIT_S", 0.05)
    monkeypatch.setattr(pi_tools, "OPEN_FOREGROUND_POLL_S", 0.01)
    engine = _Engine([_frame(_jpeg(), 1)], fg={"app": "explorer", "title": "Home"})
    _fg_from(monkeypatch, engine)
    host = _host(engine)

    async def go():
        res = await host.call("desktop_open", {"target": "notepad"}, "o3")
        assert not res["isError"], res
        d = res["details"]
        assert d["matched_target"] is False
        assert d["foreground"]["app"] == "explorer"
        assert 35.0 <= d["elapsed_ms"] < 800.0
        assert "polled" in res["text"]

    asyncio.run(go())


def test_desktop_open_dry_run_does_not_poll_or_attach(monkeypatch):
    engine = _Engine([_frame(_jpeg(), 1)], fg={"app": "explorer", "title": "Home"})
    _fg_from(monkeypatch, engine)
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(pi_tools.asyncio, "sleep", fake_sleep)
    host = _host(engine, mode="dry-run")

    async def go():
        res = await host.call("desktop_open", {"target": "notepad"}, "o4")
        assert not res["isError"], res
        assert res["text"].startswith("Dry-run")
        assert "images" not in res
        assert "elapsed_ms" not in res["details"]
        assert "matched_target" not in res["details"]
        assert sleeps == []

    asyncio.run(go())


# ---------------------------------------------------------------- mutations
def test_live_mutation_attaches_the_verified_after_frame(monkeypatch):
    blank = _jpeg()
    changed = _jpeg(box=(30, 30, 200, 140))
    engine = _Engine([_frame(blank, 1), _frame(changed, 2)])
    _fg_from(monkeypatch, engine)
    host = _host(engine)

    async def go():
        res = await host.call("desktop_click", {"x": 10, "y": 10}, "c1")
        assert not res["isError"], res
        assert res["details"]["verification"]["status"] == "verified"
        images = res.get("images")
        assert isinstance(images, list) and len(images) == 1
        assert images[0]["mimeType"] == "image/jpeg"
        assert base64.b64decode(images[0]["data"]) == changed

    asyncio.run(go())


def test_live_unverified_mutation_still_attaches_latest_after_frame(monkeypatch):
    blank = _jpeg()
    engine = _Engine([_frame(blank, 1), _frame(blank, 2)])
    _fg_from(monkeypatch, engine)
    host = _host(engine)

    async def go():
        res = await host.call("desktop_click", {"x": 10, "y": 10}, "c2")
        assert not res["isError"], res
        assert res["details"]["verification"]["status"] == "unverified"
        images = res.get("images")
        assert isinstance(images, list) and len(images) == 1
        assert base64.b64decode(images[0]["data"]) == blank

    asyncio.run(go())


def test_mutation_respects_include_image_false_and_dry_run(monkeypatch):
    blank = _jpeg()
    changed = _jpeg(box=(10, 10, 120, 90))
    engine = _Engine([_frame(blank, 1), _frame(changed, 2)])
    _fg_from(monkeypatch, engine)
    host = _host(engine)

    async def go():
        res = await host.call(
            "desktop_click", {"x": 10, "y": 10, "include_image": False}, "c3"
        )
        assert not res["isError"], res
        assert "images" not in res
        assert res["details"]["verification"]["status"] == "verified"
        assert engine.frame_calls == 3  # grounding + mutate fresh + verification after

        dry_engine = _Engine([_frame(blank, 1), _frame(changed, 2)])
        dry_host = _host(dry_engine, mode="dry-run")
        dry = await dry_host.call("desktop_click", {"x": 10, "y": 10}, "c4")
        assert not dry["isError"], dry
        assert "images" not in dry
        assert dry_engine.frame_calls == 2  # no verification after-frame

    asyncio.run(go())


# ---------------------------------------------------------------- desktop_wait
def test_desktop_wait_attaches_fresh_frame_and_freshness(monkeypatch):
    jpg = _jpeg(box=(20, 20, 120, 90))
    frame = _frame(jpg, 7, changed=False, meta={"age_ms": 123.4})
    engine = _Engine([frame])
    _fg_from(monkeypatch, engine)
    host = _host(engine)

    async def go():
        res = await host.call("desktop_wait", {"ms": 0}, "w1")
        assert not res["isError"], res
        assert res["text"] == "Waited 0 ms."
        d = res["details"]
        assert d["ms"] == 0
        assert d["frame_seq"] == 7
        assert d["age_ms"] == 123.4
        assert d["changed"] is False
        assert engine.frame_calls == 2  # pre-wait grounding + post-wait fresh frame
        images = res.get("images")
        assert isinstance(images, list) and len(images) == 1
        assert images[0]["mimeType"] == "image/jpeg"
        assert base64.b64decode(images[0]["data"]) == jpg

        no_img = await host.call("desktop_wait", {"ms": 0, "include_image": False}, "w2")
        assert not no_img["isError"], no_img
        assert "images" not in no_img
        assert no_img["details"]["frame_seq"] == 7

    asyncio.run(go())


def test_desktop_wait_dry_run_keeps_single_frame_and_no_image(monkeypatch):
    jpg = _jpeg()
    frame = _frame(jpg, 3, changed=False, meta={"age_ms": 10.0})
    engine = _Engine([frame])
    _fg_from(monkeypatch, engine)
    host = _host(engine, mode="dry-run")

    async def go():
        res = await host.call("desktop_wait", {"ms": 0}, "w3")
        assert not res["isError"], res
        assert "images" not in res
        assert res["details"] == {"ms": 0}
        assert engine.frame_calls == 1

    asyncio.run(go())


# ---------------------------------------------------------------- sequence
def test_live_sequence_attaches_only_one_final_screenshot(monkeypatch):
    blank = _jpeg()
    changed_a = _jpeg(box=(10, 10, 80, 60))
    changed_b = _jpeg(box=(40, 40, 160, 120))
    final_jpg = _jpeg(box=(60, 60, 180, 130))
    engine = _Engine(
        [
            _frame(blank, 1),
            _frame(changed_a, 2),
            _frame(changed_b, 3),
            _frame(final_jpg, 4),
        ]
    )
    _fg_from(monkeypatch, engine)
    host = _host(engine)

    async def go():
        res = await host.call(
            "desktop_sequence",
            {
                "steps": [
                    {"tool": "desktop_click", "args": {"x": 10, "y": 10}},
                    {"tool": "desktop_wait", "args": {"ms": 0}},
                    {"tool": "desktop_wait", "args": {"ms": 0}},
                ]
            },
            "s1",
        )
        assert not res["isError"], res
        steps = res["details"]["steps"]
        assert [s["tool"] for s in steps] == [
            "desktop_click",
            "desktop_wait",
            "desktop_wait",
        ]
        assert all(s["ok"] for s in steps)
        for step in steps:
            assert "images" not in step
            assert step["images_omitted"] == 1
        images = res.get("images")
        assert isinstance(images, list) and len(images) == 1
        assert base64.b64decode(images[0]["data"]) == final_jpg

    asyncio.run(go())


def test_sequence_respects_include_image_false_and_dry_run(monkeypatch):
    jpg = _jpeg(box=(10, 10, 80, 60))
    engine = _Engine([_frame(jpg, 1)])
    _fg_from(monkeypatch, engine)
    host = _host(engine)

    async def go():
        res = await host.call(
            "desktop_sequence",
            {
                "include_image": False,
                "steps": [{"tool": "desktop_wait", "args": {"ms": 0}}],
            },
            "s2",
        )
        assert not res["isError"], res
        assert "images" not in res
        assert res["details"]["steps"][0]["images_omitted"] == 1

        dry_engine = _Engine([_frame(jpg, 1)])
        dry_host = _host(dry_engine, mode="dry-run")
        dry = await dry_host.call(
            "desktop_sequence",
            {"steps": [{"tool": "desktop_wait", "args": {"ms": 0}}]},
            "s3",
        )
        assert not dry["isError"], dry
        assert "images" not in dry

    asyncio.run(go())
