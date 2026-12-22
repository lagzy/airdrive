"""Generic controller runtime safety: target window, repeat-click, menu helpers.

All tests use injected/faked clock, foreground/window probes, capture and input
backend so they never touch the live desktop.
"""
from __future__ import annotations

import json
import time

import pytest
from PIL import Image

from airdrive import controller_worker
from airdrive import script_runner
from airdrive import ocr as ocr_mod
from airdrive.script_runner import ControllerAPI, ControllerStopped


class _Backend:
    def __init__(self):
        self.events = []

    def post(self, event):
        self.events.append(event)


class _Capture:
    def __init__(self, size=(1280, 720), color=(12, 34, 56)):
        self.size = size
        self.color = color
        self.calls = 0

    def grab_fresh(self, display, max_edge=0):
        self.calls += 1
        return Image.new("RGB", self.size, self.color)

    def close(self):
        pass


class _Clock:
    def __init__(self, start=0.0):
        self.t = float(start)

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += float(dt)


class _FakeOcr:
    """Deterministic OCR service returning fixed lines in frame coordinates."""

    def __init__(self, lines):
        self.lines = list(lines)
        self.available = True
        self.calls = 0

    def read_sync(self, jpeg, width, height):
        self.calls += 1
        result_lines = []
        for index, (text, x, y, w, h) in enumerate(self.lines):
            word = ocr_mod.OcrWord(
                text=str(text),
                x=float(x),
                y=float(y),
                w=float(w),
                h=float(h),
                line=index,
                last=True,
            )
            result_lines.append(ocr_mod.OcrLine((word,)))
        return ocr_mod.OcrResult(
            lines=tuple(result_lines),
            width=int(width),
            height=int(height),
        )


def _config(**extra):
    cfg = {
        "frame_width": 1280,
        "frame_height": 720,
        "seconds": 60.0,
        "display": {
            "display_id": 1,
            "x": 0.0,
            "y": 0.0,
            "width_pt": 1920.0,
            "height_pt": 1080.0,
            "scale": 1.0,
            "is_main": True,
        },
    }
    cfg.update(extra)
    return cfg


def _make_api(
    cfg,
    *,
    backend=None,
    capture=None,
    clock=None,
    ocr_service=None,
    foreground_pid_fn=None,
    pid_alive_fn=None,
    visible_window_fn=None,
    sleep_fn=None,
    focus_window_fn=None,
):
    return ControllerAPI(
        cfg,
        backend=backend if backend is not None else _Backend(),
        capture=capture if capture is not None else _Capture(),
        clock=clock if clock is not None else _Clock(),
        ocr_service=ocr_service,
        foreground_pid_fn=foreground_pid_fn,
        pid_alive_fn=pid_alive_fn,
        visible_window_fn=visible_window_fn,
        sleep_fn=sleep_fn,
        focus_window_fn=(
            focus_window_fn
            if focus_window_fn is not None
            else (lambda pids: False)
        ),
    )


# ------------------------------------------------------ target window guard
@pytest.mark.parametrize(
    "alive_after,visible_after",
    [(False, False), (True, False)],
    ids=["process-exited", "window-hidden"],
)
def test_closed_target_aborts_before_input_and_releases_held_keys(
    alive_after, visible_after
):
    clock = _Clock()
    backend = _Backend()
    state = {"alive": True, "visible": True, "fg": 555}
    api = _make_api(
        _config(
            seconds=30.0,
            target_pids=[555],
            target_app="Chrome",
            target_title="Pong",
        ),
        backend=backend,
        clock=clock,
        foreground_pid_fn=lambda: state["fg"],
        pid_alive_fn=lambda pid: state["alive"] and int(pid) == 555,
        visible_window_fn=lambda pid: state["visible"] and int(pid) == 555,
        sleep_fn=clock.advance,
    )
    try:
        api.key_down("right")
        assert [ev.kind for ev in backend.events] == ["key_down"]
        assert api.stats()["held_keys"] == 1

        clock.advance(0.3)  # expire the short window/process cache
        state["alive"] = alive_after
        state["visible"] = visible_after

        before = len(backend.events)
        with pytest.raises(ControllerStopped, match="target window closed") as exc:
            api.click(100, 100)
        assert "Chrome" in str(exc.value) and "Pong" in str(exc.value)

        new_events = backend.events[before:]
        assert [ev.kind for ev in new_events] == ["key_up"]
        assert new_events[0].key == "right"
        assert api.stats()["held_keys"] == 0
        assert not any(ev.kind.startswith("mouse") for ev in backend.events)
        assert api._target_lost is True
        assert api._abnormal_stop is True

        # click_text checks the same target guard before OCR or clicking.
        before = len(backend.events)
        with pytest.raises(ControllerStopped, match="target window closed"):
            api.click_text("Play")
        assert len(backend.events) == before
    finally:
        api.close()


def test_focus_loss_releases_input_and_aborts_without_input_after_wait():
    clock = _Clock()
    backend = _Backend()
    state = {"fg": 555}
    sleeps = []
    focus_calls = []

    def sleep_fn(seconds):
        sleeps.append(float(seconds))
        clock.advance(seconds)

    def focus_fn(pids):
        focus_calls.append(tuple(pids))
        return False

    api = _make_api(
        _config(
            seconds=60.0,
            target_pids=[555],
            target_app="Chrome",
            target_title="Pong",
        ),
        backend=backend,
        clock=clock,
        foreground_pid_fn=lambda: state["fg"],
        pid_alive_fn=lambda pid: int(pid) == 555,
        visible_window_fn=lambda pid: int(pid) == 555,
        sleep_fn=sleep_fn,
        focus_window_fn=focus_fn,
    )
    try:
        api.key_down("right")
        state["fg"] = 999  # another app (or AirDrive) grabbed focus
        clock.advance(0.2)
        backend.events.clear()
        start = clock.t

        with pytest.raises(ControllerStopped) as exc:
            api.click(10, 10)

        message = str(exc.value)
        assert message.startswith(
            "target window lost focus — paused/aborted before touching another app"
        )
        assert "foreground pid 999" in message
        assert "target pids 555" in message
        assert "Chrome" in message and "Pong" in message
        # Held key released immediately; no click/mouse input was sent.
        assert [ev.kind for ev in backend.events] == ["key_up"]
        assert backend.events[0].key == "right"
        assert not any(ev.kind.startswith("mouse") for ev in backend.events)
        assert clock.t - start == pytest.approx(2.0, abs=0.11)
        assert len(sleeps) == 40
        assert all(0.0 < s <= 0.05 + 1e-9 for s in sleeps)
        # Refocus attempted once at ~0.35s and retried ~0.7s later.
        assert focus_calls == [(555,), (555,)]
        assert api._target_lost is True
        assert api._abnormal_stop is True
        assert api._stop_category == "target_focus"
    finally:
        api.close()


def test_focus_loss_refocus_success_resumes_without_input_while_unfocused():
    clock = _Clock()
    backend = _Backend()
    state = {"fg": 555}
    focus_observations = []

    def focus_fn(pids):
        focus_observations.append(
            (
                tuple(pids),
                round(clock.t, 3),
                [ev.kind for ev in backend.events],
            )
        )
        state["fg"] = 555
        return True

    api = _make_api(
        _config(seconds=60.0, target_pids=[555], target_app="Chrome"),
        backend=backend,
        clock=clock,
        foreground_pid_fn=lambda: state["fg"],
        pid_alive_fn=lambda pid: int(pid) == 555,
        visible_window_fn=lambda pid: int(pid) == 555,
        sleep_fn=clock.advance,
        focus_window_fn=focus_fn,
    )
    try:
        api.key_down("right")
        state["fg"] = 999  # transient popup/notification stole focus
        backend.events.clear()

        api.click(100, 100)

        # One refocus attempt at ~0.35s; by then the held key was released
        # immediately and no controller mouse input had been sent.
        assert len(focus_observations) == 1
        pids, when, event_kinds = focus_observations[0]
        assert pids == (555,)
        assert when == pytest.approx(0.35, abs=0.051)
        assert "key_up" in event_kinds
        assert not any(kind.startswith("mouse") for kind in event_kinds)
        # After focus was restored the click proceeded normally.
        kinds = [ev.kind for ev in backend.events]
        assert kinds[0] == "key_up"
        assert kinds[-2:] == ["mouse_down", "mouse_up"]
        assert api._target_lost is False
        assert api._abnormal_stop is False
    finally:
        api.close()


def test_focus_loss_target_disappears_aborts_immediately_during_wait():
    clock = _Clock()
    backend = _Backend()
    state = {"fg": 999, "alive": True, "visible": True}
    sleeps = []
    focus_calls = []

    def sleep_fn(seconds):
        sleeps.append(float(seconds))
        clock.advance(seconds)
        if len(sleeps) >= 2:
            state["alive"] = False
            state["visible"] = False

    def focus_fn(pids):
        focus_calls.append(tuple(pids))
        return True

    api = _make_api(
        _config(seconds=60.0, target_pids=[555], target_app="Chrome"),
        backend=backend,
        clock=clock,
        foreground_pid_fn=lambda: state["fg"],
        pid_alive_fn=lambda pid: state["alive"] and int(pid) == 555,
        visible_window_fn=lambda pid: state["visible"] and int(pid) == 555,
        sleep_fn=sleep_fn,
        focus_window_fn=focus_fn,
    )
    try:
        with pytest.raises(ControllerStopped, match="target window closed") as exc:
            api.click(10, 10)
        assert "Chrome" in str(exc.value)
        # Aborted on the next 50ms poll after the window vanished, long before
        # the first refocus attempt (~0.35s).
        assert len(sleeps) == 2
        assert focus_calls == []
        assert backend.events == []
        assert api._target_lost is True
        assert api._stop_category == "target_closed"
    finally:
        api.close()


def test_focus_return_during_wait_resumes_and_clicks():
    clock = _Clock()
    backend = _Backend()
    state = {"fg": 999}
    sleeps = []

    def sleep_fn(seconds):
        sleeps.append(float(seconds))
        clock.advance(seconds)
        if len(sleeps) >= 2:
            state["fg"] = 555

    api = _make_api(
        _config(seconds=60.0, target_pids=[555]),
        backend=backend,
        clock=clock,
        foreground_pid_fn=lambda: state["fg"],
        pid_alive_fn=lambda pid: int(pid) == 555,
        visible_window_fn=lambda pid: int(pid) == 555,
        sleep_fn=sleep_fn,
    )
    try:
        api.click(100, 100)
        assert len(sleeps) == 2
        assert [ev.kind for ev in backend.events] == ["mouse_down", "mouse_up"]
        assert api._target_lost is False
        assert api._abnormal_stop is False
    finally:
        api.close()

    # require_target_focus=False keeps only the alive/visible window check.
    backend2 = _Backend()
    relaxed = _make_api(
        _config(
            seconds=60.0,
            target_pids=[555],
            require_target_focus=False,
        ),
        backend=backend2,
        foreground_pid_fn=lambda: 999,
        pid_alive_fn=lambda pid: int(pid) == 555,
        visible_window_fn=lambda pid: int(pid) == 555,
    )
    try:
        relaxed.click(20, 20)
        assert [ev.kind for ev in backend2.events] == ["mouse_down", "mouse_up"]
    finally:
        relaxed.close()


def test_focus_wait_still_honors_request_stop():
    clock = _Clock()
    backend = _Backend()
    state = {"fg": 999}
    holder = {}

    def sleep_fn(seconds):
        clock.advance(seconds)
        if holder.get("api") is not None:
            holder["api"].request_stop("stopped by user")

    api = _make_api(
        _config(seconds=60.0, target_pids=[555]),
        backend=backend,
        clock=clock,
        foreground_pid_fn=lambda: state["fg"],
        pid_alive_fn=lambda pid: int(pid) == 555,
        visible_window_fn=lambda pid: int(pid) == 555,
        sleep_fn=sleep_fn,
    )
    holder["api"] = api
    try:
        with pytest.raises(ControllerStopped, match="stopped by user"):
            api.click(10, 10)
        assert not any(ev.kind.startswith("mouse") for ev in backend.events)
        assert api._target_lost is False
    finally:
        api.close()


# ------------------------------------------------------- repeated click guard
def test_repeated_identical_click_aborts_and_keyboard_spam_is_allowed():
    clock = _Clock()
    backend = _Backend()
    api = _make_api(
        _config(seconds=60.0),
        backend=backend,
        clock=clock,
    )
    try:
        for _ in range(5):
            api.click(320, 240)
            clock.advance(0.05)
        assert [ev.kind for ev in backend.events].count("mouse_down") == 5

        with pytest.raises(ControllerStopped, match="repeated click") as exc:
            api.click(320, 240)
        message = str(exc.value)
        assert "stuck repeated click" in message
        assert "320,240" in message
        assert "left" in message
        # The 6th (aborting) click was never sent.
        assert [ev.kind for ev in backend.events].count("mouse_down") == 5

        # Rapid keyboard presses are normal gameplay and must not be flagged.
        for _ in range(12):
            api.press("right", hold_ms=0)
        assert api.counts["keys"] == 12

        # A different coordinate is not the repeated click.
        api.click(100, 100)
        assert [ev.kind for ev in backend.events].count("mouse_down") == 6
    finally:
        api.close()


def test_repeat_click_guard_is_config_tunable_and_window_scoped():
    clock = _Clock()
    backend = _Backend()
    api = _make_api(
        _config(seconds=60.0, repeat_click_limit=3, repeat_click_window_s=1.0),
        backend=backend,
        clock=clock,
    )
    try:
        api.click(50, 60, button="right")
        api.click(50, 60, button="right")
        with pytest.raises(ControllerStopped, match="repeated click") as exc:
            api.click(50, 60, button="right")
        assert "50,60" in str(exc.value) and "right" in str(exc.value)
        # Same coordinate with a different button is a different action.
        api.click(50, 60, button="left")
    finally:
        api.close()

    # With a 1s window, spacing clicks >1s apart never trips the guard.
    clock2 = _Clock()
    slow = _make_api(
        _config(seconds=60.0, repeat_click_limit=3, repeat_click_window_s=1.0),
        backend=_Backend(),
        clock=clock2,
    )
    try:
        for _ in range(5):
            slow.click(10, 10)
            clock2.advance(0.6)
    finally:
        slow.close()


# ----------------------------------------------------- click_text/wait helpers
def test_click_text_and_wait_for_text_use_ocr_without_real_desktop():
    ocr_service = _FakeOcr(
        [
            ("Play Again", 180, 80, 120, 40),
            ("Quit", 600, 500, 80, 30),
        ]
    )
    backend = _Backend()
    api = _make_api(
        _config(seconds=60.0),
        backend=backend,
        ocr_service=ocr_service,
    )
    try:
        result = api.click_text("Play Again")
        assert result == {
            "clicked": True,
            "text": "Play Again",
            "x": 180.0,
            "y": 80.0,
            "cx": 240.0,
            "cy": 100.0,
        }
        downs = [ev for ev in backend.events if ev.kind == "mouse_down"]
        assert len(downs) == 1
        # 240,100 frame pixels map to 360,150 on the 1920x1080 display.
        assert downs[0].x == pytest.approx(360.0)
        assert downs[0].y == pytest.approx(150.0)

        # exact=False: case-insensitive substring/word match.
        substring = api.click_text("play", exact=False)
        assert substring is not None and substring["clicked"] is True
        assert substring["text"] == "Play Again"
        assert api.click_text("quit", exact=False)["text"] == "Quit"

        before = len(backend.events)
        assert api.click_text("Not On Screen") is None
        assert len(backend.events) == before

        match = api.wait_for_text("Quit", timeout_ms=100, poll_ms=10)
        assert match is not None
        assert match["text"] == "Quit"
        assert match["cx"] == pytest.approx(640.0)
        assert match["cy"] == pytest.approx(515.0)

        started = time.monotonic()
        assert api.wait_for_text("Never There", timeout_ms=30, poll_ms=10) is None
        assert time.monotonic() - started < 1.0
    finally:
        api.close()


def test_click_text_honors_own_window_guard(monkeypatch):
    monkeypatch.setattr(
        script_runner, "point_is_own_window", lambda x, y, pid: True
    )
    backend = _Backend()
    api = _make_api(
        _config(seconds=60.0, owner_pid=4242),
        backend=backend,
        ocr_service=_FakeOcr([("Play Again", 180, 80, 120, 40)]),
    )
    try:
        with pytest.raises(RuntimeError, match="AirDrive's own window"):
            api.click_text("Play Again")
        assert backend.events == []
    finally:
        api.close()


def test_click_text_fuzzy_rejects_single_char_and_midword_matches():
    ocr_service = _FakeOcr(
        [
            ("1", 1240, 690, 20, 20),
            ("Display", 100, 100, 100, 20),
            ("173", 500, 200, 60, 20),
        ]
    )
    backend = _Backend()
    api = _make_api(
        _config(seconds=60.0),
        backend=backend,
        ocr_service=ocr_service,
    )
    try:
        # Single letters/digits require exact=True in fuzzy mode.
        assert api.click_text("1", exact=False) is None
        assert api.click_text("7", exact=False) is None
        # Whole-word matching: no mid-word hits from "Display"/"173".
        assert api.click_text("play", exact=False) is None
        assert api.click_text("17", exact=False) is None
        # Exact mode single-char still does not fuzzy-fallback.
        assert api.click_text("7", exact=True) is None
        assert backend.events == []

        # exact=True still matches a lone "1" label.
        exact = api.click_text("1", exact=True)
        assert exact is not None and exact["clicked"] is True
        assert exact["text"] == "1"
        downs = [ev for ev in backend.events if ev.kind == "mouse_down"]
        assert len(downs) == 1
    finally:
        api.close()


def test_click_text_fuzzy_merges_split_same_row_ocr_tokens():
    ocr_service = _FakeOcr(
        [
            ("ONE", 400, 300, 60, 30),
            ("PLAYER", 470, 300, 120, 30),
        ]
    )
    backend = _Backend()
    api = _make_api(
        _config(seconds=60.0),
        backend=backend,
        ocr_service=ocr_service,
    )
    try:
        match = api.wait_for_text(
            "ONE PLAYER", timeout_ms=100, poll_ms=10, exact=False
        )
        assert match is not None
        assert match["text"] == "ONE PLAYER"
        assert match["x"] == pytest.approx(400.0)
        assert match["y"] == pytest.approx(300.0)
        assert match["w"] == pytest.approx(190.0)
        assert match["h"] == pytest.approx(30.0)
        assert match["cx"] == pytest.approx(495.0)
        assert match["cy"] == pytest.approx(315.0)

        result = api.click_text("ONE PLAYER", exact=False)
        assert result == {
            "clicked": True,
            "text": "ONE PLAYER",
            "x": 400.0,
            "y": 300.0,
            "cx": 495.0,
            "cy": 315.0,
        }
        # Default exact=True also falls back to the unique split-row merge.
        exact_result = api.click_text("ONE PLAYER")
        assert exact_result == result
        downs = [ev for ev in backend.events if ev.kind == "mouse_down"]
        assert len(downs) == 2
        # 495,315 frame pixels map to 742.5,472.5 on the 1920x1080 display.
        assert downs[0].x == pytest.approx(742.5)
        assert downs[0].y == pytest.approx(472.5)
        assert downs[1].x == pytest.approx(742.5)
        assert downs[1].y == pytest.approx(472.5)
    finally:
        api.close()


def test_click_text_exact_falls_back_to_unique_partial_label():
    ocr_service = _FakeOcr([("1 ONE PLAYER", 200, 300, 180, 30)])
    backend = _Backend()
    api = _make_api(
        _config(seconds=60.0),
        backend=backend,
        ocr_service=ocr_service,
    )
    try:
        # find_text exact semantics miss because "1 ONE PLAYER" is one OCR
        # word; click_text exact=True falls back to the whole-word partial.
        result = api.click_text("ONE PLAYER")
        assert result == {
            "clicked": True,
            "text": "1 ONE PLAYER",
            "x": 200.0,
            "y": 300.0,
            "cx": 290.0,
            "cy": 315.0,
        }
        downs = [ev for ev in backend.events if ev.kind == "mouse_down"]
        assert len(downs) == 1
        # 290,315 frame pixels map to 435,472.5 on the 1920x1080 display.
        assert downs[0].x == pytest.approx(435.0)
        assert downs[0].y == pytest.approx(472.5)

        # wait_for_text exact=True keeps strict find_text semantics (no fallback).
        assert (
            api.wait_for_text(
                "ONE PLAYER", timeout_ms=20, poll_ms=5, exact=True
            )
            is None
        )
        assert api.wait_for_text(
            "ONE PLAYER", timeout_ms=20, poll_ms=5, exact=False
        )["text"] == "1 ONE PLAYER"
    finally:
        api.close()


@pytest.mark.parametrize(
    "lines",
    [
        # Same row but far apart (gap > 80px and > 2x line height).
        [("ONE", 100, 300, 40, 30), ("PLAYER", 600, 300, 80, 30)],
        # Horizontally close but on different rows.
        [("ONE", 400, 100, 60, 30), ("PLAYER", 470, 500, 120, 30)],
    ],
    ids=["far-gap", "different-row"],
)
def test_click_text_fuzzy_does_not_merge_non_adjacent_lines(lines):
    backend = _Backend()
    api = _make_api(
        _config(seconds=60.0),
        backend=backend,
        ocr_service=_FakeOcr(lines),
    )
    try:
        assert api.click_text("ONE PLAYER", exact=False) is None
        assert backend.events == []
    finally:
        api.close()


def test_click_text_fuzzy_ambiguous_matches_return_none():
    backend = _Backend()
    api = _make_api(
        _config(seconds=60.0),
        backend=backend,
        ocr_service=_FakeOcr(
            [
                ("ONE", 100, 200, 50, 30),
                ("PLAYER", 160, 200, 80, 30),
                ("ONE", 100, 500, 50, 30),
                ("PLAYER", 160, 500, 80, 30),
            ]
        ),
    )
    try:
        # Two separate merged phrases are ambiguous.
        assert api.click_text("ONE PLAYER", exact=False) is None
        assert backend.events == []
    finally:
        api.close()

    backend2 = _Backend()
    api2 = _make_api(
        _config(seconds=60.0),
        backend=backend2,
        ocr_service=_FakeOcr(
            [
                ("Play", 100, 100, 60, 30),
                ("Play", 600, 500, 60, 30),
            ]
        ),
    )
    try:
        # Duplicate single-line fuzzy labels are ambiguous.
        assert api2.click_text("play", exact=False) is None
        assert backend2.events == []
    finally:
        api2.close()


# --------------------------------------------- abnormal stop OCR diagnostics
class _AdvancingClock:
    """Fake clock whose every read advances time (for simulated loops)."""

    def __init__(self, step=3.0, start=0.0):
        self.t = float(start)
        self.step = float(step)

    def __call__(self):
        self.t += self.step
        return self.t

    def advance(self, dt):
        self.t += float(dt)


def test_zero_input_stall_aborts_and_attaches_visible_text():
    ocr_service = _FakeOcr(
        [
            ("PLAY", 100, 100, 80, 30),
            ("HOW TO PLAY", 80, 200, 200, 30),
        ]
    )
    cfg = _config(seconds=60.0)
    api = ControllerAPI(
        cfg,
        backend=_Backend(),
        capture=_Capture(),
        clock=_AdvancingClock(step=3.0),
        ocr_service=ocr_service,
    )
    code = (
        "def run(api):\n"
        "    for i in range(20):\n"
        "        api.grab()\n"
    )
    out = script_runner._run_script(code, cfg, api=api)
    api.close()
    assert out["ok"] is False
    assert out["status"] == "stopped"
    assert "no input sent" in out["error"]
    assert "menu/region" in out["error"]
    assert "visible text" in out["error"]
    assert out["visible_text"] == ["PLAY", "HOW TO PLAY"]
    assert out["target_lost"] is False
    json.dumps(out, allow_nan=False)


def test_zero_input_stall_threshold_config_and_disabled():
    clock = _Clock()
    api = _make_api(
        _config(seconds=60.0, zero_input_stall_s=5.0),
        clock=clock,
    )
    try:
        for _ in range(5):
            api.grab()
        clock.t = 5.0
        with pytest.raises(ControllerStopped, match="no input sent") as exc:
            api.grab()
        assert "5 frames" in str(exc.value)
        assert api._abnormal_stop is True
        assert api._stop_category == "stall"
    finally:
        api.close()

    # Disabled via zero_input_stall_s=0: long observation never aborts.
    clock2 = _Clock()
    api2 = _make_api(
        _config(seconds=1000.0, zero_input_stall_s=0.0),
        clock=clock2,
    )
    try:
        for _ in range(5):
            api2.grab()
        clock2.t = 500.0
        assert api2.grab().shape == (720, 1280, 3)
    finally:
        api2.close()


def test_abnormal_stop_attaches_capped_visible_text_and_target_lost():
    long_lines = [
        (f"Menu item {index} " + "x" * 60, 10.0, 10.0 + index * 20, 300.0, 15.0)
        for index in range(16)
    ]
    clock = _Clock()
    backend = _Backend()
    cfg = _config(seconds=60.0)
    api = ControllerAPI(
        cfg,
        backend=backend,
        capture=_Capture(),
        clock=clock,
        ocr_service=_FakeOcr(long_lines),
    )
    code = (
        "def run(api):\n"
        "    api.grab()\n"
        "    for i in range(6):\n"
        "        api.click(10, 10)\n"
    )
    out = script_runner._run_script(code, cfg, api=api)
    api.close()
    assert out["ok"] is False
    assert out["status"] == "stopped"
    assert "repeated click" in out["error"] and "(10,10)" in out["error"]
    assert isinstance(out["visible_text"], list)
    assert len(out["visible_text"]) == 12
    assert all(isinstance(line, str) and 0 < len(line) <= 40 for line in out["visible_text"])
    assert out["visible_text"][0].startswith("Menu item 0")
    assert out["target_lost"] is False
    json.dumps(out, allow_nan=False)

    # Closed target: target_lost flag set, reason in error text, no input.
    target_backend = _Backend()
    target_cfg = _config(seconds=5.0, target_pids=[555])
    target_api = ControllerAPI(
        target_cfg,
        backend=target_backend,
        capture=_Capture(),
        foreground_pid_fn=lambda: 555,
        pid_alive_fn=lambda pid: False,
        visible_window_fn=lambda pid: False,
    )
    closed_out = script_runner._run_script(
        "def run(api):\n    api.click(10, 10)\n", target_cfg, api=target_api
    )
    target_api.close()
    assert closed_out["status"] == "stopped"
    assert "target window closed" in closed_out["error"]
    assert closed_out["target_lost"] is True
    assert closed_out["visible_text"] == []
    assert target_backend.events == []
    json.dumps(closed_out, allow_nan=False)


# ------------------------------------------------------- worker outcome shape
class _FakeWorkerAPI:
    def __init__(self, config, *, state=None, event_cb=None, ocr_service=None):
        self.state = state if isinstance(state, dict) else {}
        self.logs = ["worker diag"]
        self.counts = {"frames": 1, "keys": 0, "mouse": 0}
        self._input_events = []
        self._checkpoints = []
        self.result_success = False
        self._abnormal_stop = True
        self._target_lost = False
        self._stop_category = "stall"

    def grab(self):
        raise ControllerStopped("controller stalled: test abnormal stop")

    def request_stop(self, reason="stopped by user"):
        pass

    def _release_all_input(self):
        pass

    def stats(self):
        return {"frames": 1}

    def close(self):
        pass

    def _visible_text_diagnostics(self):
        return ["Play Again", "x" * 100]


def test_find_playfield_finds_central_canvas_not_taskbar_or_chrome():
    import numpy as np

    assert "find_playfield" in script_runner._PUBLIC_API_ATTRS
    frame = np.full((720, 1280, 3), (232, 232, 232), dtype=np.uint8)
    # Top browser chrome bar (full width, touches top edge).
    frame[0:70, :] = (78, 82, 90)
    # Bottom full-width Windows taskbar (touches bottom edge).
    frame[680:720, :] = (24, 24, 28)
    # Central black Pong-style canvas 540x380: bbox (370,170)-(910,550).
    frame[170:550, 370:910] = (0, 0, 0)
    # Small dark ad/text blobs on the page (below min_area_frac).
    frame[150:230, 980:1120] = (12, 12, 12)
    frame[560:620, 80:230] = (12, 12, 12)

    api = _make_api(_config(seconds=10.0))
    try:
        result = api.find_playfield(frame=frame)
    finally:
        api.close()
    assert result is not None
    assert result["bbox"] == (370, 170, 910, 550)
    assert (result["x0"], result["y0"], result["x1"], result["y1"]) == (
        370,
        170,
        910,
        550,
    )
    assert result["width"] == 540
    assert result["height"] == 380
    assert result["center"] == pytest.approx((640.0, 360.0))
    assert result["area"] == pytest.approx(540 * 380)
    assert result["fill"] == pytest.approx(1.0, abs=0.02)
    assert max(result["rgb"]) <= 5
    json.dumps(result, allow_nan=False)


def test_find_playfield_returns_none_for_flat_frame():
    import numpy as np

    api = _make_api(_config(seconds=10.0))
    try:
        black = np.zeros((720, 1280, 3), dtype=np.uint8)
        assert api.find_playfield(frame=black) is None
        white = np.full((720, 1280, 3), (240, 240, 240), dtype=np.uint8)
        assert api.find_playfield(frame=white) is None
    finally:
        api.close()


def test_find_playfield_rejects_low_fill_split_dark_region():
    import numpy as np

    frame = np.full((720, 1280, 3), (230, 230, 230), dtype=np.uint8)
    # One connected dark grid: bbox 600x400 (240000 px) but only ~40%
    # filled, below min_fill=0.55. Light cells inside are far too small to
    # qualify and the outer background touches screen edges.
    x0, y0, x1, y1, line = 340, 160, 940, 560, 12
    for gx in range(x0, x1, 60):
        frame[y0:y1, gx:min(gx + line, x1)] = (0, 0, 0)
    frame[y0:y1, x1 - line:x1] = (0, 0, 0)
    for gy in range(y0, y1, 60):
        frame[gy:min(gy + line, y1), x0:x1] = (0, 0, 0)
    frame[y1 - line:y1, x0:x1] = (0, 0, 0)

    api = _make_api(_config(seconds=10.0))
    try:
        assert api.find_playfield(frame=frame) is None
        # Lowering min_fill explicitly can accept the same component.
        low_fill = api.find_playfield(frame=frame, min_fill=0.25)
        assert low_fill is not None
        assert low_fill["bbox"] == (x0, y0, x1, y1)
        assert 0.25 <= low_fill["fill"] < 0.55
    finally:
        api.close()


def _synthetic_checkerboard_frame(board=(357,167,912,658), cols=17, rows=15, outer=None):
    import numpy as np

    frame = np.full((720, 1280, 3), (232, 232, 236), dtype=np.uint8)
    frame[0:70, :] = (78, 82, 90)
    frame[680:720, :] = (24, 24, 28)
    if outer is not None:
        ox0, oy0, ox1, oy1 = outer
        frame[oy0:oy1, ox0:ox1] = (47, 62, 23)
    x0, y0, x1, y1 = board
    cw = (x1 - x0) / float(cols)
    ch = (y1 - y0) / float(rows)
    for r in range(rows):
        for c in range(cols):
            color = (163, 209, 74) if (r + c) % 2 == 0 else (169, 215, 81)
            frame[
                int(y0 + r * ch):int(y0 + (r + 1) * ch),
                int(x0 + c * cw):int(x0 + (c + 1) * cw),
            ] = color
    return frame


def test_find_board_grid_locates_active_checkerboard_and_reports_grid():
    frame = _synthetic_checkerboard_frame()
    api = _make_api(_config(seconds=10.0))
    try:
        assert "find_board_grid" in script_runner._PUBLIC_API_ATTRS
        result = api.find_board_grid(frame=frame)
    finally:
        api.close()
    assert result is not None
    assert result["cols"] == 17 and result["rows"] == 15
    assert result["bbox"] == (357, 167, 912, 658)
    assert result["rect"] == result["bbox"]
    assert (result["x0"], result["y0"], result["x1"], result["y1"]) == (357, 167, 912, 658)
    assert result["width"] == 555 and result["height"] == 491
    assert result["cell_w"] == pytest.approx(555 / 17.0, abs=0.5)
    assert result["cell_h"] == pytest.approx(491 / 15.0, abs=0.5)
    assert result["confidence"] > 0.5
    assert result["source"] in ("playfield", "component")
    json.dumps(result, allow_nan=False)


def test_find_board_grid_finds_inner_board_inside_outer_panel():
    # Outer game panel exists; the bright checkerboard board is inset inside it.
    frame = _synthetic_checkerboard_frame(
        board=(410, 210, 880, 620), cols=12, rows=10, outer=(320, 90, 960, 660)
    )
    api = _make_api(_config(seconds=10.0))
    try:
        result = api.find_board_grid(frame=frame)
    finally:
        api.close()
    assert result is not None
    assert result["cols"] == 12 and result["rows"] == 10
    assert result["bbox"] == (410, 210, 880, 620)


def test_find_board_grid_rejects_menu_card_without_grid():
    import numpy as np

    frame = np.full((720, 1280, 3), (47, 62, 23), dtype=np.uint8)
    frame[0:70, :] = (78, 82, 90)
    frame[680:720, :] = (24, 24, 28)
    # Solid blue menu card (no periodic grid) covers the center.
    frame[150:430, 500:780] = (78, 194, 251)
    frame[440:500, 500:780] = (17, 85, 204)
    api = _make_api(_config(seconds=10.0))
    try:
        assert api.find_board_grid(frame=frame) is None
    finally:
        api.close()


def test_find_buttons_locates_menu_buttons_and_rejects_large_card():
    import numpy as np

    frame = np.full((720, 1280, 3), (240, 240, 244), dtype=np.uint8)
    frame[0:70, :] = (78, 82, 90)
    frame[680:720, :] = (24, 24, 28)
    # Large blue menu card/panel must not be returned as a button.
    frame[120:400, 400:880] = (78, 194, 251)
    # Two wide blue buttons below it.
    frame[450:480, 420:700] = (17, 85, 204)
    frame[500:530, 420:720] = (17, 85, 204)
    api = _make_api(_config(seconds=10.0))
    try:
        assert "find_buttons" in script_runner._PUBLIC_API_ATTRS
        buttons = api.find_buttons(frame=frame)
    finally:
        api.close()
    assert len(buttons) >= 2
    play, settings = buttons[0], buttons[1]
    assert play["bbox"] == (420, 450, 700, 480)
    assert play["center"] == pytest.approx((560.0, 465.0))
    assert settings["bbox"] == (420, 500, 720, 530)
    assert all(b["bbox"] != (400, 120, 880, 400) for b in buttons)
    assert (play["x"], play["y"], play["w"], play["h"]) == (420, 450, 280, 30)
    assert play["width"] == 280 and play["height"] == 30
    json.dumps(buttons, allow_nan=False)


def test_find_buttons_ranks_labeled_wide_buttons_ahead_of_uniform_preview_strip():
    import numpy as np

    frame = np.full((720, 1280, 3), (41, 55, 20), dtype=np.uint8)
    # Bright uniform preview strip above the menu buttons (no label/icon).
    frame[392:456, 516:765] = (167, 217, 72)
    # Real buttons: colored bars with bright label pixels (fill ~0.94).
    frame[465:504, 516:716] = (17, 85, 204)
    frame[478:492, 590:642] = (245, 245, 245)
    frame[514:553, 516:765] = (17, 85, 204)
    frame[527:541, 600:690] = (245, 245, 245)
    api = _make_api(_config(seconds=10.0))
    try:
        buttons = api.find_buttons(frame=frame)
    finally:
        api.close()
    assert buttons[0]["bbox"] == (516, 465, 716, 504)
    assert buttons[1]["bbox"] == (516, 514, 765, 553)
    assert all(b["bbox"] != (516, 392, 765, 456) for b in buttons)
    # Solid synthetic buttons (no label/icon) remain as a fallback.
    solid = np.full((720, 1280, 3), (240, 240, 244), dtype=np.uint8)
    solid[450:480, 420:700] = (17, 85, 204)
    solid[500:530, 420:720] = (17, 85, 204)
    api = _make_api(_config(seconds=10.0))
    try:
        plain = api.find_buttons(frame=solid)
    finally:
        api.close()
    assert [b["bbox"] for b in plain[:2]] == [(420, 450, 700, 480), (420, 500, 720, 530)]


def test_find_board_grid_caches_rect_and_fails_fast_on_menu():
    import numpy as np
    from pathlib import Path

    path = Path(__file__).resolve().parent / "assets" / "snake_board_native_17x15.png"
    active = np.asarray(Image.open(path).convert("RGB"))
    api = _make_api(_config(seconds=10.0))
    try:
        first = api.find_board_grid(frame=active)
        assert first is not None
        assert (first["cols"], first["rows"]) == (17, 15)
        again = api.find_board_grid(frame=active)
        assert again is not None
        assert again["source"] == "cached"
        time.sleep(0.31)  # pass the 300ms cached-grid validation throttle
        menu = (active * 0.30).astype(np.uint8)
        # A blue menu card + buttons covering the center breaks the grid.
        menu[120:430, 210:535] = (78, 194, 251)
        menu[450:490, 210:500] = (17, 85, 204)
        menu[505:545, 210:500] = (17, 85, 204)
        assert api.find_board_grid(frame=menu) is None
        time.sleep(0.31)
        restored = api.find_board_grid(frame=active)
        assert restored is not None
        assert restored["source"] == "cached"
    finally:
        api.close()


def test_auto_game_menu_clicks_primary_button_after_active_board_is_lost():
    import numpy as np

    active = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Active checkerboard: 17x15 over a 510x450 rect.
    for r in range(15):
        for c in range(17):
            color = (163, 209, 74) if (r + c) % 2 == 0 else (146, 195, 70)
            active[180 + r * 30:180 + (r + 1) * 30, 385 + c * 30:385 + (c + 1) * 30] = color
    menu = np.full((720, 1280, 3), (41, 55, 20), dtype=np.uint8)
    menu[392:456, 516:765] = (167, 217, 72)  # uniform preview strip
    menu[465:504, 516:716] = (17, 85, 204)  # Play
    menu[478:492, 590:642] = (245, 245, 245)
    menu[514:553, 516:765] = (17, 85, 204)  # Settings
    menu[527:541, 600:690] = (245, 245, 245)

    frames = iter([menu, menu, menu, active])

    class SeqCapture(_Capture):
        def grab_fresh(self, display, max_edge=0):
            try:
                arr = next(frames)
            except StopIteration:
                arr = active
            return Image.fromarray(arr, "RGB")

    backend = _Backend()
    api = _make_api(
        _config(seconds=10.0, auto_game_menu=True),
        backend=backend,
        capture=SeqCapture(),
        sleep_fn=lambda seconds: None,
    )
    try:
        first = api.find_board_grid(frame=active)
        assert first is not None
        api.grab()  # first menu frame records the stable-button candidate
        time.sleep(0.31)
        frame = api.grab()  # second identical check clicks Play
        assert frame.shape == (720, 1280, 3)
    finally:
        api.close()
    assert any("auto_menu_restart" in line for line in api.logs)
    assert any("(616,484)" in line for line in api.logs)
    assert backend.events, "auto menu recovery should click the primary button"


def test_menu_grid_is_not_cached_and_airdrive_top_ui_is_ignored():
    import numpy as np

    menu = np.full((720, 1280, 3), (41, 55, 20), dtype=np.uint8)
    # AirDrive's own top-center orb/capsule controls (wide + labeled).
    menu[40:74, 500:660] = (17, 85, 204)
    menu[48:62, 550:610] = (245, 245, 245)
    menu[40:74, 760:920] = (17, 85, 204)
    menu[48:62, 805:875] = (245, 245, 245)
    menu[392:456, 516:765] = (167, 217, 72)  # uniform preview strip
    menu[465:504, 516:716] = (17, 85, 204)  # Play
    menu[478:492, 590:642] = (245, 245, 245)
    menu[514:553, 516:765] = (17, 85, 204)  # Settings
    menu[527:541, 600:690] = (245, 245, 245)

    # An unseen dimmed menu backdrop is never returned/cached as a board.
    api = _make_api(_config(seconds=10.0, auto_game_menu=True))
    try:
        assert api.find_board_grid(frame=menu) is None
        assert api._last_board_grid is None
    finally:
        api.close()

    class SeqCapture(_Capture):
        def grab_fresh(self, display, max_edge=0):
            return Image.fromarray(menu, "RGB")

    backend = _Backend()
    api = _make_api(
        _config(seconds=10.0, auto_game_menu=True),
        backend=backend,
        capture=SeqCapture(),
        sleep_fn=lambda seconds: None,
    )
    try:
        api.grab()
    finally:
        api.close()
    assert any("auto_menu_start" in line for line in api.logs)
    assert any("(616,484)" in line for line in api.logs)
    assert not any("(580,57)" in line or "(840,57)" in line for line in api.logs)
    assert any(ev.kind == "mouse_down" for ev in backend.events)


def test_cached_board_rejects_dimmed_menu_and_never_clicks_own_ui():
    import numpy as np

    active = np.zeros((720, 1280, 3), dtype=np.uint8)
    for r in range(15):
        for c in range(17):
            color = (163, 209, 74) if (r + c) % 2 == 0 else (146, 195, 70)
            active[180 + r * 30:180 + (r + 1) * 30, 385 + c * 30:385 + (c + 1) * 30] = color
    menu = (active * 0.30).astype(np.uint8)
    # AirDrive top-center own controls.
    menu[40:74, 500:660] = (17, 85, 204)
    menu[48:62, 550:610] = (245, 245, 245)
    menu[40:74, 760:920] = (17, 85, 204)
    menu[48:62, 805:875] = (245, 245, 245)
    # Clipped preview card + stacked game menu buttons inside the board rect.
    menu[180:430, 516:765] = (78, 194, 251)
    menu[465:504, 516:716] = (17, 85, 204)
    menu[478:492, 590:642] = (245, 245, 245)
    menu[514:553, 516:765] = (17, 85, 204)
    menu[527:541, 600:690] = (245, 245, 245)

    class SeqCapture(_Capture):
        def grab_fresh(self, display, max_edge=0):
            return Image.fromarray(menu, "RGB")

    backend = _Backend()
    api = _make_api(
        _config(seconds=10.0, auto_game_menu=True),
        backend=backend,
        capture=SeqCapture(),
        sleep_fn=lambda seconds: None,
    )
    try:
        assert api.find_board_grid(frame=active) is not None
        api.grab()  # candidate confirmation frame
        time.sleep(0.31)
        api.grab()  # stable menu -> click Play
    finally:
        api.close()
    assert any("auto_menu_restart" in line for line in api.logs)
    assert any("(616,484)" in line for line in api.logs)
    assert not any("(580,57)" in line or "(840,57)" in line for line in api.logs)
    assert backend.events


def test_next_frame_pair_unpack_is_repaired_before_execution():
    code = (
        "def run(api):\n"
        "    frame, changed = api.next_frame(timeout_ms=1)\n"
        "    return str(int(frame.shape[0])) + '|' + str(bool(changed))\n"
    )
    normalized = script_runner.validate_controller_code(code)
    assert "frame = api.next_frame(timeout_ms=1)" in normalized
    assert "changed = True" in normalized
    cfg = _config(seconds=10.0)
    api = _make_api(cfg)
    try:
        out = script_runner._run_script(code, cfg, api=api)
    finally:
        api.close()
    assert out["ok"] is True, out
    assert out["status"] == "done"
    assert out["result"] == "720|True"


def test_primary_play_skips_preview_illustration_and_own_window(monkeypatch):
    import numpy as np

    frame = np.full((720, 1280, 3), (41, 55, 20), dtype=np.uint8)
    # Isolated blue illustration at y~366 (used to outrank Play).
    frame[350:382, 560:690] = (17, 85, 204)
    frame[360:372, 640:668] = (245, 245, 245)
    # Tightly stacked menu buttons: Play + Settings.
    frame[465:504, 516:716] = (17, 85, 204)
    frame[478:492, 590:642] = (245, 245, 245)
    frame[514:553, 516:765] = (17, 85, 204)
    frame[527:541, 600:690] = (245, 245, 245)
    api = _make_api(_config(seconds=10.0))
    try:
        pick = api._primary_play_button(frame)
        assert pick is not None
        assert pick["bbox"] == (516, 465, 716, 504)
    finally:
        api.close()

    # Own-window geometry is rejected even below the top-20% heuristic.
    orb = np.full((720, 1280, 3), (41, 55, 20), dtype=np.uint8)
    orb[160:200, 470:650] = (17, 85, 204)
    orb[172:188, 520:600] = (245, 245, 245)
    orb[465:504, 516:716] = (17, 85, 204)
    orb[478:492, 590:642] = (245, 245, 245)
    monkeypatch.setattr(
        script_runner,
        "point_is_own_window",
        lambda gx, gy, pid: gy < 300,
    )
    api = _make_api(_config(seconds=10.0, owner_pid=4242))
    try:
        pick = api._primary_play_button(orb)
        assert pick is not None
        assert pick["bbox"] == (516, 465, 716, 504)
    finally:
        api.close()


def test_start_game_clicks_topmost_labeled_primary_button():
    import numpy as np

    frame = np.full((720, 1280, 3), (41, 55, 20), dtype=np.uint8)
    frame[392:456, 516:765] = (167, 217, 72)
    frame[465:504, 516:716] = (17, 85, 204)
    frame[478:492, 590:642] = (245, 245, 245)
    frame[514:553, 516:765] = (17, 85, 204)
    frame[527:541, 600:690] = (245, 245, 245)
    api = _make_api(_config(seconds=10.0))
    try:
        assert "start_game" in script_runner._PUBLIC_API_ATTRS
        result = api.start_game(frame=frame, region=(370, 106, 911, 648))
    finally:
        api.close()
    assert result["clicked"] is True
    assert result["method"] == "button"
    assert result["cx"] == pytest.approx(616.0)
    assert result["cy"] == pytest.approx(484.5)
    json.dumps(result, allow_nan=False)


def test_blob_returns_include_xywh_aliases_only_in_controller_api():
    import numpy as np

    from airdrive import vision_kit

    frame = np.zeros((60, 80, 3), dtype=np.uint8)
    frame[20:40, 30:60] = (200, 30, 40)  # 30x20 blob at bbox (30,20,60,40)
    api = _make_api(_config(seconds=10.0))
    try:
        mask = api.color_mask(frame, (200, 30, 40), tol=2)
        comps = api.components(mask, min_area=4)
        assert len(comps) == 1
        blob = comps[0]
        for key in (
            "area",
            "center",
            "bbox",
            "width",
            "height",
            "x",
            "y",
            "w",
            "h",
        ):
            assert key in blob
        assert blob["bbox"] == (30, 20, 60, 40)
        assert blob["width"] == 30 and blob["height"] == 20
        assert (blob["x"], blob["y"], blob["w"], blob["h"]) == (30, 20, 30, 20)
        assert blob["x"] == blob["bbox"][0] and blob["y"] == blob["bbox"][1]
        assert blob["w"] == blob["width"] and blob["h"] == blob["height"]

        found = api.find_color(frame, (200, 30, 40), tol=2, min_area=4)
        assert found is not None
        assert (found["x"], found["y"], found["w"], found["h"]) == (30, 20, 30, 20)
        assert found["area"] == 600

        all_blobs = api.find_all_color(frame, (200, 30, 40), tol=2, min_area=4)
        assert all_blobs
        assert (all_blobs[0]["x"], all_blobs[0]["y"], all_blobs[0]["w"], all_blobs[0]["h"]) == (
            30,
            20,
            30,
            20,
        )

        moved = api.motion_components(
            np.zeros_like(frame), frame, threshold=24, min_area=4
        )
        assert moved
        assert (moved[0]["x"], moved[0]["y"], moved[0]["w"], moved[0]["h"]) == (
            30,
            20,
            30,
            20,
        )

        # vision_kit itself stays unchanged (aliases only on ControllerAPI).
        raw = vision_kit.connected_components(mask, min_area=4)
        assert "x" not in raw[0] and "y" not in raw[0]
        assert "w" not in raw[0] and "h" not in raw[0]

        json.dumps(comps, allow_nan=False)
        json.dumps(all_blobs, allow_nan=False)
        json.dumps(moved, allow_nan=False)
    finally:
        api.close()


def test_controller_can_import_re_and_use_readonly_regex_helpers():
    code = (
        "import re\n"
        "def run(api):\n"
        "    text = 'Turn 3: ONE PLAYER'\n"
        "    nums = re.findall(r'\\d+', text)\n"
        "    subbed = re.sub(r'\\s+', ' ', text)\n"
        "    pat = re.compile(r'one player', re.IGNORECASE)\n"
        "    m = pat.search(text)\n"
        "    from re import findall as rx_findall\n"
        "    from re import compile as rx_compile\n"
        "    pat2 = rx_compile(r'player', re.IGNORECASE)\n"
        "    return (\n"
        "        str(nums)\n"
        "        + '|' + subbed\n"
        "        + '|' + str(m.group(0))\n"
        "        + '|' + str(rx_findall(r'Turn', text))\n"
        "        + '|' + pat2.pattern\n"
        "    )\n"
    )
    assert script_runner.validate_controller_code(code) == code
    cfg = _config(seconds=10.0)
    api = _make_api(cfg)
    try:
        out = script_runner._run_script(code, cfg, api=api)
    finally:
        api.close()
    assert out["ok"] is True, out
    assert out["status"] == "done"
    assert out["result"] == "['3']|Turn 3: ONE PLAYER|ONE PLAYER|['Turn']|player"

    # Unsafe/private re attributes remain blocked by validation/sandbox.
    with pytest.raises(script_runner.ControllerValidationError):
        script_runner.validate_controller_code(
            "import re\ndef run(api):\n    return re.__dict__\n"
        )
    with pytest.raises(script_runner.ControllerValidationError):
        script_runner.validate_controller_code(
            "from re import *\ndef run(api):\n    pass\n"
        )
    with pytest.raises(script_runner.ControllerValidationError):
        script_runner.validate_controller_code(
            "from re import purge\ndef run(api):\n    purge()\n"
        )


def test_worker_result_includes_visible_text_and_is_json_safe(monkeypatch):
    records = []
    monkeypatch.setattr(
        controller_worker, "_send", lambda record: records.append(record)
    )
    monkeypatch.setattr(controller_worker, "ControllerAPI", _FakeWorkerAPI)

    worker = controller_worker.ControllerWorker()
    code = "def run(api):\n    api.grab()\n"
    worker._run_one({"id": "r1", "code": code, "config": {}})
    results = [rec for rec in records if rec.get("type") == "result"]
    assert len(results) == 1
    result = results[-1]
    assert result["status"] == "stopped"
    assert "controller stalled" in result["error"]
    assert result["visible_text"] == ["Play Again", "x" * 40]
    assert result["target_lost"] is False
    json.dumps(result, allow_nan=False)

    # Early validation failures keep the same result shape.
    records.clear()
    worker._run_one({"id": "r2", "code": "import os\ndef run(api): pass\n", "config": {}})
    early = [rec for rec in records if rec.get("type") == "result"][-1]
    assert early["status"] == "error"
    assert early["visible_text"] == []
    assert early["target_lost"] is False
    json.dumps(early, allow_nan=False)
