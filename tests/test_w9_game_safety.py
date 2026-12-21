"""Game routing + game-browser target-loss safety (W9)."""
from __future__ import annotations

import asyncio
import json
import threading

import pytest

from airdrive import fastpath
from airdrive.core.safety import KillSwitch
from airdrive.engine import AirDriveEngine
from airdrive.pi_tools import _ControllerCancel, _is_shell_overlay


# ------------------------------------------------------------------ routing
@pytest.mark.parametrize(
    "text,last_game,game,score",
    [
        ("play it, win the ai", "pong", "pong", None),
        ("play it and win", "pong", "pong", None),
        ("play it again, beat the computer", "pong", "pong", None),
        ("играй в нее и выиграй", "pong", "pong", None),
        ("play it until score 20", "pong", "pong", 20),
    ],
)
def test_play_it_with_extra_goal_uses_remembered_game(text, last_game, game, score):
    parsed = fastpath.parse_local(
        text, platform="windows", app="chrome", last_game=last_game
    )
    assert parsed is not None, text
    assert parsed.kind == "game"
    assert parsed.action == "play"
    assert parsed.text == game
    assert parsed.target_score == score
    assert parsed.raw == text


@pytest.mark.parametrize(
    "text,game",
    [
        ("pong", "pong"),
        ("2048", "2048"),
        ("snake", "snake"),
        ("змейка", "snake"),
    ],
)
def test_bare_known_game_name_starts_play(text, game):
    parsed = fastpath.parse_local(text, platform="windows", app="chrome")
    assert parsed is not None
    assert parsed.kind == "game"
    assert parsed.action == "play"
    assert parsed.text == game


def test_unknown_bare_word_is_not_hijacked_as_game():
    assert fastpath.parse_local("pongz", platform="windows", app="chrome") is None


def test_play_it_without_context_stays_context_only():
    parsed = fastpath.parse_local("play it", platform="windows", app="chrome")
    assert parsed is not None
    assert parsed.kind == "game" and parsed.action == "play" and parsed.text == ""


# ------------------------------------------------------------------ cancellation
class _FakeKillSwitch:
    def __init__(self) -> None:
        self.stopped = False
        self.reasons: list[str] = []

    def trigger(self, reason: str = "") -> None:
        self.stopped = True
        self.reasons.append(reason)


class _FakeHarness:
    def __init__(self, ctx: dict) -> None:
        self._ctx = ctx
        self.interrupted: list[str] = []

    def _game_ctx(self):
        return self._ctx

    def interrupt(self, reason: str = "") -> None:
        self.interrupted.append(reason)


class _FakeSession:
    def __init__(self, *, running: bool = True) -> None:
        self.running = running
        self.pid = 0


def _engine(tmp_path) -> AirDriveEngine:
    class _Bridge:
        pass

    engine = AirDriveEngine(_Bridge(), mode="drive")
    engine._shutdown_requested = False
    engine._pending_game_open_task = None
    engine._shared_game_browser = None
    engine._logs: list[str] = []
    engine._states: list[tuple[str, str]] = []
    engine._log = lambda msg: engine._logs.append(str(msg))
    engine._set_state = lambda state, detail="": engine._states.append((state, detail))
    return engine


def test_shell_overlay_detection_recognizes_notification_flyouts_only():
    assert _is_shell_overlay({"app": "ShellExperienceHost", "title": "Notification Center"})
    assert _is_shell_overlay({"app": "SearchHost.exe"})
    assert not _is_shell_overlay({"app": "chrome", "title": "Pong Game"})
    assert not _is_shell_overlay({"app": "Code", "title": "script_runner.py"})


def test_controller_cancel_predicate_checks_killswitch_steer_and_shutdown():
    engine = _engine(None)
    kill = KillSwitch()
    steer = threading.Event()
    cancel = _ControllerCancel(steer, kill, engine)
    assert cancel.is_set() is False
    steer.set()
    assert cancel.is_set() is True
    steer.clear()
    assert cancel.is_set() is False
    kill.trigger("user stop")
    assert cancel.is_set() is True


def test_game_target_watcher_aborts_when_browser_closes(tmp_path, monkeypatch):
    from airdrive import game_launcher

    async def go():
        engine = _engine(tmp_path)
        session = _FakeSession(running=True)
        monkeypatch.setattr(game_launcher, "get_shared_session", lambda: session)
        kill = _FakeKillSwitch()
        ctx = {"game": "pong", "url": "https://ponggame.org/", "backend": "cdp", "open_pending": False}
        harness = _FakeHarness(ctx)
        task = asyncio.create_task(engine._watch_game_target(harness, kill, ctx))
        await asyncio.sleep(0.45)
        assert not task.done(), "watcher must not abort while browser is alive"
        session.running = False
        await asyncio.wait_for(task, timeout=2.5)
        assert kill.stopped is True
        assert "closed" in kill.reasons[-1].lower()
        assert harness.interrupted and "closed" in harness.interrupted[-1].lower()
        assert any("game target lost" in line for line in engine._logs)

    asyncio.run(go())


def test_game_target_watcher_waits_while_game_page_is_still_opening(tmp_path, monkeypatch):
    from airdrive import game_launcher

    async def go():
        engine = _engine(tmp_path)
        session = _FakeSession(running=False)
        monkeypatch.setattr(game_launcher, "get_shared_session", lambda: session)
        kill = _FakeKillSwitch()
        ctx = {"game": "pong", "url": "https://ponggame.org/", "backend": "", "open_pending": True}
        harness = _FakeHarness(ctx)
        task = asyncio.create_task(engine._watch_game_target(harness, kill, ctx))
        await asyncio.sleep(0.4)
        assert not task.done()
        # Page open finishes; the shared browser is now live.
        session.running = True
        ctx["open_pending"] = False
        ctx["backend"] = "cdp"
        await asyncio.sleep(0.4)
        assert not task.done() and not kill.stopped
        # User closes it: watcher must stop the task promptly.
        session.running = False
        await asyncio.wait_for(task, timeout=2.5)
        assert kill.stopped is True
        assert not task.cancelled()

    asyncio.run(go())
