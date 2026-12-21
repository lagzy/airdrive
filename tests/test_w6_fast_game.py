"""Wave 6 instant web-game routing: local parser, launcher, engine handoff."""
from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

import airdrive.engine as engine_mod
import airdrive.fastpath as fastpath
from airdrive import game_launcher, script_runner
from airdrive.core.capture.displays import DisplayGeometry
from airdrive.core.clock import SessionClock
from airdrive.engine import AirDriveEngine, LocalOutcome


SNAKE_URL = "https://www.google.com/fbx?fbx=snake_arcade"
GAME_2048_URL = game_launcher.GAME_CATALOG["2048"]


# ------------------------------------------------------------------ parsing
@pytest.mark.parametrize(
    ("text", "action", "game", "score"),
    [
        ("play snake", "play", "snake", None),
        ("play snake please", "play", "snake", None),
        ("open web snake game", "open", "snake", None),
        ("open browser snake game", "open", "snake", None),
        ("open snake", "open", "snake", None),
        ("open snake in browser", "open", "snake", None),
        ("open frogger game", "open", "frogger", None),
        ("play frogger game", "play", "frogger", None),
        ("открой в браузере игру змейка", "open", "snake", None),
        ("открой игру змейку в браузере", "open", "snake", None),
        ("открой браузер и запусти игру змейка", "open", "snake", None),
        ("open browser and start snake game", "open", "snake", None),
        ("запусти в браузере игру змейка", "open", "snake", None),
        ("открой браузер и запусти игру змейку пока не набери 10 очков", "open", "snake", 10),
        ("запусти змейку", "open", "snake", None),
        ("поиграй в змейку", "play", "snake", None),
        ("играй в шахматы", "play", "chess", None),
        ("открой тетрис", "open", "tetris", None),
        ("play 2048", "play", "2048", None),
        ("play pacman and clear the level", "play", "pacman", None),
        ("play pacman", "play", "pacman", None),
        ("play doom e1m1", "play", "doom", None),
        ("open doom and clear level 1", "play", "doom", None),
        ("play 2048 and beat it", "play", "2048", None),
        ("clear pacman level", "play", "pacman", None),
        ("play the game of chess with me", "play", "chess", None),
        ("play snake until score 20", "play", "snake", 20),
        ("play snake to 30 points", "play", "snake", 30),
        ("play snake until score is twenty five", "play", "snake", 25),
        ("открой игру змейку в браузере пока не набери 15 очков", "open", "snake", 15),
        ("open frogger game", "open", "frogger", None),
    ],
)
def test_parse_local_game_english_russian(text, action, game, score):
    parsed = fastpath.parse_local(text, platform="windows", app="chrome")
    assert parsed is not None, text
    assert parsed.kind == "game"
    assert parsed.action == action
    assert parsed.text == game
    assert parsed.target_score == score


@pytest.mark.parametrize(
    ("text", "score"),
    [
        ("play it", None),
        ("play it again", None),
        ("play it until score 20", 20),
        ("play it until score is 20", 20),
        ("играй пока счёт не 20", 20),
        ("играй до 20 очков", 20),
        ("играй пока не наберёшь двадцать очков", 20),
    ],
)
def test_parse_local_contextual_play_it_uses_last_game(text, score):
    parsed = fastpath.parse_local(
        text, platform="windows", app="chrome", last_game="snake"
    )
    assert parsed is not None, text
    assert parsed.kind == "game"
    assert parsed.action == "play"
    assert parsed.text == "snake"
    assert parsed.target_score == score


def test_play_it_without_remembered_game_is_context_only():
    parsed = fastpath.parse_local("play it", platform="windows", app="chrome")
    assert parsed is not None
    assert parsed.kind == "game" and parsed.action == "play" and parsed.text == ""


@pytest.mark.parametrize(
    "text",
    [
        "play music",
        "play video in browser",
        "open browser",
        "open chrome",
        "play",
        "open game",
        "играй в музыку",
    ],
)
def test_game_parser_does_not_hijack_other_commands(text):
    parsed = fastpath.parse_local(text, platform="windows", app="chrome")
    if text in ("open chrome", "open browser"):
        # Existing instant open behavior is preserved.
        assert parsed is not None and parsed.kind == "instant"
        assert parsed.intent.kind == "open"
    else:
        assert parsed is None or parsed.kind != "game", text


# ------------------------------------------------------------------ launcher
def test_game_catalog_urls_and_aliases():
    assert game_launcher.game_url("snake") == SNAKE_URL
    assert game_launcher.game_url("змейка") == SNAKE_URL
    assert game_launcher.game_url("змейку") == SNAKE_URL
    assert game_launcher.game_url("open web snake game") == SNAKE_URL
    assert game_launcher.game_url("2048") == game_launcher.GAME_CATALOG["2048"]
    assert game_launcher.game_url("тетрис") == game_launcher.GAME_CATALOG["tetris"]
    assert game_launcher.game_url("понг") == game_launcher.GAME_CATALOG["pong"]
    assert game_launcher.game_url("арканоид") == game_launcher.GAME_CATALOG["breakout"]
    for key in ("snake", "2048", "tetris", "pong", "breakout"):
        assert game_launcher.is_known_game(key)
    assert not game_launcher.is_known_game("frogger")


def test_unknown_game_falls_back_to_google_search_url():
    url = game_launcher.game_url("frogger")
    assert url.startswith("https://www.google.com/search?q=")
    assert "frogger" in url
    assert game_launcher.game_url("super mario game") != game_launcher.game_url("frogger")
    assert "super+mario" in game_launcher.game_url("super mario game")


def test_canonical_game_strips_browser_and_game_words():
    assert game_launcher.canonical_game("open browser snake game") == "snake"
    assert game_launcher.canonical_game("открой игру змейку в браузере") == "snake"
    assert game_launcher.canonical_game("открой браузер и запусти игру змейка") == "snake"
    assert game_launcher.canonical_game("open browser and start snake game") == "snake"
    assert game_launcher.canonical_game("запусти в браузере игру змейка") == "snake"
    assert game_launcher.canonical_game("browser") == ""
    assert game_launcher.canonical_game("call of duty game") == "call of duty"


def test_game_launcher_has_no_hardcoded_controller_solver():
    assert not hasattr(game_launcher, "controller_code")
    assert not hasattr(game_launcher, "PLAY_SECONDS")
    assert not hasattr(game_launcher, "PLAY_SECONDS_TARGET")
    assert not hasattr(game_launcher, "START_SECONDS")


def test_find_play_button_matches_english_and_russian():
    elements = [
        {"ref": "b1", "tag": "a", "text": "Settings"},
        {"ref": "b2", "tag": "button", "text": "Настройки"},
        {"ref": "b3", "tag": "button", "text": "Играть"},
        {"ref": "b4", "tag": "button", "text": "Play"},
    ]
    assert game_launcher.find_play_button(elements)["ref"] == "b3"
    assert game_launcher.find_play_button(elements[:1]) is None
    disabled = [{"ref": "b9", "tag": "button", "text": "Play", "disabled": True}]
    assert game_launcher.find_play_button(disabled) is None


class _FakeSession:
    def __init__(self) -> None:
        self.running = False
        self.url = ""
        self.opened: list[tuple[str, bool]] = []
        self.clicked: list[tuple[str, bool]] = []
        self.ensured = 0
        self.focused = 0
        self.closed = False
        self.elements = [
            {"ref": "b3", "tag": "button", "text": "Играть", "disabled": False}
        ]

    def ensure_launched(self):
        self.ensured += 1
        self.running = True
        return {"running": True}

    def bring_to_front(self):
        self.focused += 1
        return True

    def open(self, url, *, include_image=True):
        self.opened.append((url, include_image))
        self.running = True
        self.url = url
        return {"title": "Змейка", "url": url, "elements": list(self.elements)}

    def observe(self, *, include_image=True):
        return {"title": "Змейка", "url": self.url, "elements": list(self.elements)}

    def click(self, *, ref, x=None, y=None, include_image=True):
        self.clicked.append((str(ref), bool(include_image)))
        return {"title": "Змейка", "url": self.url, "elements": list(self.elements)}

    def status(self):
        return {"running": self.running, "url": self.url}

    def close(self):
        self.running = False
        self.closed = True


class _FailSession:
    def __init__(self) -> None:
        self.running = False
        self.closed = False

    def ensure_launched(self):
        raise RuntimeError("no browser")

    def open(self, url, *, include_image=True):
        raise RuntimeError("no browser")

    def bring_to_front(self):
        return False

    def status(self):
        return {"running": False, "url": ""}

    def close(self):
        self.closed = True


def test_session_open_clicks_play_via_dom(monkeypatch):
    sess = _FakeSession()
    monkeypatch.setattr(game_launcher, "_get_session", lambda: sess)
    monkeypatch.setattr(game_launcher, "_SESSION", None)
    result = game_launcher._session_open(SNAKE_URL, click_play=True, reuse=False)
    assert result["backend"] == "cdp"
    assert result["play_clicked"] is True
    assert result["foreground"] is True
    assert sess.ensured == 1
    assert sess.focused >= 2
    assert sess.opened == [(SNAKE_URL, False)]
    assert sess.clicked == [("b3", False)]


def test_open_game_reuses_session_page_without_renavigating(monkeypatch):
    sess = _FakeSession()
    sess.running = True
    sess.url = SNAKE_URL
    monkeypatch.setattr(game_launcher, "_get_session", lambda: sess)
    monkeypatch.setattr(game_launcher, "_SESSION", None)
    result = game_launcher.open_game("snake", click_play=True, reuse=True)
    assert result["reused"] is True
    assert result["play_clicked"] is True
    assert sess.opened == []
    assert sess.clicked == [("b3", False)]


def test_open_game_retries_fresh_session_after_launch_failure(monkeypatch):
    failed = _FailSession()
    fresh = _FakeSession()
    created: list[object] = []

    def fake_new_session():
        created.append(True)
        return fresh

    monkeypatch.setattr(game_launcher, "_SESSION", failed)
    monkeypatch.setattr(game_launcher, "_new_session", fake_new_session)
    result = game_launcher.open_game("snake", click_play=True)
    assert failed.closed is True
    assert len(created) == 1
    assert result["backend"] == "cdp"
    assert result["game"] == "snake"
    assert result["url"] == SNAKE_URL
    assert fresh.opened == [(SNAKE_URL, False)]


def test_open_game_falls_back_to_open_targets_after_session_failure(monkeypatch):
    created: list[object] = []

    def fake_new_session():
        sess = _FailSession()
        created.append(sess)
        return sess

    opened: list[str] = []
    monkeypatch.setattr(game_launcher, "_SESSION", None)
    monkeypatch.setattr(game_launcher, "_new_session", fake_new_session)
    monkeypatch.setattr(
        game_launcher.open_targets, "open_target", lambda url: opened.append(url)
    )
    monkeypatch.setattr(
        game_launcher.open_targets, "foreground_app_name", lambda: "chrome"
    )
    result = game_launcher.open_game("тетрис", click_play=True, wait_s=0.1)
    assert result["game"] == "tetris"
    assert result["url"] == game_launcher.GAME_CATALOG["tetris"]
    assert result["backend"] == "default"
    assert result["foreground"] is True
    assert "session_error" in result
    assert len(created) == 2
    assert all(sess.closed for sess in created)
    assert opened == [game_launcher.GAME_CATALOG["tetris"]]


def test_open_game_fallback_reports_foreground_honestly(monkeypatch):
    monkeypatch.setattr(game_launcher, "_SESSION", None)
    monkeypatch.setattr(game_launcher, "_new_session", _FailSession)
    monkeypatch.setattr(game_launcher.open_targets, "open_target", lambda url: None)
    monkeypatch.setattr(
        game_launcher.open_targets, "foreground_app_name", lambda: "notepad"
    )
    result = game_launcher.open_game("snake", wait_s=0.05)
    assert result["backend"] == "default"
    assert result["foreground"] is False


def test_open_game_raises_when_all_launch_paths_fail(monkeypatch):
    monkeypatch.setattr(game_launcher, "_SESSION", None)
    monkeypatch.setattr(game_launcher, "_new_session", _FailSession)
    monkeypatch.setattr(
        game_launcher.open_targets,
        "open_target",
        lambda url: (_ for _ in ()).throw(RuntimeError("no browser")),
    )
    with pytest.raises(game_launcher.GameLaunchError):
        game_launcher.open_game("snake", wait_s=0.05)


def test_prefer_session_false_skips_cold_session(monkeypatch):
    monkeypatch.setattr(game_launcher, "_session_matches", lambda url: False)
    monkeypatch.setattr(
        game_launcher,
        "_session_open",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("cold session")),
    )
    opened: list[str] = []
    monkeypatch.setattr(
        game_launcher.open_targets, "open_target", lambda url: opened.append(url)
    )
    monkeypatch.setattr(
        game_launcher.open_targets, "foreground_app_name", lambda: "chrome"
    )
    result = game_launcher.open_game("snake", prefer_session=False, reuse=True, wait_s=0.05)
    assert result["backend"] == "default"
    assert result["url"] == SNAKE_URL
    assert opened == [SNAKE_URL]


# ------------------------------------------------------------------ engine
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
            "paused_changed",
            "history_changed",
            "capture_hidden_changed",
        ):
            setattr(self, name, _Signal())


def _engine(tmp_path) -> AirDriveEngine:
    engine = AirDriveEngine(_Bridge(), mode="drive")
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


def test_game_task_never_falls_back_to_legacy_brain_when_pi_fails(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    engine._task_active = True
    engine._task_started = time.monotonic()
    engine._pending_game_context = {
        "game": "snake",
        "url": SNAKE_URL,
        "target_score": 20,
    }
    calls: list[str] = []

    async def local_miss(*args, **kwargs):
        return LocalOutcome.MISS

    async def pi_down(*args, **kwargs):
        calls.append("pi")
        return False

    monkeypatch.setattr(engine, "_try_local_task", local_miss)
    monkeypatch.setattr(engine, "_task_body_pi", pi_down)
    monkeypatch.setattr(engine_mod, "pi_available", lambda: True)
    monkeypatch.setattr(engine, "_schedule_followups", lambda *a, **k: None)

    asyncio.run(
        engine._task_body("play snake until score 20", from_voice=True, from_partial=False)
    )
    assert calls == ["pi"]
    assert engine._pending_game_context is None
    assert engine._task_final_status == "error"
    assert "Pi harness unavailable" in engine._task_final_summary


def test_engine_open_game_uses_launcher_and_skips_pi(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    shared = object()
    calls: dict[str, list] = {"open": []}

    def fake_open(game, **kwargs):
        calls["open"].append((game, kwargs))
        return {
            "ok": True,
            "backend": "cdp",
            "play_clicked": True,
            "foreground": True,
            "game": game,
            "url": SNAKE_URL,
        }

    def no_pi(*args, **kwargs):
        raise AssertionError("game commands must not touch Pi/LLM")

    monkeypatch.setattr(engine_mod.game_launcher, "open_game", fake_open)
    monkeypatch.setattr(engine_mod.game_launcher, "get_shared_session", lambda: shared)
    monkeypatch.setattr(engine_mod, "pi_available", no_pi)
    monkeypatch.setattr(engine, "_ensure_pi_service", no_pi)
    out = asyncio.run(
        engine._try_local_task("открой игру змейку в браузере", from_voice=True)
    )
    assert out is LocalOutcome.HANDLED
    assert engine._last_game == "snake"
    assert engine._shared_game_browser is shared
    assert engine._pending_game_context is None
    assert calls["open"] == [("snake", {"click_play": True})]
    assert not hasattr(engine, "_run_game_controller")
    assert engine._task_final_summary == "Opened snake game"


def test_engine_open_without_play_click_is_handled_without_controller(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    shared = object()
    calls: list = []

    def fake_open(game, **kwargs):
        calls.append((game, kwargs))
        return {
            "ok": True,
            "backend": "cdp",
            "play_clicked": False,
            "foreground": True,
            "game": game,
            "url": GAME_2048_URL,
        }

    monkeypatch.setattr(engine_mod.game_launcher, "open_game", fake_open)
    monkeypatch.setattr(engine_mod.game_launcher, "get_shared_session", lambda: shared)
    out = asyncio.run(engine._try_local_task("open 2048", from_voice=True))
    assert out is LocalOutcome.HANDLED
    assert calls == [("2048", {"click_play": True})]
    assert engine._last_game == "2048"
    assert engine._shared_game_browser is shared
    assert engine._pending_game_context is None
    assert engine._task_final_summary == "Opened 2048 game"


def _run_pending_play(engine, text: str):
    """Run a play request and wait for its background page-open task."""

    async def go():
        out = await engine._try_local_task(text, from_voice=True)
        task = engine._pending_game_open_task
        assert isinstance(task, asyncio.Task)
        await task
        # Let the task's done callback update the engine context.
        await asyncio.sleep(0)
        return out

    return asyncio.run(go())


def test_engine_play_2048_to_256_hands_to_pi_with_context(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    shared = object()
    calls: list = []

    def fake_open(game, **kwargs):
        calls.append((game, kwargs))
        return {
            "ok": True,
            "backend": "cdp",
            "browser": "chrome",
            "play_clicked": False,
            "reused": True,
            "foreground": True,
            "title": "2048",
            "game": game,
            "url": GAME_2048_URL,
        }

    monkeypatch.setattr(engine_mod.game_launcher, "open_game", fake_open)
    monkeypatch.setattr(engine_mod.game_launcher, "get_shared_session", lambda: shared)
    monkeypatch.setattr(engine_mod.game_launcher, "session_matches", lambda url: False)
    out = _run_pending_play(engine, "play 2048 until score 256")
    assert out is LocalOutcome.MISS
    assert calls == [
        ("2048", {"click_play": True, "reuse": True, "prefer_session": True})
    ]
    assert engine._last_game == "2048"
    assert engine._shared_game_browser is shared
    ctx = engine._pending_game_context
    assert isinstance(ctx, dict)
    assert ctx["game"] == "2048"
    assert ctx["url"] == GAME_2048_URL
    assert ctx["target_score"] == 256
    assert ctx["backend"] == "cdp"
    assert ctx["foreground"] is True
    assert ctx["play_clicked"] is False
    assert ctx["reused"] is True
    assert ctx["title"] == "2048"
    assert isinstance(ctx["opened_at"], float) and ctx["opened_at"] > 0
    assert ctx.get("open_pending") is not True
    # The MISS handoff must not mark the fast-path step as failed.
    assert engine._last_step is not None and engine._last_step["icon"] == "✓"


def test_engine_play_it_uses_remembered_game_and_score(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    engine._last_game = "snake"
    shared = object()
    calls: list = []

    def fake_open(game, **kwargs):
        calls.append((game, kwargs))
        return {
            "ok": True,
            "backend": "cdp",
            "play_clicked": False,
            "reused": True,
            "foreground": True,
            "game": game,
            "url": SNAKE_URL,
        }

    monkeypatch.setattr(engine_mod.game_launcher, "open_game", fake_open)
    monkeypatch.setattr(engine_mod.game_launcher, "get_shared_session", lambda: shared)
    monkeypatch.setattr(engine_mod.game_launcher, "session_matches", lambda url: False)
    out = _run_pending_play(engine, "play it until score 20")
    assert out is LocalOutcome.MISS
    assert calls == [
        ("snake", {"click_play": True, "reuse": True, "prefer_session": True})
    ]
    assert engine._shared_game_browser is shared
    ctx = engine._pending_game_context
    assert ctx is not None and ctx["game"] == "snake" and ctx["target_score"] == 20
    assert ctx["url"] == SNAKE_URL


def test_engine_open_with_target_score_is_play_intent(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    shared = object()
    calls: list = []

    def fake_open(game, **kwargs):
        calls.append((game, kwargs))
        return {
            "ok": True,
            "backend": "cdp",
            "play_clicked": False,
            "reused": False,
            "foreground": True,
            "game": game,
            "url": SNAKE_URL,
        }

    monkeypatch.setattr(engine_mod.game_launcher, "open_game", fake_open)
    monkeypatch.setattr(engine_mod.game_launcher, "get_shared_session", lambda: shared)
    monkeypatch.setattr(engine_mod.game_launcher, "session_matches", lambda url: False)
    out = _run_pending_play(
        engine,
        "открой браузер и запусти игру змейку пока не набери 10 очков",
    )
    assert out is LocalOutcome.MISS
    assert calls == [
        ("snake", {"click_play": True, "reuse": True, "prefer_session": True})
    ]
    ctx = engine._pending_game_context
    assert ctx is not None and ctx["target_score"] == 10 and ctx["game"] == "snake"
    assert engine._shared_game_browser is shared


def test_engine_play_launch_failure_returns_miss_not_failed(tmp_path, monkeypatch):
    engine = _engine(tmp_path)

    def fake_open(game, **kwargs):
        raise game_launcher.GameLaunchError("no browser available")

    monkeypatch.setattr(engine_mod.game_launcher, "open_game", fake_open)
    monkeypatch.setattr(engine_mod.game_launcher, "session_matches", lambda url: False)

    async def go():
        out = await engine._try_local_task("play snake", from_voice=True)
        task = engine._pending_game_open_task
        assert isinstance(task, asyncio.Task)
        with pytest.raises(game_launcher.GameLaunchError):
            await task
        await asyncio.sleep(0)
        return out

    out = asyncio.run(go())
    assert out is LocalOutcome.MISS
    assert engine._last_game == "snake"
    assert engine._last_step is not None and engine._last_step["icon"] == "✓"
    ctx = engine._pending_game_context
    assert isinstance(ctx, dict)
    assert ctx["game"] == "snake"
    assert ctx["url"] == SNAKE_URL
    assert ctx["open_pending"] is False
    assert "no browser available" in ctx["open_error"]
    logs = " ".join(str(c[0]) for c in engine.bridge.log.calls)
    assert "game open failed" in logs


def test_engine_play_fast_path_reuses_session_already_on_url(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    shared = object()
    calls: list = []

    def fake_open(game, **kwargs):
        calls.append((game, kwargs))
        return {
            "ok": True,
            "backend": "cdp",
            "browser": "chrome",
            "play_clicked": False,
            "reused": True,
            "foreground": True,
            "title": "2048",
            "game": game,
            "url": GAME_2048_URL,
        }

    monkeypatch.setattr(engine_mod.game_launcher, "open_game", fake_open)
    monkeypatch.setattr(engine_mod.game_launcher, "get_shared_session", lambda: shared)
    monkeypatch.setattr(engine_mod.game_launcher, "session_matches", lambda url: url == GAME_2048_URL)
    out = asyncio.run(
        engine._try_local_task("play 2048 until score 256", from_voice=True)
    )
    assert out is LocalOutcome.MISS
    # Already open: no background task, complete context synchronously.
    assert engine._pending_game_open_task is None
    assert calls == [
        ("2048", {"click_play": False, "reuse": True, "prefer_session": True})
    ]
    ctx = engine._pending_game_context
    assert isinstance(ctx, dict)
    assert ctx["game"] == "2048" and ctx["url"] == GAME_2048_URL
    assert ctx["target_score"] == 256 and ctx["backend"] == "cdp"
    assert ctx["foreground"] is True and ctx["reused"] is True
    assert ctx["title"] == "2048" and ctx["open_pending"] is not True
    assert engine._shared_game_browser is shared
    assert engine._last_step is not None and engine._last_step["icon"] == "✓"


@pytest.mark.parametrize("text", ["play it", "играй пока счёт не 20"])
def test_engine_play_without_game_is_miss_and_never_launches(tmp_path, monkeypatch, text):
    engine = _engine(tmp_path)
    called: list = []
    monkeypatch.setattr(
        engine_mod.game_launcher,
        "open_game",
        lambda *a, **k: called.append("open"),
    )
    out = asyncio.run(engine._try_local_task(text, from_voice=True))
    assert out is LocalOutcome.MISS
    assert called == []
    assert engine._pending_game_context is None


def test_prewarm_game_controller_can_start_before_capture_exists(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    engine.capturer = None
    captured: dict = {}

    async def fake_run(code, config, **kwargs):
        captured["code"] = code
        return {"ok": True, "status": "done"}

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    assert asyncio.run(engine._prewarm_game_controller()) is False
    assert captured == {}
    assert asyncio.run(engine._prewarm_game_controller(require_capture=False)) is True
    assert 'return "warm"' in captured["code"]


def test_prewarm_game_controller_runs_warm_code_with_worker_key(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    engine.capturer = object()
    captured: dict = {}

    async def fake_run(code, config, **kwargs):
        captured["code"] = code
        captured["config"] = config
        return {"ok": True, "status": "done"}

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    assert asyncio.run(engine._prewarm_game_controller()) is True
    assert 'return "warm"' in captured["code"]
    assert captured["config"]["worker_key"] == engine._game_worker_key()
    assert captured["config"]["worker_key"] == f"airdrive-{__import__('os').getpid()}-{id(engine)}"
    assert captured["config"]["reset_state"] is False


def test_engine_guide_mode_does_not_launch_games(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    engine.mode = "guide"
    called: list = []
    monkeypatch.setattr(
        engine_mod.game_launcher, "open_game", lambda *a, **k: called.append("open")
    )
    out = asyncio.run(engine._try_local_task("play snake", from_voice=True))
    assert out is LocalOutcome.MISS
    assert called == []


# ------------------------------------------------------------------ capture hide / Pi handoff
class _SharedWriter:
    def stats(self):
        return {"seq": 3, "width": 640, "height": 480}


class _FakeCapturer:
    def __init__(self) -> None:
        self.fps = 6.0
        self._shared_writer = _SharedWriter()
        self.begun: list[str] = []
        self.ended: list[str | None] = []

    def begin_shared_frames(self):
        name = "airdrive-shared-test"
        self.begun.append(name)
        return name

    def end_shared_frames(self, name=None):
        self.ended.append(name)

    def set_fps(self, fps):
        self.fps = fps


def test_controller_capture_keeps_ui_visible_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("AIRDRIVE_HIDE_UI_ON_CONTROLLER", raising=False)
    engine = _engine(tmp_path)
    engine.capturer = _FakeCapturer()
    signal = engine.bridge.capture_hidden_changed

    async def go():
        token1 = await engine.begin_controller_capture()
        assert token1 is not None and token1["name"] == "airdrive-shared-test"
        assert signal.calls == []
        token2 = await engine.begin_controller_capture()
        assert token2 is not None
        assert signal.calls == []
        await engine.end_controller_capture(token1)
        assert signal.calls == []
        await engine.end_controller_capture(token2)
        assert signal.calls == []

    asyncio.run(go())
    assert engine._capture_hidden_active is False


def test_controller_capture_opt_in_emits_hidden_on_depth_transitions(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRDRIVE_HIDE_UI_ON_CONTROLLER", "1")
    engine = _engine(tmp_path)
    engine.capturer = _FakeCapturer()
    signal = engine.bridge.capture_hidden_changed

    async def go():
        token1 = await engine.begin_controller_capture()
        assert token1 is not None and token1["name"] == "airdrive-shared-test"
        assert signal.calls == [(True,)]
        token2 = await engine.begin_controller_capture()
        assert token2 is not None
        assert signal.calls == [(True,)]
        await engine.end_controller_capture(token1)
        assert signal.calls == [(True,)]
        await engine.end_controller_capture(token2)
        assert signal.calls == [(True,), (False,)]

    asyncio.run(go())
    assert engine._capture_hidden_active is False


class _FakeService:
    started = True

    async def abort(self, timeout=4.0):
        return None

    def set_handlers(self, **kwargs):
        return None


class _FakePiHost:
    def __init__(self, engine, *, executor, killswitch, gate, mode, task_text, **kwargs):
        self.engine = engine
        self.task_text = task_text
        self.kwargs = kwargs
        self.speculative = False
        self.spec: list[bool] = []
        self.mutated = False

    def set_speculative(self, enabled: bool) -> None:
        self.speculative = bool(enabled)
        self.spec.append(bool(enabled))

    async def call(self, name, args, tool_call_id=""):
        return {"text": "ok", "details": {}, "isError": False}


class _FakePiHarness:
    instances: list["_FakePiHarness"] = []

    def __init__(self, service, *, engine, host, **kwargs):
        self.service = service
        self.engine = engine
        self.host = host
        self.kwargs = kwargs
        self._stopped = False
        self._late: list[str] = []
        self._running = False
        _FakePiHarness.instances.append(self)

    async def run(self, text: str):
        self._running = True
        try:
            return SimpleNamespace(
                status="done",
                summary="ok",
                error=None,
                turns=1,
                commands=0,
                elapsed=0.0,
            )
        finally:
            self._running = False

    def add_utterance(self, text: str) -> None:
        pass

    async def steer_urgent(self, text: str) -> bool:
        return True

    def take_late_utterances(self):
        return []

    def interrupt(self, reason: str = "user stopped") -> None:
        self._stopped = True


def test_task_body_pi_receives_game_context_and_shared_browser(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    engine._task_active = True
    engine._task_started = time.monotonic()
    engine.mode = "dry-run"
    engine.planner_model = "muse-ember-1.1"
    engine.reasoning_effort = ""
    engine.action_speed = "balanced"
    engine.confirm_mode = "yolo"
    engine.custom_instructions = ""
    engine.decider = None
    engine.clock = SessionClock()
    engine.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
    engine._pending_game_context = {
        "game": "2048",
        "url": GAME_2048_URL,
        "target_score": 256,
    }
    shared = object()
    engine._shared_game_browser = shared

    class FakeExecutor:
        def __init__(self, *a, **k):
            self.user_event_count = lambda: 0

        def release_all(self):
            pass

    service = _FakeService()

    async def ensure_service():
        return service

    monkeypatch.setattr(engine, "_ensure_pi_service", ensure_service)
    monkeypatch.setattr(engine_mod, "AirDriveExecutor", FakeExecutor)
    monkeypatch.setattr(engine_mod, "PiToolHost", _FakePiHost)
    monkeypatch.setattr(engine_mod, "PiHarness", _FakePiHarness)
    monkeypatch.setattr(engine_mod, "make_input_backend", lambda live: SimpleNamespace())
    monkeypatch.setattr(engine_mod, "SafetyGate", lambda *a, **k: object())
    _FakePiHarness.instances.clear()

    assert asyncio.run(
        engine._task_body_pi("play 2048 until score 256", from_voice=True, from_partial=False)
    ) is True
    assert _FakePiHarness.instances
    harness = _FakePiHarness.instances[0]
    assert harness.kwargs["game_context"] == {
        "game": "2048",
        "url": GAME_2048_URL,
        "target_score": 256,
    }
    assert harness.host.kwargs["browser_session"] is shared
    assert engine._pending_game_context is None
    # The shared session stays alive for follow-up turns; teardown closes it.
    assert engine._shared_game_browser is shared
