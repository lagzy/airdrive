"""Wave 6 instant web-game routing: local parser, launcher, engine fastpath."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import airdrive.engine as engine_mod
import airdrive.fastpath as fastpath
from airdrive import game_launcher, script_runner
from airdrive.core.types import DisplayGeometry
from airdrive.engine import AirDriveEngine, LocalOutcome


SNAKE_URL = "https://www.google.com/fbx?fbx=snake_arcade"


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


def test_controller_code_shape():
    code = game_launcher.controller_code("змейку", target_score=20)
    assert "def run(api):" in code
    assert "api.play_game(game='snake', target_score=20" in code
    assert "start_only=False" in code
    start = game_launcher.controller_code("snake", start_only=True)
    assert "game='snake'" in start
    assert "target_score" not in start
    assert "start_only=True" in start
    assert "seconds=8.0" in start
    # start_only polls until the page renders its Play/Start button.
    assert "while api.elapsed_s < deadline" in start
    assert "api.sleep(140)" in start
    assert "'clicked play', 'already playing'" in start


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
        self.elements = [
            {"ref": "b3", "tag": "button", "text": "Играть", "disabled": False}
        ]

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


def test_session_open_clicks_play_via_dom(monkeypatch):
    sess = _FakeSession()
    monkeypatch.setattr(game_launcher, "_get_session", lambda: sess)
    monkeypatch.setattr(game_launcher, "_SESSION", None)
    monkeypatch.setattr(game_launcher, "_activate_browser_window", lambda: False)
    monkeypatch.setattr(
        game_launcher.open_targets, "foreground_app_name", lambda: "chrome"
    )
    result = game_launcher._session_open(SNAKE_URL, click_play=True, reuse=False)
    assert result["backend"] == "cdp"
    assert result["play_clicked"] is True
    assert sess.opened == [(SNAKE_URL, False)]
    assert sess.clicked == [("b3", False)]
    assert result["foreground"] is True


def test_open_game_reuses_session_page_without_renavigating(monkeypatch):
    sess = _FakeSession()
    sess.running = True
    sess.url = SNAKE_URL
    monkeypatch.setattr(game_launcher, "_get_session", lambda: sess)
    monkeypatch.setattr(game_launcher, "_SESSION", None)
    monkeypatch.setattr(game_launcher, "_activate_browser_window", lambda: False)
    monkeypatch.setattr(
        game_launcher.open_targets, "foreground_app_name", lambda: "chrome"
    )
    result = game_launcher.open_game("snake", click_play=True, reuse=True)
    assert result["reused"] is True
    assert result["play_clicked"] is True
    assert sess.opened == []
    assert sess.clicked == [("b3", False)]


def test_open_game_falls_back_to_visible_launch(monkeypatch):
    monkeypatch.setattr(game_launcher, "_SESSION", None)
    monkeypatch.setattr(
        game_launcher, "_session_open", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no cdp"))
    )
    seen = {}

    def fake_visible(url, *, wait_s):
        seen["url"] = url
        seen["wait_s"] = wait_s
        return {
            "ok": True,
            "backend": "browser",
            "browser": "chrome",
            "play_clicked": False,
            "reused": False,
            "foreground": True,
            "title": "",
        }

    monkeypatch.setattr(game_launcher, "_visible_launch", fake_visible)
    result = game_launcher.open_game("тетрис", click_play=True)
    assert result["game"] == "tetris"
    assert result["url"] == game_launcher.GAME_CATALOG["tetris"]
    assert result["backend"] == "browser"
    assert "session_error" in result
    assert seen["url"] == game_launcher.GAME_CATALOG["tetris"]


def test_visible_launch_uses_chrome_and_waits_for_foreground(monkeypatch):
    spawned: list[list[str]] = []
    activated: list[bool] = []
    monkeypatch.setattr(
        game_launcher,
        "_resolve_browser_exe",
        lambda: ("chrome", r"C:\Chrome\chrome.exe"),
    )
    monkeypatch.setattr(
        game_launcher, "_spawn_visible", lambda args: spawned.append(list(args))
    )
    monkeypatch.setattr(
        game_launcher, "_activate_browser_window", lambda: activated.append(True) or True
    )
    monkeypatch.setattr(
        game_launcher.open_targets, "foreground_app_name", lambda: "chrome"
    )
    result = game_launcher._visible_launch(SNAKE_URL, wait_s=0.5)
    assert result["backend"] == "browser"
    assert result["browser"] == "chrome"
    assert result["foreground"] is True
    assert spawned
    args = spawned[0]
    assert args[0] == r"C:\Chrome\chrome.exe"
    # Existing Chrome opens a tab in the current window (no stale half-screen
    # --new-window geometry); Win32 activation maximizes/foregrounds it.
    assert "--new-window" not in args
    assert "--start-maximized" in args
    assert args[-1] == SNAKE_URL
    assert activated, "visible launch must maximize/foreground the browser window"


def test_visible_launch_default_browser_when_no_chrome_edge(monkeypatch):
    opened: list[str] = []
    monkeypatch.setattr(game_launcher, "_resolve_browser_exe", lambda: None)
    monkeypatch.setattr(game_launcher, "_activate_browser_window", lambda: False)
    monkeypatch.setattr(
        game_launcher.open_targets, "open_target", lambda url: opened.append(url)
    )
    monkeypatch.setattr(
        game_launcher.open_targets, "foreground_app_name", lambda: "firefox"
    )
    result = game_launcher._visible_launch(SNAKE_URL, wait_s=0.2)
    assert result["backend"] == "default"
    assert opened == [SNAKE_URL]


def test_open_game_raises_when_all_launch_paths_fail(monkeypatch):
    monkeypatch.setattr(game_launcher, "_SESSION", None)
    monkeypatch.setattr(
        game_launcher, "_session_open", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no cdp"))
    )
    monkeypatch.setattr(
        game_launcher, "_visible_launch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no browser"))
    )
    with pytest.raises(game_launcher.GameLaunchError):
        game_launcher.open_game("snake")


def test_prefer_session_false_skips_cold_session(monkeypatch):
    monkeypatch.setattr(game_launcher, "_session_matches", lambda url: False)
    monkeypatch.setattr(
        game_launcher, "_session_open", lambda *a, **k: (_ for _ in ()).throw(AssertionError("cold session"))
    )
    monkeypatch.setattr(
        game_launcher,
        "_visible_launch",
        lambda url, *, wait_s: {
            "ok": True,
            "backend": "browser",
            "browser": "chrome",
            "play_clicked": False,
            "reused": False,
            "foreground": True,
            "title": "",
        },
    )
    result = game_launcher.open_game("snake", prefer_session=False, reuse=True)
    assert result["backend"] == "browser"
    assert result["url"] == SNAKE_URL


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


def test_engine_open_game_uses_launcher_and_skips_pi(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    calls: dict[str, list] = {"open": [], "controller": []}

    def fake_open(game, **kwargs):
        calls["open"].append((game, kwargs))
        return {
            "ok": True,
            "backend": "cdp",
            "play_clicked": True,
            "game": game,
            "url": SNAKE_URL,
        }

    async def fake_controller(game, *, target_score=None, start_only=False):
        calls["controller"].append((game, target_score, start_only))
        return {"ok": True, "status": "done"}

    def no_pi(*args, **kwargs):
        raise AssertionError("game commands must not touch Pi/LLM")

    monkeypatch.setattr(engine_mod.game_launcher, "open_game", fake_open)
    monkeypatch.setattr(engine, "_run_game_controller", fake_controller)
    monkeypatch.setattr(engine_mod, "pi_available", no_pi)
    monkeypatch.setattr(engine, "_ensure_pi_service", no_pi)
    out = asyncio.run(
        engine._try_local_task("открой игру змейку в браузере", from_voice=True)
    )
    assert out is LocalOutcome.HANDLED
    assert engine._last_game == "snake"
    assert calls["open"] == [("snake", {"click_play": True, "prefer_session": False})]
    assert calls["controller"] == []  # DOM already clicked Play
    assert engine._task_final_summary == "Opened snake game"


def test_engine_open_falls_back_to_start_only_controller(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    calls: dict[str, list] = {"open": [], "controller": []}
    warmed: list[str] = []

    async def fake_prewarm(*args, **kwargs):
        warmed.append("prewarm")
        return True

    def fake_open(game, **kwargs):
        calls["open"].append((game, kwargs))
        return {
            "ok": True,
            "backend": "browser",
            "play_clicked": False,
            "game": game,
            "url": SNAKE_URL,
        }

    async def fake_controller(game, *, target_score=None, start_only=False):
        calls["controller"].append((game, target_score, start_only))
        return {"ok": True, "status": "done"}

    monkeypatch.setattr(engine_mod.game_launcher, "open_game", fake_open)
    monkeypatch.setattr(engine, "_run_game_controller", fake_controller)
    monkeypatch.setattr(engine, "_prewarm_game_controller", fake_prewarm)
    out = asyncio.run(
        engine._try_local_task("open browser snake game", from_voice=True)
    )
    assert out is LocalOutcome.HANDLED
    assert warmed == ["prewarm"]
    assert calls["controller"] == [("snake", None, True)]
    assert engine._last_game == "snake"


def test_engine_play_it_uses_remembered_game_and_score(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    engine._last_game = "snake"
    calls: dict[str, list] = {"open": [], "controller": []}

    def fake_open(game, **kwargs):
        calls["open"].append((game, kwargs))
        return {
            "ok": True,
            "backend": "browser",
            "play_clicked": False,
            "game": game,
            "url": SNAKE_URL,
        }

    async def fake_controller(game, *, target_score=None, start_only=False):
        calls["controller"].append((game, target_score, start_only))
        return {"ok": True, "status": "done", "result": "done"}

    monkeypatch.setattr(engine_mod.game_launcher, "open_game", fake_open)
    monkeypatch.setattr(engine, "_run_game_controller", fake_controller)
    out = asyncio.run(
        engine._try_local_task("play it until score 20", from_voice=True)
    )
    assert out is LocalOutcome.HANDLED
    assert calls["open"] == [
        ("snake", {"click_play": False, "reuse": True, "prefer_session": False})
    ]
    assert calls["controller"] == [("snake", 20, False)]
    assert engine._task_final_summary == "Playing snake to 20"


def test_engine_play_it_without_context_is_miss_and_never_launches(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    called: list = []
    monkeypatch.setattr(
        engine_mod.game_launcher,
        "open_game",
        lambda *a, **k: called.append("open"),
    )
    out = asyncio.run(engine._try_local_task("play it", from_voice=True))
    assert out is LocalOutcome.MISS
    assert called == []


def test_engine_play_russian_starts_controller(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    calls = {"open": [], "controller": []}

    def fake_open(game, **kwargs):
        calls["open"].append((game, kwargs))
        return {"ok": True, "backend": "browser", "play_clicked": False}

    async def fake_controller(game, *, target_score=None, start_only=False):
        calls["controller"].append((game, target_score, start_only))
        return {"ok": True, "status": "done"}

    monkeypatch.setattr(engine_mod.game_launcher, "open_game", fake_open)
    monkeypatch.setattr(engine, "_run_game_controller", fake_controller)
    out = asyncio.run(engine._try_local_task("играй пока счёт не 20", from_voice=True))
    assert out is LocalOutcome.HANDLED
    # No remembered game: play_game auto-detects the game from the frame.
    assert calls["controller"] == [("", 20, False)]
    assert engine._task_final_summary == "Playing game to 20"

    # With a remembered game the same Russian command targets it directly.
    engine._last_game = "snake"
    calls["controller"].clear()
    out = asyncio.run(engine._try_local_task("играй пока счёт не 20", from_voice=True))
    assert out is LocalOutcome.HANDLED
    assert calls["controller"] == [("snake", 20, False)]


def test_engine_stopped_game_controller_reports_stopped(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    monkeypatch.setattr(
        engine_mod.game_launcher,
        "open_game",
        lambda game, **kwargs: {"ok": True, "backend": "browser", "play_clicked": False},
    )

    async def fake_controller(game, *, target_score=None, start_only=False):
        return {"ok": False, "status": "stopped", "error": "user stopped"}

    monkeypatch.setattr(engine, "_run_game_controller", fake_controller)
    out = asyncio.run(engine._try_local_task("play snake", from_voice=True))
    assert out is LocalOutcome.HANDLED
    assert engine._task_final_status == "stopped"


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


def test_run_game_controller_builds_config_and_respects_stop(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    engine.display = DisplayGeometry(1, 0.0, 0.0, 1280.0, 720.0, 1.0)
    frame = SimpleNamespace(width=1280, height=720, seq=1, display=engine.display)

    async def fake_fresh(timeout=1.0):
        return frame

    shared_tokens: list = []

    async def fake_begin():
        return {"name": "airdrive-shared-test", "width": 1280, "height": 720}

    async def fake_end(token=None):
        shared_tokens.append(token)

    captured: dict = {}

    async def fake_run(code, config, **kwargs):
        captured["code"] = code
        captured["config"] = config
        captured["kwargs"] = kwargs
        cancel_event = kwargs.get("cancel_event")
        assert cancel_event is not None and not cancel_event.is_set()
        ks = engine._active_killswitch
        assert ks is not None
        ks.trigger("user stopped")
        assert cancel_event.is_set()
        return {"ok": True, "status": "stopped"}

    monkeypatch.setattr(engine, "_fresh_frame", fake_fresh)
    monkeypatch.setattr(engine, "begin_controller_capture", fake_begin)
    monkeypatch.setattr(engine, "end_controller_capture", fake_end)
    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    outcome = asyncio.run(
        engine._run_game_controller("snake", target_score=20, start_only=False)
    )
    assert outcome["status"] == "stopped"
    code = captured["code"]
    assert "api.play_game(game='snake', target_score=20" in code
    assert "start_only=False" in code
    assert "seconds=120.0" in code
    config = captured["config"]
    assert config["frame_width"] == 1280 and config["frame_height"] == 720
    assert config["shared_frame_name"] == "airdrive-shared-test"
    assert config["display"]["width_pt"] == 1280.0
    assert config["seconds"] == 120.0
    assert config["worker_key"].startswith("airdrive-")
    assert captured["kwargs"]["timeout_s"] == 130.0
    assert shared_tokens == [{"name": "airdrive-shared-test", "width": 1280, "height": 720}]
    # KillSwitch is restored after the run.
    assert engine._active_killswitch is None


def test_run_game_controller_start_only_uses_short_seconds(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    engine.display = DisplayGeometry(1, 0.0, 0.0, 1280.0, 720.0, 1.0)
    frame = SimpleNamespace(width=1280, height=720, seq=1, display=engine.display)
    monkeypatch.setattr(engine, "_fresh_frame", lambda timeout=1.0: _async(frame))
    monkeypatch.setattr(engine, "begin_controller_capture", lambda: _async(None))
    monkeypatch.setattr(engine, "end_controller_capture", lambda token=None: _async(None))
    captured: dict = {}

    async def fake_run(code, config, **kwargs):
        captured["code"] = code
        captured["config"] = config
        return {"ok": True, "status": "done"}

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    outcome = asyncio.run(engine._run_game_controller("snake", start_only=True))
    assert outcome["ok"] is True
    assert "start_only=True" in captured["code"]
    assert "target_score" not in captured["code"]
    assert captured["config"]["seconds"] == 8.0
    assert "shared_frame_name" not in captured["config"]


async def _async(value):
    return value
