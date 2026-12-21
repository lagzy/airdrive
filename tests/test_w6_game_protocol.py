"""Wave 6 generic game play protocol: prompt, staging, watchdog, budget, skill, bridge."""

from __future__ import annotations

import asyncio
import re
import subprocess
import time
from pathlib import Path

import pytest

import airdrive.pi_harness as pi_harness
from airdrive import skills

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "airdrive" / "pi_runtime" / "bridge.mjs"
SKILL = ROOT / "airdrive" / "skills" / "gameplay.md"


class _Cfg:
    def __init__(self, turns: int = 0):
        self.turns = turns

    def turns_for(self, mode):
        return self.turns


class _Engine:
    def __init__(self, turns: int = 0):
        self.cfg = _Cfg(turns)
        self._recent_tasks = []
        self._shutdown_requested = False

    async def _fresh_frame(self, timeout=1.0):
        return None

    def _pointer_frame(self, frame):
        return None

    def _log(self, msg):
        return None


class _Host:
    def __init__(self):
        self.last_summary = ""
        self.tool_calls = 0
        self.limit_check = None

    def set_limit_check(self, fn):
        self.limit_check = fn

    async def call(self, name, args, tool_call_id=""):
        self.tool_calls += 1
        return {"text": "ok", "details": {}, "isError": False}


class _Service:
    started = True

    def __init__(self):
        self.cb = None
        self.fut = None
        self.aborts = 0
        self.prompt_text = ""
        self.started_event: asyncio.Event | None = None

    async def start_prompt(self, *, text, images, model, effort, event_callback, tool_handler):
        self.prompt_text = text
        self.cb = event_callback
        self.fut = asyncio.get_running_loop().create_future()
        if self.started_event is not None:
            self.started_event.set()
        return self.fut

    async def abort(self, timeout=4.0):
        self.aborts += 1
        if self.fut is not None and not self.fut.done():
            self.fut.set_result({"ok": False, "stopped": True, "error": "stopped"})

    def set_handlers(self, **kwargs):
        return None


def _harness(*, engine=None, host=None, mode="drive", game_context=None, max_seconds=0.0):
    return pi_harness.PiHarness(
        _Service(),
        engine=engine if engine is not None else _Engine(),
        host=host if host is not None else _Host(),
        model="muse-ember-1.1",
        effort="low",
        mode=mode,
        max_seconds=max_seconds,
        game_context=game_context,
    )


def _game_context(**overrides):
    ctx = {
        "game": "color blocks",
        "url": "https://example.com/play",
        "target_score": 25,
        "opened_foreground": True,
        "opened_backend": "browser",
        "opened_status": "opened",
    }
    ctx.update(overrides)
    return ctx


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("AIRDRIVE_SKILLS_DIR", str(tmp_path / "user-skills"))
    monkeypatch.setattr(pi_harness, "foreground_window_info", lambda: {"app": "Chrome", "title": "Game"})


# ---------------------------------------------------------------- prompt
def test_game_task_prompt_has_task_protocol_target_url_and_no_solvers():
    harness = _harness(game_context=_game_context())
    prompt = harness._compose_prompt("Play the game to 25 points", None)

    assert "GAME TASK" in prompt
    assert "already opened" in prompt and "foregrounded" in prompt
    assert "do NOT reopen the browser" in prompt
    assert "alt+F4" in prompt
    assert "blindly click New Game" in prompt
    assert "do NOT call api.play_game (removed)" in prompt
    assert "Game: color blocks" in prompt
    assert "Pre-opened URL: https://example.com/play" in prompt
    assert "Target: reach target score 25" in prompt
    assert "status=opened" in prompt and "backend=browser" in prompt and "foreground=yes" in prompt
    assert "PROBE (~8s" in prompt
    assert "TRIAL (~15s" in prompt
    assert "FULL (<=90s" in prompt
    assert "store constants in api.state and log them as JSON" in prompt
    assert "Max 3 probe/trial iterations" in prompt
    assert "every retry changes code or constants" in prompt
    assert "First tool call should usually be desktop_controller" in prompt
    assert "desktop_browser only when the DOM exposes state" in prompt
    assert "initial screenshot is your observation" in prompt
    assert "Controllers never change focus" in prompt
    assert "wrong window or a browser profile picker" in prompt
    assert "Verify the goal" in prompt and "before claiming success" in prompt

    lowered = prompt.lower()
    assert not re.search(r"\b(snake|pong|tetris|flappy|2048|autoplay|gameplay\.py)\b", lowered)


def test_game_task_block_accepts_nested_opened_and_non_game_prompt_is_plain():
    ctx = {
        "game": "puzzle",
        "url": "https://example.com/puzzle",
        "target_score": None,
        "opened": {"foreground": False, "backend": "cdp", "status": "reused"},
    }
    game_prompt = _harness(game_context=ctx)._compose_prompt("Play the puzzle", None)
    assert "Game: puzzle" in game_prompt
    assert "Pre-opened URL: https://example.com/puzzle" in game_prompt
    assert "Target: win or complete the game" in game_prompt
    assert "status=reused" in game_prompt and "backend=cdp" in game_prompt and "foreground=no" in game_prompt

    plain = _harness()._compose_prompt("Save the document", None)
    assert "GAME TASK" not in plain
    assert "api.play_game" not in plain


def test_prompt_and_bridge_advertise_perception_apis_and_generic_gameplay():
    prompt = _harness()._compose_prompt("Open the settings app", None)
    for token in (
        "ocr",
        "find_text",
        "describe_scene",
        "sample_cells",
        "frame_info",
        "state_keys",
        "state_snapshot",
        "PROBE",
        "TRIAL",
        "FULL",
        "gameplay",
        "detect_grid",
        "wait_change",
        "HUD",
        "crosshair",
        "move_relative",
        "estimate_motion",
        "find_all_color",
        "checkpoint",
        "stable frame",
        "overwrite/del",
    ):
        assert token in prompt, token

    source = BRIDGE.read_text(encoding="utf-8")
    for token in (
        "api.ocr",
        "api.find_text",
        "api.describe_scene",
        "api.sample_cells",
        "api.frame_info",
        "state_snapshot",
        "state_keys",
        "PROBE",
        "TRIAL",
        "FULL",
        "no game-specific solvers",
        "detect_grid",
        "Minecraft-style",
        "crosshair-centered",
        "health/ammo",
        "held movement keys",
        "periodic state summary logs",
        "desktop_skill(name='gameplay')",
        "api.move_relative",
        "estimate_motion",
        "find_all_color",
        "api.checkpoint",
        "cols=None, rows=None",
        "overwrite or del",
        "sleep(200)",
        "stable frame",
    ):
        assert token in source, token


# ---------------------------------------------------------------- skill
def test_gameplay_skill_is_indexed_and_contains_generic_guidance_only():
    items = {item["name"]: item for item in skills.list_skills()}
    assert "gameplay" in items
    assert items["gameplay"]["description"].strip()

    index = skills.skills_prompt_index()
    assert "- gameplay:" in index

    parsed = skills.get_skill("gameplay")
    assert parsed is not None
    assert parsed.tools and all(tool.startswith("desktop_") for tool in parsed.tools)
    body = skills.load_skill("gameplay")
    assert body and body.startswith("# ")
    for token in (
        "PROBE",
        "TRIAL",
        "FULL",
        "~8s",
        "~15s",
        "<=90s",
        "detect_grid",
        "sample_cells",
        "ocr",
        "find_text",
        "describe_scene",
        "frame_info",
        "wait_change",
        "key_down",
        "key_up",
        "api.state",
        "HUD",
        "health",
        "ammo",
        "crosshair",
        "Minecraft-style",
        "state_snapshot",
        "alt+F4",
        "New Game",
        "api.play_game",
        "move_relative",
        "estimate_motion",
        "find_all_color",
        "checkpoint",
        "del api.state",
        "animations",
    ):
        assert token in body, token
    assert not re.search(r"\b(snake|pong|tetris|flappy|2048|autoplay)\b", body.lower())
    assert SKILL.exists()


# ---------------------------------------------------------------- budget / watchdog
def test_game_turn_budget_defaults_and_caps_lower_limits():
    ctx = _game_context()
    assert _harness()._turn_budget() == 0
    assert _harness(engine=_Engine(7))._turn_budget() == 7

    game = _harness(game_context=ctx)
    assert game.game_context == ctx
    assert pi_harness.GAME_MAX_TURNS == 48
    assert game._turn_budget() == 48
    assert _harness(engine=_Engine(100), game_context=ctx)._turn_budget() == 48
    assert _harness(engine=_Engine(20), game_context=ctx)._turn_budget() == 20


def test_game_turn_budget_aborts_at_game_max_turns():
    async def go():
        service = _Service()
        service.started_event = asyncio.Event()
        harness = pi_harness.PiHarness(
            service,
            engine=_Engine(0),
            host=_Host(),
            model="muse-ember-1.1",
            effort="low",
            mode="drive",
        )
        ctx = _game_context()
        task = asyncio.create_task(harness.run("Play the game", game_context=ctx))
        await asyncio.wait_for(service.started_event.wait(), timeout=2.0)
        assert harness.game_context == ctx
        for i in range(pi_harness.GAME_MAX_TURNS + 1):
            service.cb(
                {
                    "kind": "tool_start",
                    "tool": "desktop_controller",
                    "args": {"code": f"def run(api):\n    return {i}\n", "seconds": 5},
                }
            )
        result = await asyncio.wait_for(task, timeout=5.0)
        assert result.status == "max_turns"
        assert "48 tool turns" in (result.error or "")
        assert service.aborts >= 1

    asyncio.run(go())


def test_game_first_tool_watchdog_aborts_promptly(monkeypatch):
    monkeypatch.setattr(pi_harness, "GAME_FIRST_TOOL_TIMEOUT_S", 0.05)

    async def go():
        service = _Service()
        harness = pi_harness.PiHarness(
            service,
            engine=_Engine(0),
            host=_Host(),
            model="muse-ember-1.1",
            effort="low",
            mode="drive",
            game_context=_game_context(),
        )
        started = time.monotonic()
        result = await asyncio.wait_for(harness.run("Play the game"), timeout=3.0)
        elapsed = time.monotonic() - started
        assert result.status == "error"
        error = (result.error or "").lower()
        assert "first-tool watchdog" in error
        assert "no tool call" in error
        assert "desktop_controller" in error
        assert service.aborts >= 1
        assert elapsed < 1.0

    asyncio.run(go())


def test_game_watchdog_disarmed_by_first_tool_and_run_accepts_context(monkeypatch):
    monkeypatch.setattr(pi_harness, "GAME_FIRST_TOOL_TIMEOUT_S", 0.05)

    async def go():
        service = _Service()
        service.started_event = asyncio.Event()
        harness = pi_harness.PiHarness(
            service,
            engine=_Engine(0),
            host=_Host(),
            model="muse-ember-1.1",
            effort="low",
            mode="drive",
        )
        ctx = _game_context(opened_status="reused")
        task = asyncio.create_task(harness.run("Play the game", game_context=ctx))
        await asyncio.wait_for(service.started_event.wait(), timeout=2.0)
        service.cb(
            {
                "kind": "tool_start",
                "tool": "desktop_controller",
                "args": {"code": "def run(api):\n    api.finish('probe')\n"},
            }
        )
        await asyncio.sleep(0.12)
        assert not task.done()
        assert service.aborts == 0
        assert harness.game_context == ctx
        service.fut.set_result({"ok": True, "text": "Done."})
        result = await asyncio.wait_for(task, timeout=2.0)
        assert result.status == "done"
        assert "GAME TASK" in service.prompt_text
        assert "status=reused" in service.prompt_text

    asyncio.run(go())


def test_non_game_task_has_no_watchdog_or_game_cap(monkeypatch):
    monkeypatch.setattr(pi_harness, "GAME_FIRST_TOOL_TIMEOUT_S", 0.04)

    async def go():
        service = _Service()
        service.started_event = asyncio.Event()
        harness = pi_harness.PiHarness(
            service,
            engine=_Engine(0),
            host=_Host(),
            model="muse-ember-1.1",
            effort="low",
            mode="drive",
        )
        task = asyncio.create_task(harness.run("Open the settings app"))
        await asyncio.wait_for(service.started_event.wait(), timeout=2.0)
        await asyncio.sleep(0.12)
        assert not task.done()
        assert service.aborts == 0
        assert harness.game_context is None
        assert harness._turn_limit == 0
        assert "GAME TASK" not in service.prompt_text
        service.fut.set_result({"ok": True, "text": "Done."})
        result = await asyncio.wait_for(task, timeout=2.0)
        assert result.status == "done"

    asyncio.run(go())


# ---------------------------------------------------------------- bridge syntax
def test_bridge_mjs_passes_node_syntax_check():
    node = pi_harness.pi_node_path()
    if not node:
        pytest.skip("Node.js not installed")
    proc = subprocess.run([node, "--check", str(BRIDGE)], capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, (proc.stderr or proc.stdout).strip()
