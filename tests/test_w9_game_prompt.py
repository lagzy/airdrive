"""Wave 9 generic game prompt: menu/difficulty protocol, click_text, supervisor replan, Pong hint."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import airdrive.pi_harness as pi_harness
from airdrive import game_launcher

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "airdrive" / "pi_runtime" / "bridge.mjs"


def _game_context(**overrides):
    ctx = {
        "game": "puzzle",
        "url": "https://example.com/play",
        "target_score": 25,
        "opened_foreground": True,
        "opened_backend": "browser",
        "opened_status": "opened",
    }
    ctx.update(overrides)
    return ctx


def _harness(game_context=None):
    return pi_harness.PiHarness(
        SimpleNamespace(),
        engine=SimpleNamespace(),
        host=SimpleNamespace(),
        model="muse-ember-1.1",
        effort="low",
        mode="drive",
        game_context=game_context if game_context is not None else _game_context(),
    )


def _bridge_game_prompt() -> str:
    source = BRIDGE.read_text(encoding="utf-8")
    marker = "const GAME_SYSTEM_PROMPT = `"
    start = source.index(marker) + len(marker)
    end = source.index("`;\n\nconst GAME_TOOL_NAMES", start)
    return source[start:end]


def _annotate(result, *, ctx=None):
    harness = _harness(ctx or _game_context())
    return harness._annotate_game_controller_result("desktop_controller", result)


# ---------------------------------------------------------------- prompt rules
COMMON_RULE_TOKENS = (
    "Menus: desktop_browser observe read-only.",
    "Real-time NEVER click Start/Play/ONE PLAYER/Play Solo/EASY/difficulty apart",
    "click INSIDE SAME controller (calibrates/plays/verifies/returns)",
    "Turn-based DOM OK",
    "Start FIRST; calibrate on the ACTIVE play frame (menus dim/cover boards; never on a menu)",
    "OCR miss/garbled (non-Latin)",
    "never random-key loop",
    "api.find_buttons(frame, region=playfield)",
    "api.find_buttons(frame=None,region=None)",
    "Grid calibration/start: call api.start_game(frame) to click Play (never pick buttons by area)",
    "press ONE arrow/Enter/Space, wait 300ms",
    "api.find_board_grid(frame) ONCE",
    "NEVER write fallback grid/green-mask calibration",
    "never poll 40x/~8s",
    "Define/import all names at top (no locals/getattr)",
    "OCR is multilingual (local script + English): try the exact label visible in OCR/screenshot in click_text",
    "Grid play state: every loop find_board_grid(frame)",
    "Sudden occupancy jump (>2 cells/frame or >board/3) or missing HUD = menu/death/overlay, NOT growth",
    "finish success ONLY when requested target is reached",
    "one apple is NOT score 10",
    "once started play — never return/log/finish",
    "Starting without playing = losing real time",
    "next call MUST be ONE complete menu→start→calibrate→play→verify script",
    "no menu-only calls",
    "same controller 4 rounds",
    "OCR lines+state",
    "region= clipped to canvas, never taskbar/chrome",
    "start/play/1P/difficulty/Easy..Hard/Continue/OK",
    "arrow keys+return",
    "api.click_text(label, exact=False, region=game_rect)",
    "(whole-word/split-label; exact=True falls back)",
    "easiest/default",
    "log",
    "wait 1s, VERIFY (menu gone, HUD/board/ball visible)",
    "in cropped game/menu region (not page-wide WELCOME)",
    "before play loop",
    "2-3 OCR fail -> log OCR, DO NOT blind-loop/burn budget",
    "within ~8s api.finish('blocker: menu/start button not found — <OCR text>', success=False)",
    "play not started ~8s -> abort early with visible state",
    "no idle at menus",
    "Canvas/no DOM",
    "api.find_playfield(frame=None,min_area_frac=0.03,max_edge_margin=0.03,min_fill=0.55,tol=35)->{bbox:(x0,y0,x1,y1),x0,y0,x1,y1,width,height,center:(cx,cy),area,fill,rgb}|None",
    "api.find_board_grid(frame=None,region=None)",
    "palette=top_colors(rect); occupancy=cell_fractions(...)",
    "next_frame returns frame only",
    "NEVER min/max bbox corner",
    "Vectorize per-frame cell masks",
    "api.components(mask,min_area=4,max_components=64)->list of {area,center:(x,y),bbox:(x0,y0,x1,y1 half-open),width,height,x,y,w,h alias}",
    "find_color/find_all_color same; area/center/bbox/width/height",
    "api.click_text(text,exact=True,region=None,scale=1.0,button='left')->match/None",
    "api.wait_for_text(text,timeout_ms=3000,region=None,poll_ms=150,exact=True)->match/None",
    "Playfield: pf=api.find_playfield(frame) first",
    "pf bbox=canvas",
    "if None fallback largest dark/dominant region, reject border/full-width bboxes, validate size/fill",
    "clamp blobs/score OCR/inputs inside (reject chrome/header/nav/ads)",
    "crop score/winner OCR to canvas strip/overlay only",
    "mouse pointer INSIDE playfield for mousemove",
    "before loop verify paddle blob near expected edge + mouse/key test moves it, else recalibrate/abort",
    "Overlays: check win/loss/game-over/next-level ~1s UNCONDITIONALLY",
    "small throttled canvas/center OCR or big-text pixel check",
    "NOT gated on score digits (may be unreadable)",
    "WIN/PLAY AGAIN/GAME OVER/YOU WIN/LEVEL CLEAR are large/reliable",
    "end immediately with correct result",
    "If static + no overlay/NPC/level progress a few seconds with inputs, abort early with visible_text/final frame",
    "Paddle/ball: start ONE PLAYER",
    "mouse=api.move (not click) inside canvas your side",
    "never assume left paddle yours—jiggle pointer/key, see which moves, map score side",
    "ball=SMALL MOVING blob, not largest square (static/tall dashes/score/paddles)",
    "2 frames/diff/motion or exclude center column rejects static glyphs",
    "track continuity/velocity",
    "verify score/win via HUD OCR",
    "WIN/PLAY AGAIN overlay may be opponent win",
    "success ONLY if your side won (score/winner text, paddle winning)",
    "api.finish('lost: ...', success=False)",
    "SUPERVISOR/replan",
    "log/report progress in logs/finish (score/lives/health/level; loss vs win)",
    "DO NOT rerun the same script",
    "analyze logs/visible_text/screenshot",
    "change strategy/constants/structure",
    "rewrite controller in the same task",
    "losing repeatedly (deficit/deaths)",
    "stop/return early",
    "Keep total controller calls small (<=4)",
)


def test_game_prompt_has_generic_menu_difficulty_protocol_and_click_text():
    prompt = _harness()._compose_prompt("Play the puzzle", None)
    for token in COMMON_RULE_TOKENS:
        assert token in prompt, token
    assert "First tool MUST be desktop_controller" in prompt
    assert "do NOT call desktop_skill first" in prompt
    assert not re.search(r"\b(snake|pong|tetris|flappy|autoplay|gameplay\.py)\b", prompt.lower())


def test_game_prompt_has_supervisor_replan_rule_for_loss_and_stuck():
    prompt = _harness()._compose_prompt("Play the puzzle", None)
    for token in (
        "SUPERVISOR/replan",
        "log/report progress in logs/finish (score/lives/health/level; loss vs win)",
        "DO NOT rerun the same script",
        "analyze logs/visible_text/screenshot",
        "change strategy/constants/structure",
        "rewrite controller in the same task",
        "losing repeatedly (deficit/deaths)",
        "stop/return early",
        "Keep total controller calls small (<=4)",
    ):
        assert token in prompt, token


def test_bridge_game_prompt_matches_harness_menu_and_supervisor_rules():
    harness_prompt = _harness()._compose_prompt("Play the puzzle", None)
    bridge_prompt = _bridge_game_prompt()
    for token in COMMON_RULE_TOKENS:
        assert token in bridge_prompt, token
        assert token in harness_prompt, token
    assert "no per-game hardcoding" in bridge_prompt


def test_bridge_allowed_imports_include_re():
    source = BRIDGE.read_text(encoding="utf-8")
    assert (
        "Allowed imports: numpy, PIL, math, time, random, statistics, collections, heapq, "
        "itertools, functools, json, typing, re." in source
    )


def test_game_diagnostic_next_step_is_explicit_about_running_clock():
    diag = pi_harness.GAME_DIAGNOSTIC_NEXT_STEP
    for token in (
        "STOP PROBING",
        "may already be running in real time",
        "Do NOT run another inspect/calibrate/log-only controller call",
        "full menu->start->calibrate->play loop",
        "verified win/loss/timeout",
        "If you already started the match, losing time now.",
    ):
        assert token in diag, token
    out = _annotate(
        {
            "text": "Controller done.",
            "details": {
                "ok": True,
                "elapsed_s": 8.0,
                "counts": {"frames": 4, "keys": 0, "mouse": 0},
            },
            "isError": False,
        }
    )
    assert out["text"].endswith(diag)


def test_pong_hint_has_difficulty_mouse_and_result_facts_only():
    hint = game_launcher.game_hints("pong")
    for token in (
        "ONE PLAYER",
        "api.click_text/OCR",
        "choose MOUSE (or keyboard)",
        "choose EASY",
        "do not click repeatedly on the menu",
        "RIGHT paddle",
        "LEFT paddle is the AI",
        "scoreboard left = AI, right = you",
        "INSIDE the canvas at the right paddle's x/y",
        "A match ends at 10 points: the WIN overlay appears on the RIGHT side for a player win, LEFT side for an AI win (left = AI; e.g. live 10-1 loss)",
        "Do not wait for score digits (stylized score OCR may be unreadable)",
        "check the canvas/center for a WIN/PLAY AGAIN overlay about every ~1s independent of score parsing",
        "decide immediately from its side/score or visible_text",
        "call api.finish('Match won', success=True) only for a right/player win",
        "api.finish('Match lost', success=False) immediately for a left/AI win",
        "If PLAY AGAIN appears after a loss, only replay if time remains; otherwise finish the loss immediately",
        "black game canvas is the playfield inside the page",
        "pf=api.find_playfield(frame)",
        "never use page-wide/full-width regions",
        "RIGHT paddle (J) near the canvas right edge",
        "score digits are at the top INSIDE the black canvas",
        "Ignore page header/nav text and numbers such as 'Pong Game' / '30 Pong' / ads",
        "never OCR score or winner from full-page/full-width regions",
        "Mouse control uses api.move (NOT api.click) INSIDE the canvas at the right paddle's x/y",
        "SMALL MOVING blob",
        "center-line dashes/score digits/paddles are static or tall",
        "use two frames or api.diff/motion",
        "exclude the center column",
        "track by continuity/velocity",
        "never pick the largest square blob without checking motion",
        "Never claim a win on a loss overlay",
        "Track the ball",
        "align your paddle each rally",
        "api.finish('Match won', success=True)",
        "api.finish('Match lost', success=False)",
        "Never claim a win on a loss overlay",
    ):
        assert token in hint, token
    assert not re.search(r"\b\d{2,4}\s*,\s*\d{2,4}\b", hint)
    assert game_launcher.game_hints("color blocks") == ""

    pong_prompt = _harness(_game_context(game="pong"))._compose_prompt("play pong", None)
    assert "Game manual/UI hints" in pong_prompt
    assert "choose EASY" in pong_prompt
    assert "Menus: desktop_browser observe read-only." in pong_prompt
    assert "SUPERVISOR/replan" in pong_prompt


# ---------------------------------------------------------------- annotate
def test_annotate_supervisor_note_for_stopped_controller_with_visible_text():
    result = {
        "text": "Controller stopped in 4.20s: frames=10, keys=1, mouse=0.",
        "details": {
            "ok": False,
            "status": "stopped",
            "elapsed_s": 4.2,
            "counts": {"frames": 10, "keys": 1, "mouse": 0},
            "visible_text": ["DIFFICULTY", "Easy", "Normal", "Hard"],
        },
        "isError": True,
    }
    out = _annotate(result)
    assert "SUPERVISOR (replan now)" in out["text"]
    assert "DO NOT rerun the same script unchanged" in out["text"]
    assert "visible_text: DIFFICULTY | Easy | Normal | Hard" in out["text"]
    assert not out.get("terminate")
    assert result["text"] == "Controller stopped in 4.20s: frames=10, keys=1, mouse=0."


@pytest.mark.parametrize(
    "details",
    [
        {"ok": False, "status": "error", "elapsed_s": 2.0, "counts": {"keys": 1}},
        {"ok": False, "status": "timeout", "timed_out": True, "elapsed_s": 30.0, "counts": {"keys": 3}},
        {"ok": False, "status": "stopped", "stop_reason": "stalled", "elapsed_s": 12.0},
        {"ok": False, "status": "stopped", "stop_reason": "target_lost", "elapsed_s": 6.0},
        {"ok": False, "status": "stopped", "stop_reason": "repeat_loop", "elapsed_s": 5.0},
    ],
)
def test_annotate_supervisor_note_for_error_timeout_or_abnormal_stop(details):
    result = {"text": "Controller ended.", "details": details, "isError": True}
    out = _annotate(result)
    assert "SUPERVISOR (replan now)" in out["text"]
    assert not out.get("terminate")


@pytest.mark.parametrize(
    "result",
    [
        {
            "text": "Controller finished.",
            "details": {
                "ok": True,
                "status": "finished",
                "elapsed_s": 12.0,
                "counts": {"keys": 4, "mouse": 2},
                "logs": ["score 0-10 loss"],
            },
            "isError": False,
        },
        {
            "text": "Controller finished.",
            "details": {
                "ok": True,
                "status": "finished",
                "elapsed_s": 12.0,
                "counts": {"keys": 4},
                "logs": ["repeat_click detected 6 times"],
            },
            "isError": False,
        },
        {
            "text": "Controller finished.",
            "details": {
                "ok": True,
                "status": "finished",
                "elapsed_s": 12.0,
                "counts": {"keys": 4},
                "visible_text": ["YOU LOSE", "PLAY AGAIN"],
            },
            "isError": False,
        },
        {
            "text": "Controller finished. Result: lost 2-10",
            "details": {"ok": True, "status": "finished", "elapsed_s": 12.0, "counts": {"keys": 4}},
            "isError": False,
        },
        {
            "text": "Controller finished.",
            "details": {
                "ok": True,
                "status": "finished",
                "elapsed_s": 12.0,
                "counts": {"keys": 4},
                "logs": ["stalled: health 0, no score progress"],
            },
            "isError": False,
        },
    ],
)
def test_annotate_supervisor_note_for_loss_stall_or_repeat_click(result):
    out = _annotate(result)
    assert "SUPERVISOR (replan now)" in out["text"]
    assert "DO NOT rerun the same script unchanged" in out["text"]
    assert not out.get("terminate")


def test_annotate_supervisor_visible_text_dedups_ocr_entries():
    result = {
        "text": "Controller stopped.",
        "details": {
            "ok": False,
            "status": "stopped",
            "elapsed_s": 3.0,
            "visible_text": [
                {"text": "EASY"},
                {"text": "EASY"},
                {"text": "MOUSE CONTROL"},
                {"text": "START"},
            ],
        },
        "isError": True,
    }
    out = _annotate(result)
    assert "visible_text: EASY | MOUSE CONTROL | START" in out["text"]


def test_annotate_clean_run_keeps_normal_next_step_without_supervisor():
    result = {
        "text": "Controller finished.",
        "details": {
            "ok": True,
            "status": "finished",
            "elapsed_s": 9.5,
            "counts": {"frames": 20, "keys": 2, "mouse": 1},
            "logs": ["score 5-3 win, level 2"],
        },
        "isError": False,
    }
    out = _annotate(result)
    assert "SUPERVISOR" not in out["text"]
    assert out["text"].endswith(pi_harness.GAME_COMPLETE_NEXT_STEP)


def test_annotate_bogus_success_rejection_still_applies():
    result = {
        "text": "Controller finished.",
        "terminate": True,
        "details": {
            "ok": True,
            "status": "finished",
            "success": True,
            "elapsed_s": 0.2,
            "counts": {"frames": 1, "keys": 0, "mouse": 0},
        },
        "isError": False,
    }
    out = _annotate(result)
    assert out["terminate"] is False
    assert out["details"]["success"] is False
    assert out["details"].get("success_rejected") is True
    assert pi_harness.GAME_SUCCESS_REJECTED_NOTE in out["text"]
    assert pi_harness.GAME_DIAGNOSTIC_NEXT_STEP in out["text"]
    assert "SUPERVISOR" not in out["text"]


def test_annotate_verified_success_and_steered_are_left_untouched():
    verified = {
        "text": "Controller finished.",
        "terminate": True,
        "details": {
            "ok": True,
            "status": "finished",
            "success": True,
            "elapsed_s": 9.0,
            "counts": {"keys": 3, "mouse": 2},
        },
        "isError": False,
    }
    out = _annotate(verified)
    assert out["text"] == "Controller finished."
    assert out["terminate"] is True
    assert "SUPERVISOR" not in out["text"]

    steered = {
        "text": "Controller stopped early because the user sent a new instruction. Do not retry it.",
        "details": {"ok": False, "status": "steered", "elapsed_s": 3.0, "counts": {"keys": 1}},
        "isError": True,
    }
    out = _annotate(steered)
    assert out["text"] == steered["text"]
    assert "SUPERVISOR" not in out["text"]
