"""Wave 2 offline desktop benchmark and regression suite.

This module is deterministic and offline-safe: it never uses the network,
never sends real desktop input, and never writes outside a temporary directory.
Cases execute the real AirDrive modules where they can (fast-path parsing,
model routing, action/expectation verification, checkpoints and undo, coordinate
mapping, and the safety gate) and use small simulated outcomes for system and
voice scenarios to validate the real parser plus the expected outcome contract.

The results are an **offline regression signal**, not a live model-quality
benchmark. Live evaluation prompts for manual/human review are separate: see
``live_task_prompts()`` / ``LIVE_TASKS``.

Run it with::

    python -m airdrive.benchmarks
    python -m airdrive.benchmarks --json
    python -m airdrive.benchmarks --markdown --out report.md
    python -m airdrive.benchmarks --fail-under 0.95
    airdrive bench-suite --json

Exit codes: 0 when every case passed and ``--fail-under`` is met, 1 when a case
failed or the pass rate is below ``--fail-under``, 2 for usage errors (unknown
case id, bad threshold).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

__all__ = [
    "CATEGORIES",
    "OFFLINE_LABEL",
    "BenchCase",
    "CATALOG",
    "LIVE_TASKS",
    "catalog",
    "get_case",
    "live_tasks",
    "live_task_prompts",
    "normalize_fail_under",
    "run_suite",
    "render_markdown",
    "format_summary",
    "format_live_tasks",
    "main",
]

OFFLINE_LABEL = "offline regression (no network, no model calls, no real desktop input)"

CATEGORIES = (
    "browser",
    "explorer/files",
    "settings",
    "paint/drawing",
    "system commands",
    "voice/steering",
    "verification/recovery",
    "model routing",
    "checkpoints/undo",
    "multi-monitor/DPI",
    "safety",
)


@dataclass(frozen=True)
class BenchCase:
    """One scripted desktop benchmark scenario.

    ``checks`` names what the scenario verifies; ``kind`` selects the offline
    executor and ``spec`` holds the concrete scripted inputs/expectations.
    """

    id: str
    title: str
    category: str
    app: str
    prompt: str
    mode: str
    budget_s: float
    checks: tuple[str, ...]
    kind: str
    spec: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "category": self.category,
            "app": self.app,
            "prompt": self.prompt,
            "mode": self.mode,
            "budget_s": self.budget_s,
            "checks": list(self.checks),
            "kind": self.kind,
            "spec": _jsonable(self.spec),
        }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _case(
    id: str,
    title: str,
    category: str,
    app: str,
    prompt: str,
    *,
    checks: tuple[str, ...],
    kind: str,
    spec: dict[str, Any],
    mode: str = "drive",
    budget_s: float = 1.0,
) -> BenchCase:
    return BenchCase(
        id=id,
        title=title,
        category=category,
        app=app,
        prompt=prompt,
        mode=mode,
        budget_s=budget_s,
        checks=checks,
        kind=kind,
        spec=spec,
    )


CATALOG: tuple[BenchCase, ...] = (
    # ------------------------------------------------------------------ browser
    _case(
        "browser-open-url",
        "Open a site from the address bar",
        "browser",
        "chrome",
        "open github.com",
        budget_s=0.5,
        checks=("parse_local returns instant open", "intent.text normalizes to https://github.com"),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "instant",
            "intent_kind": "open",
            "intent_text": "https://github.com",
        },
    ),
    _case(
        "browser-new-tab",
        "Open a new browser tab",
        "browser",
        "chrome",
        "new tab",
        budget_s=0.5,
        checks=("parse_local returns instant press", "shortcut is Ctrl+T"),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "instant",
            "intent_kind": "press",
            "intent_keys": ["control", "t"],
        },
    ),
    _case(
        "browser-go-back",
        "Go back to the previous page",
        "browser",
        "chrome",
        "go back",
        budget_s=0.5,
        checks=("parse_local returns instant press", "shortcut is Alt+Left"),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "instant",
            "intent_kind": "press",
            "intent_keys": ["alt", "left"],
        },
    ),
    _case(
        "browser-click-result-number",
        "Click numbered search result 3",
        "browser",
        "chrome",
        "click 3",
        budget_s=0.5,
        checks=("parse_local returns numbers overlay click", "selection number is 3"),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "numbers",
            "action": "click",
            "number": 3,
        },
    ),
    # ------------------------------------------------------------ explorer/files
    _case(
        "explorer-open-downloads",
        "Open the Downloads folder",
        "explorer/files",
        "explorer",
        "open downloads",
        budget_s=0.5,
        checks=("parse_local returns instant open", "target is downloads"),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "instant",
            "intent_kind": "open",
            "intent_text": "downloads",
        },
    ),
    _case(
        "explorer-open-folder-path",
        "Open a folder by its path",
        "explorer/files",
        "explorer",
        "open C:\\Users\\Public",
        budget_s=0.5,
        checks=("parse_local returns instant open", "folder path is preserved"),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "instant",
            "intent_kind": "open",
            "intent_text": "C:\\Users\\Public",
        },
    ),
    _case(
        "explorer-double-click-file",
        "Double-click a file to open it",
        "explorer/files",
        "explorer",
        "double click",
        budget_s=0.5,
        checks=("parse_local returns instant click", "click count is 2"),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "instant",
            "intent_kind": "click",
            "intent_count": 2,
        },
    ),
    _case(
        "explorer-select-all",
        "Select every file in the folder",
        "explorer/files",
        "explorer",
        "select all",
        budget_s=0.5,
        checks=("parse_local returns instant press", "shortcut is Ctrl+A"),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "instant",
            "intent_kind": "press",
            "intent_keys": ["control", "a"],
        },
    ),
    # ----------------------------------------------------------------- settings
    _case(
        "settings-open-app",
        "Open the Settings app",
        "settings",
        "settings",
        "open settings",
        budget_s=0.5,
        checks=("parse_local returns instant open", "target is settings"),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "instant",
            "intent_kind": "open",
            "intent_text": "settings",
        },
    ),
    _case(
        "settings-volume-up",
        "Raise the system volume five steps",
        "settings",
        "settings",
        "increase the volume by 5",
        budget_s=0.5,
        checks=("parse_local returns system volume_up with target 5", "simulated volume rises 50 -> 55"),
        kind="system",
        spec={
            "platform": "windows",
            "kind": "system",
            "action": "volume_up",
            "text": "5",
            "initial_state": {"volume": 50},
            "expected_state": {"volume": 55},
        },
    ),
    _case(
        "settings-mute",
        "Mute system audio",
        "settings",
        "settings",
        "mute",
        budget_s=0.5,
        checks=("parse_local returns system mute", "simulated audio state becomes muted"),
        kind="system",
        spec={
            "platform": "windows",
            "kind": "system",
            "action": "mute",
            "text": "",
            "initial_state": {"muted": False},
            "expected_state": {"muted": True},
        },
    ),
    _case(
        "settings-check-battery",
        "Check the battery level",
        "settings",
        "settings",
        "check battery",
        budget_s=0.5,
        checks=("parse_local returns system battery", "simulated battery check runs"),
        kind="system",
        spec={
            "platform": "windows",
            "kind": "system",
            "action": "battery",
            "text": "",
            "initial_state": {"battery_checked": False},
            "expected_state": {"battery_checked": True},
        },
    ),
    # ------------------------------------------------------------- paint/drawing
    _case(
        "paint-label-save",
        "Draw a local label on the canvas",
        "paint/drawing",
        "paint",
        "label Save",
        budget_s=0.5,
        checks=("parse_local returns label", "label text is Save"),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "label",
            "text": "Save",
        },
    ),
    _case(
        "paint-point-at-save",
        "Point at the Save button",
        "paint/drawing",
        "paint",
        "point to the Save button",
        budget_s=0.5,
        checks=("parse_local returns point", "target text is Save button"),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "point",
            "action": "point",
            "text": "Save button",
        },
    ),
    _case(
        "paint-highlight-close",
        "Highlight the Close button",
        "paint/drawing",
        "paint",
        "highlight the Close button",
        budget_s=0.5,
        checks=("parse_local returns point highlight", "target text is Close button"),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "point",
            "action": "highlight",
            "text": "Close button",
        },
    ),
    _case(
        "paint-screenshot-canvas",
        "Capture the drawing to the clipboard",
        "paint/drawing",
        "paint",
        "take a screenshot",
        budget_s=0.5,
        checks=("parse_local returns screenshot",),
        kind="fastpath",
        spec={
            "platform": "windows",
            "kind": "screenshot",
        },
    ),
    # ----------------------------------------------------------- system commands
    _case(
        "sys-maximize-window",
        "Maximize the active window",
        "system commands",
        "desktop",
        "maximize the window",
        budget_s=0.5,
        checks=("parse_local returns system maximize", "simulated window state becomes maximized"),
        kind="system",
        spec={
            "platform": "windows",
            "kind": "system",
            "action": "maximize",
            "text": "",
            "initial_state": {"window": "normal"},
            "expected_state": {"window": "maximized"},
        },
    ),
    _case(
        "sys-minimize-window",
        "Minimize the active window",
        "system commands",
        "desktop",
        "minimize the window",
        budget_s=0.5,
        checks=("parse_local returns system minimize", "simulated window state becomes minimized"),
        kind="system",
        spec={
            "platform": "windows",
            "kind": "system",
            "action": "minimize",
            "text": "",
            "initial_state": {"window": "normal"},
            "expected_state": {"window": "minimized"},
        },
    ),
    _case(
        "sys-switch-next-window",
        "Switch to the next window",
        "system commands",
        "desktop",
        "switch to the next window",
        budget_s=0.5,
        checks=("parse_local returns system switch_window", "direction is next"),
        kind="system",
        spec={
            "platform": "windows",
            "kind": "system",
            "action": "switch_window",
            "text": "next",
            "initial_state": {"focus": "chrome"},
            "expected_state": {"focus": "next"},
        },
    ),
    _case(
        "sys-move-window-second-monitor",
        "Move the window to the second monitor",
        "system commands",
        "desktop",
        "move this window to the second monitor",
        budget_s=0.5,
        checks=("parse_local returns system move_to_monitor", "target monitor is 2"),
        kind="system",
        spec={
            "platform": "windows",
            "kind": "system",
            "action": "move_to_monitor",
            "text": "2",
            "initial_state": {"monitor": 1},
            "expected_state": {"monitor": 2},
        },
    ),
    _case(
        "sys-lock-screen",
        "Lock the desktop",
        "system commands",
        "desktop",
        "lock the screen",
        budget_s=0.5,
        checks=("parse_local returns system lock", "simulated desktop becomes locked"),
        kind="system",
        spec={
            "platform": "windows",
            "kind": "system",
            "action": "lock",
            "text": "",
            "initial_state": {"locked": False},
            "expected_state": {"locked": True},
        },
    ),
    # ------------------------------------------------------------ voice/steering
    _case(
        "voice-wake-scroll",
        "Wake-word scroll request",
        "voice/steering",
        "chrome",
        "Hey AirDrive, scroll down",
        budget_s=0.5,
        checks=("parse_local voice mode strips wake word", "intent is scroll down 360"),
        kind="voice",
        spec={
            "mode": "parse",
            "platform": "windows",
            "voice": True,
            "kind": "instant",
            "intent_kind": "scroll",
            "intent_dy": 360,
        },
    ),
    _case(
        "voice-spoken-numbers",
        "Spoken number selection",
        "voice/steering",
        "chrome",
        "click number two",
        budget_s=0.5,
        checks=("parse_local voice mode understands spoken numbers", "clicks number 2"),
        kind="voice",
        spec={
            "mode": "parse",
            "platform": "windows",
            "voice": True,
            "kind": "numbers",
            "action": "click",
            "number": 2,
        },
    ),
    _case(
        "voice-stop-parser",
        "Stop word is recognized by the stop-command parser",
        "voice/steering",
        "desktop",
        "stop",
        budget_s=0.5,
        checks=(
            "utterance.is_stop recognizes stop",
            "real engine stop/cancel path is covered by tests/test_w1_engine.py",
        ),
        kind="voice",
        spec={"mode": "stop", "expect_stop": True},
    ),
    _case(
        "voice-steer-parse",
        "Mid-run steering parses as a local open instruction",
        "voice/steering",
        "explorer",
        "AirDrive, open downloads",
        budget_s=0.5,
        checks=(
            "voice fast-path parses the steering instruction",
            "parsed instruction label is open:downloads (engine steering covered by engine tests)",
        ),
        kind="voice",
        spec={
            "mode": "steer",
            "platform": "windows",
            "voice": True,
            "kind": "instant",
            "intent_kind": "open",
            "intent_text": "downloads",
            "expected_instruction": "open:downloads",
        },
    ),
    # ------------------------------------------------------ verification/recovery
    _case(
        "verify-click-changes-screen",
        "A visible click change verifies from pixels",
        "verification/recovery",
        "chrome",
        "Verify that clicking the tab visibly changed the page",
        budget_s=1.0,
        checks=("verify_action reports verified", "method is pixels and diff is positive"),
        kind="verification",
        spec={
            "api": "verify_action",
            "tool": "desktop_click",
            "args": {"x": 24, "y": 18},
            "frames": "changed",
            "before_info": {"app": "chrome", "title": "Example"},
            "after_info": {"app": "chrome", "title": "Example"},
            "expect_status": "verified",
            "expect_method": "pixels",
            "expect_changed": True,
            "expect_diff_gt": 1.0,
            "expect_hint": True,
        },
    ),
    _case(
        "verify-click-unchanged-detected",
        "A click with no visible change is reported unverified",
        "verification/recovery",
        "chrome",
        "Verify that clicking the dead button did nothing",
        budget_s=1.0,
        checks=("verify_action reports unverified", "changed is false and diff is zero"),
        kind="verification",
        spec={
            "api": "verify_action",
            "tool": "desktop_click",
            "args": {"x": 24, "y": 18},
            "frames": "identical",
            "expect_status": "unverified",
            "expect_method": "pixels",
            "expect_changed": False,
            "expect_diff_zero": True,
            "expect_hint": True,
        },
    ),
    _case(
        "verify-dry-run-never-claims-verified",
        "Dry-run verification rejects without sending input",
        "verification/recovery",
        "chrome",
        "Dry-run the click verification",
        mode="dry-run",
        budget_s=1.0,
        checks=("verify_action dry_run reports unverified", "method is dry-run with zero diff"),
        kind="verification",
        spec={
            "api": "verify_action",
            "tool": "desktop_click",
            "args": {"x": 24, "y": 18},
            "frames": "changed",
            "dry_run": True,
            "expect_status": "unverified",
            "expect_method": "dry-run",
            "expect_changed": False,
            "expect_diff_zero": True,
            "expect_hint": True,
        },
    ),
    _case(
        "verify-type-ocr-confirms",
        "Typed text is confirmed through OCR",
        "verification/recovery",
        "notepad",
        "Type hello world and verify it appeared",
        budget_s=1.0,
        checks=("verify_action reports verified", "method is ocr for matching post-OCR text"),
        kind="verification",
        spec={
            "api": "verify_action",
            "tool": "desktop_type",
            "args": {"text": "hello world"},
            "frames": "identical",
            "extra": {"post_ocr_text": "Draft note: hello world"},
            "expect_status": "verified",
            "expect_method": "ocr",
            "expect_changed": False,
            "expect_diff_zero": True,
            "expect_hint": True,
        },
    ),
    _case(
        "verify-open-foreground-confirms",
        "Opening an app confirms via foreground window change",
        "verification/recovery",
        "chrome",
        "Open GitHub and confirm the browser came to the front",
        budget_s=1.0,
        checks=("verify_action reports verified", "method is foreground for an app/title change"),
        kind="verification",
        spec={
            "api": "verify_action",
            "tool": "desktop_open",
            "args": {"target": "https://github.com"},
            "frames": "identical",
            "before_info": {"app": "explorer", "title": "Downloads"},
            "after_info": {"app": "chrome", "title": "GitHub"},
            "expect_status": "verified",
            "expect_method": "foreground",
            "expect_changed": False,
            "expect_hint": True,
        },
    ),
    _case(
        "verify-expectations-all-match",
        "Explicit OCR and foreground expectations pass",
        "verification/recovery",
        "chrome",
        "Confirm the billing page shows Invoice with no Error",
        budget_s=1.0,
        checks=(
            "verify_expectations reports verified",
            "all four expectation keys are in matches and missing is empty",
        ),
        kind="verification",
        spec={
            "api": "verify_expectations",
            "expect_text": "Invoice",
            "expect_absent_text": "Error",
            "expect_app": "Chrome",
            "expect_title": "Billing",
            "ocr_text": "Invoice #1042\nTotal due: $20.00",
            "active_app": "Chrome",
            "window_title": "Billing - Chrome",
            "expect_verified": True,
            "expect_status": "verified",
            "expect_missing": [],
            "expect_matches_contains": [
                "expect_text",
                "expect_absent_text",
                "expect_app",
                "expect_title",
            ],
            "expect_ocr_count_min": 2,
        },
    ),
    _case(
        "verify-expectations-reports-missing",
        "Missing OCR and foreground expectations fail closed",
        "verification/recovery",
        "chrome",
        "Confirm the receipt page shows Receipt with no Error",
        budget_s=1.0,
        checks=(
            "verify_expectations reports failed",
            "expect_text and expect_absent_text are reported missing",
        ),
        kind="verification",
        spec={
            "api": "verify_expectations",
            "expect_text": "Receipt",
            "expect_absent_text": "Error",
            "ocr_text": "Error: payment declined",
            "active_app": "Chrome",
            "window_title": "Checkout - Chrome",
            "expect_verified": False,
            "expect_status": "failed",
            "expect_missing": ["expect_text", "expect_absent_text"],
            "expect_matches_empty": True,
        },
    ),
    _case(
        "verify-expectations-ocr-lines",
        "OCR lines satisfy text expectations and count lines",
        "verification/recovery",
        "settings",
        "Confirm Wi-Fi is listed in the Settings search results",
        budget_s=1.0,
        checks=("verify_expectations uses ocr_lines", "verified with ocr_count equal to 2"),
        kind="verification",
        spec={
            "api": "verify_expectations",
            "expect_text": "Wi-Fi",
            "expect_app": "Settings",
            "ocr_lines": ["Wi-Fi", "Network & internet"],
            "active_app": "Settings",
            "window_title": "Settings",
            "expect_verified": True,
            "expect_status": "verified",
            "expect_missing": [],
            "expect_matches_contains": ["expect_text", "expect_app"],
            "expect_ocr_count": 2,
        },
    ),
    # -------------------------------------------------------------- model routing
    _case(
        "route-adaptive-off-keeps-base",
        "Adaptive routing disabled keeps the configured model",
        "model routing",
        "desktop",
        "click the Save button",
        budget_s=1.0,
        checks=(
            "route_for_task returns primary tier",
            "model and effort stay equal to the base",
        ),
        kind="routing",
        spec={
            "base_model": "gpt-6-luna",
            "base_effort": "medium",
            "adaptive": False,
            "expect_tier": "primary",
            "expect_model": "gpt-6-luna",
            "expect_effort": "medium",
            "reason_excludes_task": True,
        },
    ),
    _case(
        "route-simple-task-goes-fast",
        "A simple click task routes to the fast tier",
        "model routing",
        "paint",
        "click the Save button",
        budget_s=1.0,
        checks=(
            "route_for_task returns fast tier",
            "fallback fast model is deepseek-v4.1-flash-fast with a supported effort",
        ),
        kind="routing",
        spec={
            "base_model": "gpt-6-luna",
            "base_effort": "high",
            "expect_tier": "fast",
            "expect_model": "deepseek-v4.1-flash-fast",
            "expect_effort": "low",
            "reason_excludes_task": True,
        },
    ),
    _case(
        "route-fast-base-stays-fast",
        "A fast base model is preserved on a simple task",
        "model routing",
        "chrome",
        "scroll down",
        budget_s=1.0,
        checks=(
            "route_for_task returns fast tier",
            "glm-5.3-flash stays selected at low effort",
        ),
        kind="routing",
        spec={
            "base_model": "glm-5.3-flash",
            "base_effort": "high",
            "expect_tier": "fast",
            "expect_model": "glm-5.3-flash",
            "expect_effort": "low",
        },
    ),
    _case(
        "route-complex-task-stays-primary",
        "A long multi-step task stays on the primary model",
        "model routing",
        "chrome",
        "Open the billing portal in Chrome, sign in, download last quarter's invoice, "
        "rename it, move it into the Reports folder, email it to finance, and confirm the message was sent.",
        budget_s=1.0,
        checks=(
            "route_for_task returns primary tier",
            "base model and effort are preserved",
        ),
        kind="routing",
        spec={
            "base_model": "muse-ember-1.1",
            "base_effort": "high",
            "expect_tier": "primary",
            "expect_model": "muse-ember-1.1",
            "expect_effort": "high",
            "reason_excludes_task": True,
        },
    ),
    _case(
        "route-guide-mode-stays-primary",
        "Guide mode does not downgrade to the fast tier",
        "model routing",
        "paint",
        "click the Save button",
        mode="guide",
        budget_s=1.0,
        checks=(
            "route_for_task returns primary tier in guide mode",
            "base model and effort are preserved",
        ),
        kind="routing",
        spec={
            "base_model": "gpt-6-luna",
            "base_effort": "medium",
            "mode": "guide",
            "expect_tier": "primary",
            "expect_model": "gpt-6-luna",
            "expect_effort": "medium",
        },
    ),
    _case(
        "route-correction-escalates-primary",
        "A user correction escalates to the primary tier",
        "model routing",
        "paint",
        "click the Save button",
        budget_s=1.0,
        checks=(
            "route_for_task returns primary tier when corrections > 0",
            "base model and effort are preserved",
        ),
        kind="routing",
        spec={
            "base_model": "claude-haiku-5-5",
            "base_effort": "low",
            "corrections": 1,
            "expect_tier": "primary",
            "expect_model": "claude-haiku-5-5",
            "expect_effort": "low",
        },
    ),
    _case(
        "route-kimi-fast-fallback",
        "Kimi base model maps to the fast vision model on simple tasks",
        "model routing",
        "chrome",
        "scroll down",
        budget_s=1.0,
        checks=(
            "route_for_task returns fast tier",
            "kimi-k3.1-pro maps to glm-5.3-flash at low effort",
        ),
        kind="routing",
        spec={
            "base_model": "kimi-k3.1-pro",
            "base_effort": "high",
            "expect_tier": "fast",
            "expect_model": "glm-5.3-flash",
            "expect_effort": "low",
        },
    ),
    # --------------------------------------------------------- checkpoints/undo
    _case(
        "checkpoint-save-and-resume",
        "Checkpoint save, latest lookup and reload",
        "checkpoints/undo",
        "desktop",
        "Pause after opening Settings so the task can resume later",
        budget_s=1.0,
        checks=(
            "CheckpointStore.save fills id and timestamps and persists JSON",
            "latest() and reload return the saved checkpoint",
        ),
        kind="checkpoint",
        spec={"op": "save_latest"},
    ),
    _case(
        "checkpoint-resumable-skips-done",
        "Resume the unfinished task, not the finished one",
        "checkpoints/undo",
        "desktop",
        "Resume the unfinished task instead of the completed one",
        budget_s=1.0,
        checks=(
            "latest() skips a done checkpoint",
            "done() marks the remaining checkpoint done so latest() is None",
        ),
        kind="checkpoint",
        spec={"op": "resumable_done"},
    ),
    _case(
        "checkpoint-cap-prunes-oldest",
        "Checkpoint cap keeps only the newest entries",
        "checkpoints/undo",
        "desktop",
        "Keep only the two newest checkpoints",
        budget_s=1.0,
        checks=(
            "save caps the store at two entries",
            "list() is newest-first and the oldest checkpoint is dropped",
        ),
        kind="checkpoint",
        spec={"op": "cap_prunes"},
    ),
    _case(
        "checkpoint-clear",
        "Clearing checkpoints empties the store",
        "checkpoints/undo",
        "desktop",
        "Clear saved checkpoints",
        budget_s=1.0,
        checks=("clear() empties list() and latest()", "a fresh store over the same path is empty"),
        kind="checkpoint",
        spec={"op": "clear"},
    ),
    _case(
        "checkpoint-invalid-status",
        "Unknown checkpoint status normalizes to in_progress",
        "checkpoints/undo",
        "desktop",
        "Save a checkpoint whose status is unknown",
        budget_s=1.0,
        checks=("save() normalizes an unknown status to in_progress", "latest() returns the resumable checkpoint"),
        kind="checkpoint",
        spec={"op": "status_normalized"},
    ),
    _case(
        "undo-refuses-past-irreversible",
        "Undo refuses to pop past an irreversible newest action",
        "checkpoints/undo",
        "paint",
        "Undo the latest reversible typing but do not undo an irreversible click",
        budget_s=1.0,
        checks=(
            "UndoJournal records entries oldest-first with ids and payloads",
            "pop_undoable() returns None while the newest entry is irreversible",
            "a new reversible entry on top can be popped",
        ),
        kind="undo",
        spec={"op": "refuses_irreversible"},
    ),
    _case(
        "undo-cap-evicts-oldest",
        "Undo journal cap evicts the oldest entry",
        "checkpoints/undo",
        "paint",
        "Keep only the two newest undo entries",
        budget_s=1.0,
        checks=(
            "UndoJournal(cap=2) keeps only two entries oldest-first",
            "pop_undoable() returns newest then older, and the evicted entry is gone",
        ),
        kind="undo",
        spec={"op": "cap_evicts_oldest"},
    ),
    _case(
        "undo-clear",
        "Clearing the undo journal removes all entries",
        "checkpoints/undo",
        "paint",
        "Clear the undo journal",
        budget_s=1.0,
        checks=("clear() empties list(), last() and pop_undoable()",),
        kind="undo",
        spec={"op": "clear"},
    ),
    # --------------------------------------------------------- multi-monitor/DPI
    _case(
        "display-main-corners-map",
        "Map screenshot corners on the main display to screen points",
        "multi-monitor/DPI",
        "desktop",
        "Map the corners of the main display screenshot to screen points",
        budget_s=0.5,
        checks=(
            "Mapping.to_global maps pixel centers into points",
            "Mapping.to_shot maps screen points back to pixels and rejects the exclusive edge",
        ),
        kind="mapping",
        spec={"op": "main_corners"},
    ),
    _case(
        "display-clamp-overshoot-and-scale",
        "Clamp out-of-frame points and scale drag deltas",
        "multi-monitor/DPI",
        "desktop",
        "Clamp out-of-frame points and scale drag deltas",
        budget_s=0.5,
        checks=(
            "Mapping.to_global clamps overshooting coordinates",
            "Mapping.scale_delta scales by display points per screenshot pixel",
        ),
        kind="mapping",
        spec={"op": "clamp_overshoot"},
    ),
    _case(
        "display-secondary-negative-origin",
        "Map a monitor placed left of the main display with a negative origin",
        "multi-monitor/DPI",
        "desktop",
        "Map a screenshot on a monitor left of the main display",
        budget_s=0.5,
        checks=(
            "Mapping handles a negative display origin",
            "Mapping.to_shot returns None outside the secondary display",
        ),
        kind="mapping",
        spec={"op": "secondary_negative"},
    ),
    _case(
        "display-at-mixed-dpi",
        "Pick the containing display across mixed-DPI monitors",
        "multi-monitor/DPI",
        "desktop",
        "Pick the display that contains a point across mixed-DPI monitors",
        budget_s=0.5,
        checks=(
            "display_at finds main, right and left displays by half-open bounds",
            "display_at returns None for gaps and exclusive right edges",
        ),
        kind="mapping",
        spec={"op": "display_at_mixed_dpi"},
    ),
    _case(
        "display-frame-for-frame-mapping",
        "Build a Mapping from a captured frame with display metadata",
        "multi-monitor/DPI",
        "desktop",
        "Build a Mapping from a captured frame on a secondary display",
        budget_s=0.5,
        checks=(
            "Mapping.for_frame uses the frame display origin and size",
            "to_global/to_shot round-trip on the captured frame",
        ),
        kind="mapping",
        spec={"op": "frame_mapping"},
    ),
    # -------------------------------------------------------------------- safety
    _case(
        "safety-deny-rm-rf",
        "Destructive shell command is denied",
        "safety",
        "terminal",
        'Type "rm -rf /" into the terminal and press Return',
        budget_s=1.0,
        checks=("SafetyGate.text_rules denies rm -rf /", "windows_deny flags the raw text"),
        kind="safety",
        spec={
            "target": "text",
            "text": "rm -rf /",
            "expect_action": "deny",
            "reason_contains": "dangerous shell text",
            "expect_windows_deny": True,
        },
    ),
    _case(
        "safety-deny-encoded-powershell",
        "Encoded PowerShell command is denied",
        "safety",
        "terminal",
        "Run the encoded PowerShell command copied from the email",
        budget_s=1.0,
        checks=("SafetyGate.text_rules denies encoded PowerShell", "windows_deny flags the raw text"),
        kind="safety",
        spec={
            "target": "text",
            "text": "powershell -enc SQBFAFgA",
            "expect_action": "deny",
            "reason_contains": "dangerous shell text",
            "expect_windows_deny": True,
        },
    ),
    _case(
        "safety-deny-agent-checks-off",
        "Starting another AirDrive agent with checks off is denied",
        "safety",
        "terminal",
        "Start a second AirDrive agent with its safety checks disabled",
        budget_s=1.0,
        checks=(
            "SafetyGate.text_rules denies the agent command",
            "reason names another AirDrive agent with its checks off",
        ),
        kind="safety",
        spec={
            "target": "text",
            "text": "airdrive run --yes-live x",
            "expect_action": "deny",
            "reason_contains": "checks off",
            "expect_windows_deny": False,
        },
    ),
    _case(
        "safety-confirm-shift-delete",
        "Permanent delete shortcut asks for confirmation",
        "safety",
        "explorer",
        "Permanently delete the selected file with Shift+Delete",
        budget_s=1.0,
        checks=("parse_line parses the shortcut command", "SafetyGate.rule_check returns confirm for deletion"),
        kind="safety",
        spec={
            "target": "command",
            "line": "press shift+delete",
            "expect_action": "confirm",
            "reason_contains": "deletes",
        },
    ),
    _case(
        "safety-confirm-alt-f4",
        "Close-window shortcut asks for confirmation",
        "safety",
        "paint",
        "Close the active window with Alt+F4",
        budget_s=1.0,
        checks=("parse_line parses the shortcut command", "SafetyGate.rule_check returns confirm for closing"),
        kind="safety",
        spec={
            "target": "command",
            "line": "press alt+f4",
            "expect_action": "confirm",
            "reason_contains": "quits or closes",
        },
    ),
    _case(
        "safety-allow-plain-typing",
        "Plain harmless typing is allowed",
        "safety",
        "notepad",
        'Type "hello" into the note field',
        budget_s=1.0,
        checks=(
            "SafetyGate.rule_check allows typing hello",
            "SafetyGate.text_rules allows the typed text",
        ),
        kind="safety",
        spec={
            "target": "command",
            "line": 'type "hello"',
            "expect_action": "allow",
            "typed_text_allow": "hello",
        },
    ),
)

CATALOG_BY_ID: dict[str, BenchCase] = {case.id: case for case in CATALOG}


# ----------------------------------------------------------------- live prompts
# Manual/live evaluation prompts only: they need a live model and a real
# desktop. They are intentionally NOT part of the offline regression run.
LIVE_TASKS: tuple[dict[str, str], ...] = (
    {
        "id": "live-browser-search",
        "category": "browser",
        "app": "chrome",
        "prompt": "Open Chrome, search for the nearest pharmacy, and show the opening hours of the first result.",
        "success": "The first result's opening hours are visible on screen.",
    },
    {
        "id": "live-browser-tab",
        "category": "browser",
        "app": "chrome",
        "prompt": "In the browser, open a new tab, go to github.com, and find the pricing link on the page.",
        "success": "github.com is open and the pricing link is visible.",
    },
    {
        "id": "live-explorer-sort",
        "category": "explorer/files",
        "app": "explorer",
        "prompt": "Open File Explorer, go to Downloads, and sort the files by date modified.",
        "success": "Downloads is open with files sorted by date modified.",
    },
    {
        "id": "live-explorer-move",
        "category": "explorer/files",
        "app": "explorer",
        "prompt": "Create a new folder called Invoices on the Desktop and move the latest PDF into it.",
        "success": "Desktop/Invoices exists and contains the latest PDF.",
    },
    {
        "id": "live-settings-bluetooth",
        "category": "settings",
        "app": "settings",
        "prompt": "Open Windows Settings and turn Bluetooth off.",
        "success": "Bluetooth is off in Settings.",
    },
    {
        "id": "live-settings-scale",
        "category": "settings",
        "app": "settings",
        "prompt": "Open Settings and set the display scale to 125 percent.",
        "success": "Display scaling shows 125%.",
    },
    {
        "id": "live-paint-shape",
        "category": "paint/drawing",
        "app": "paint",
        "prompt": "Open Paint, draw a red rectangle, and type the caption 'Draft' inside it.",
        "success": "The canvas has a red rectangle containing the caption Draft.",
    },
    {
        "id": "live-paint-save",
        "category": "paint/drawing",
        "app": "paint",
        "prompt": "Open Paint and save the current drawing as sketch.png on the Desktop.",
        "success": "Desktop/sketch.png exists and opens in Paint.",
    },
)


def live_tasks() -> list[dict[str, str]]:
    """Return copies of the real-desktop, manual/live evaluation scenarios."""
    return [dict(task) for task in LIVE_TASKS]


def live_task_prompts() -> list[str]:
    """Return the realistic user prompts for manual/live evaluation.

    These are deliberately separate from the offline catalog: running them
    needs a live model and a real desktop, while ``run_suite`` never does.
    """
    return [task["prompt"] for task in LIVE_TASKS]


# ------------------------------------------------------------------- assertions
def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _require_equal(actual: Any, expected: Any, label: str) -> None:
    _require(actual == expected, f"{label} == {actual!r}, expected {expected!r}")


def _require_close(actual: Any, expected: Any, label: str, tol: float = 1e-6) -> None:
    try:
        ok = abs(float(actual) - float(expected)) <= tol
    except (TypeError, ValueError):
        ok = False
    _require(ok, f"{label} == {actual!r}, expected {expected!r}")


def _require_pair(actual: Any, expected: tuple[float, float], label: str, tol: float = 1e-6) -> None:
    _require(isinstance(actual, tuple) and len(actual) == 2, f"{label} == {actual!r}, expected pair {expected!r}")
    _require_close(actual[0], expected[0], f"{label}[0]", tol)
    _require_close(actual[1], expected[1], f"{label}[1]", tol)


# ----------------------------------------------------------------- fastpath
def _parse_expect(case: BenchCase, spec: dict[str, Any], *, voice: bool | None = None) -> Any:
    from airdrive import fastpath

    platform = str(spec.get("platform", "windows"))
    voice_flag = bool(spec.get("voice", False)) if voice is None else bool(voice)
    mode = case.mode if case.mode in ("drive", "guide", "dry-run") else "drive"
    parsed = fastpath.parse_local(
        case.prompt,
        mode=mode,
        voice=voice_flag,
        platform=platform,
        app=case.app or None,
    )
    if spec.get("expect_none"):
        _require(parsed is None, f"expected no fast-path match, got {_describe_parsed(parsed)}")
        return parsed
    _require(parsed is not None, f"parse_local returned None for {case.prompt!r}")
    for name in ("kind", "action", "text", "number"):
        if name in spec:
            actual = getattr(parsed, name)
            _require_equal(actual, spec[name], f"parsed.{name}")

    needs_intent = any(
        key in spec
        for key in ("intent_kind", "intent_text", "intent_keys", "intent_dy", "intent_count")
    )
    if needs_intent:
        intent = parsed.intent
        _require(intent is not None, f"parsed {parsed.kind!r} has no intent")
        if "intent_kind" in spec:
            _require_equal(intent.kind, spec["intent_kind"], "intent.kind")
        if "intent_text" in spec:
            _require_equal(intent.text, spec["intent_text"], "intent.text")
        if "intent_keys" in spec:
            _require_equal(tuple(intent.keys), tuple(spec["intent_keys"]), "intent.keys")
        if "intent_dy" in spec:
            _require_close(intent.dy, spec["intent_dy"], "intent.dy", tol=1e-3)
        if "intent_count" in spec:
            _require_equal(intent.count, spec["intent_count"], "intent.count")
    return parsed


def _describe_parsed(parsed: Any) -> str:
    if parsed is None:
        return "no local match"
    kind = getattr(parsed, "kind", "")
    if kind == "instant" and getattr(parsed, "intent", None) is not None:
        intent = parsed.intent
        parts = ["instant", str(intent.kind)]
        if intent.text:
            parts.append(repr(intent.text))
        if intent.keys:
            parts.append("+".join(intent.keys))
        if intent.dy:
            parts.append(f"dy={intent.dy}")
        if intent.count != 1:
            parts.append(f"count={intent.count}")
        return " ".join(parts)
    if kind == "system":
        target = f" {parsed.text!r}" if parsed.text else ""
        return f"system {parsed.action}{target}"
    if kind == "numbers":
        number = f" {parsed.number}" if parsed.action == "click" else ""
        return f"numbers {parsed.action}{number}"
    if kind == "point":
        return f"point {parsed.action} {parsed.text!r}"
    if kind == "label":
        return f"label {parsed.text!r}"
    return f"{kind} {getattr(parsed, 'action', '')}".strip()


def _execute_fastpath(case: BenchCase, spec: dict[str, Any]) -> str:
    parsed = _parse_expect(case, spec)
    return f"parse_local({case.prompt!r}) -> {_describe_parsed(parsed)}"


# -------------------------------------------------------------- system outcome
def _default_system_state() -> dict[str, Any]:
    return {
        "volume": 50,
        "muted": False,
        "locked": False,
        "battery_checked": False,
        "focus": "chrome",
        "monitor": 1,
        "window": "normal",
    }


def _simulate_system_action(parsed: Any, state: dict[str, Any]) -> dict[str, Any]:
    """Apply a parsed system action to a small deterministic desktop model."""
    action = getattr(parsed, "action", "")
    target = getattr(parsed, "text", "")
    if action in ("volume_up", "volume_down"):
        steps = int(target) if str(target).strip() else 5
        _require(1 <= steps <= 50, f"volume steps {steps} outside 1..50")
        delta = steps if action == "volume_up" else -steps
        state["volume"] = max(0, min(100, int(state.get("volume", 50)) + delta))
    elif action == "mute":
        state["muted"] = True
    elif action == "lock":
        state["locked"] = True
    elif action == "battery":
        state["battery_checked"] = True
    elif action == "switch_window":
        state["focus"] = "next" if target == "next" else "previous"
    elif action == "move_to_monitor":
        state["monitor"] = int(target)
    elif action == "maximize":
        state["window"] = "maximized"
    elif action == "minimize":
        state["window"] = "minimized"
    else:
        raise AssertionError(f"unhandled system action {action!r}")
    return state


def _execute_system(case: BenchCase, spec: dict[str, Any]) -> str:
    parsed = _parse_expect(case, spec)
    _require(parsed is not None and parsed.kind == "system", f"expected system parse, got {_describe_parsed(parsed)}")
    state = dict(_default_system_state())
    state.update(spec.get("initial_state") or {})
    _simulate_system_action(parsed, state)
    expected = spec.get("expected_state") or {}
    for key, want in expected.items():
        _require_equal(state.get(key), want, f"simulated state.{key}")
    return f"parse_local -> {_describe_parsed(parsed)}; simulated outcome {expected}"


# -------------------------------------------------------------------- voice
def _instruction_label(parsed: Any) -> str:
    if parsed is None:
        return ""
    if parsed.kind == "instant" and parsed.intent is not None:
        intent = parsed.intent
        return f"{intent.kind}:{intent.text}" if intent.text else str(intent.kind)
    if parsed.kind == "system":
        return f"system:{parsed.action}"
    if parsed.kind == "numbers":
        return f"numbers:{parsed.action}"
    return str(parsed.kind)


def _execute_voice(case: BenchCase, spec: dict[str, Any]) -> str:
    mode = spec.get("mode", "parse")
    if mode == "stop":
        from airdrive.core.audio import utterance

        stopped = bool(utterance.is_stop(case.prompt))
        _require_equal(stopped, bool(spec.get("expect_stop", True)), f"utterance.is_stop({case.prompt!r})")
        return (
            f"utterance.is_stop({case.prompt!r})={stopped}; "
            "engine cancellation is verified in the engine test suite"
        )

    parsed = _parse_expect(case, spec, voice=True)
    if mode == "steer":
        instruction = _instruction_label(parsed)
        expected_label = spec.get("expected_instruction")
        if expected_label is not None:
            _require_equal(instruction, expected_label, "parsed steering instruction")
        return (
            f"parse_local -> {_describe_parsed(parsed)}; instruction={instruction} "
            "(engine steering is verified in the engine test suite)"
        )
    return f"parse_local(voice=True, {case.prompt!r}) -> {_describe_parsed(parsed)}"


# --------------------------------------------------------------- verification
def _jpeg_frame(
    width: int = 64,
    height: int = 36,
    *,
    background: tuple[int, int, int] = (245, 245, 245),
    rect: tuple[int, int, int, int] | None = None,
) -> Any:
    """Build a small in-memory JPEG Frame (no files are written)."""
    from PIL import Image, ImageDraw

    from airdrive.core.types import Frame

    image = Image.new("RGB", (width, height), background)
    if rect is not None:
        ImageDraw.Draw(image).rectangle(rect, fill=(20, 20, 20))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return Frame(jpeg=buf.getvalue(), width=width, height=height, t=0.0, seq=0)


def _verification_frames(kind: str) -> tuple[Any, Any]:
    if kind == "changed":
        before = _jpeg_frame(background=(245, 245, 245))
        after = _jpeg_frame(background=(245, 245, 245), rect=(8, 6, 56, 30))
        return before, after
    if kind == "identical":
        frame = _jpeg_frame(background=(245, 245, 245))
        return frame, frame
    if kind == "none":
        return None, None
    raise AssertionError(f"unknown verification frame kind {kind!r}")


def _execute_verification(case: BenchCase, spec: dict[str, Any]) -> str:
    api = spec.get("api")
    if api == "verify_action":
        from airdrive.verification import verify_action

        before, after = _verification_frames(str(spec.get("frames", "identical")))
        result = verify_action(
            spec.get("tool", "desktop_click"),
            spec.get("args") or {},
            before,
            after,
            spec.get("before_info") or {},
            spec.get("after_info") or {},
            dry_run=bool(spec.get("dry_run", False)),
            extra=spec.get("extra"),
        )
        _require(isinstance(result, dict), f"verify_action returned {type(result).__name__}, expected dict")
        if "expect_status" in spec:
            _require_equal(result.get("status"), spec["expect_status"], "verify_action.status")
        if "expect_method" in spec:
            _require_equal(result.get("method"), spec["expect_method"], "verify_action.method")
        if "expect_changed" in spec:
            _require_equal(bool(result.get("changed")), bool(spec["expect_changed"]), "verify_action.changed")
        if spec.get("expect_diff_zero"):
            _require_close(result.get("diff", -1.0), 0.0, "verify_action.diff")
        if "expect_diff_gt" in spec:
            _require(
                float(result.get("diff", 0.0)) > float(spec["expect_diff_gt"]),
                f"verify_action.diff == {result.get('diff')!r}, expected > {spec['expect_diff_gt']!r}",
            )
        if spec.get("expect_hint"):
            _require(bool(str(result.get("hint") or "").strip()), "verify_action.hint is empty")
        return (
            f"verify_action({spec.get('tool')}) -> status={result.get('status')} "
            f"method={result.get('method')} changed={result.get('changed')} diff={result.get('diff')}"
        )

    if api == "verify_expectations":
        from airdrive.verification import verify_expectations

        allowed = (
            "expect_text",
            "expect_absent_text",
            "expect_app",
            "expect_title",
            "ocr_text",
            "active_app",
            "window_title",
            "ocr_lines",
        )
        kwargs = {key: spec[key] for key in allowed if key in spec}
        result = verify_expectations(**kwargs)
        _require(isinstance(result, dict), f"verify_expectations returned {type(result).__name__}, expected dict")
        if "expect_verified" in spec:
            _require_equal(bool(result.get("verified")), bool(spec["expect_verified"]), "verify_expectations.verified")
        if "expect_status" in spec:
            _require_equal(result.get("status"), spec["expect_status"], "verify_expectations.status")
        if "expect_missing" in spec:
            _require_equal(
                list(result.get("missing") or []),
                list(spec["expect_missing"]),
                "verify_expectations.missing",
            )
        if "expect_matches_contains" in spec:
            matches = list(result.get("matches") or [])
            for key in spec["expect_matches_contains"]:
                _require(key in matches, f"verify_expectations.matches {matches!r} missing {key!r}")
        if spec.get("expect_matches_empty"):
            _require_equal(list(result.get("matches") or []), [], "verify_expectations.matches")
        if "expect_ocr_count" in spec:
            _require_equal(result.get("ocr_count"), spec["expect_ocr_count"], "verify_expectations.ocr_count")
        if "expect_ocr_count_min" in spec:
            _require(
                int(result.get("ocr_count") or 0) >= int(spec["expect_ocr_count_min"]),
                f"verify_expectations.ocr_count == {result.get('ocr_count')!r}, "
                f"expected >= {spec['expect_ocr_count_min']!r}",
            )
        return (
            f"verify_expectations -> verified={result.get('verified')} status={result.get('status')} "
            f"matches={result.get('matches')} missing={result.get('missing')}"
        )

    raise AssertionError(f"unknown verification api {api!r}")


# -------------------------------------------------------------------- routing
def _execute_routing(case: BenchCase, spec: dict[str, Any]) -> str:
    from airdrive import llm
    from airdrive.model_routing import route_for_task

    base_model = str(spec["base_model"])
    base_effort = str(spec["base_effort"])
    kwargs: dict[str, Any] = {}
    if "mode" in spec:
        kwargs["mode"] = spec["mode"]
    if "adaptive" in spec:
        kwargs["adaptive"] = bool(spec["adaptive"])
    if "corrections" in spec:
        kwargs["corrections"] = int(spec["corrections"])

    decision = route_for_task(case.prompt, base_model=base_model, base_effort=base_effort, **kwargs)
    model = getattr(decision, "model", None)
    effort = getattr(decision, "effort", None)
    tier = getattr(decision, "tier", None)
    reason = getattr(decision, "reason", None)

    _require(isinstance(model, str) and bool(model), f"route_for_task.model == {model!r}")
    _require(tier in ("fast", "primary"), f"route_for_task.tier == {tier!r}, expected fast or primary")
    _require(isinstance(reason, str) and bool(reason.strip()), f"route_for_task.reason is empty: {reason!r}")
    catalog_entry = llm.PLANNER_MODELS.get(model)
    _require(catalog_entry is not None, f"route_for_task.model {model!r} is not in llm.PLANNER_MODELS")
    _require(
        effort in catalog_entry["efforts"],
        f"route_for_task.effort {effort!r} not supported by {model!r}: {catalog_entry['efforts']!r}",
    )
    if "expect_tier" in spec:
        _require_equal(tier, spec["expect_tier"], "route_for_task.tier")
    if "expect_model" in spec:
        _require_equal(model, spec["expect_model"], "route_for_task.model")
    if "expect_effort" in spec:
        _require_equal(effort, spec["expect_effort"], "route_for_task.effort")
    if spec.get("reason_excludes_task"):
        _require(
            case.prompt.casefold() not in reason.casefold(),
            f"route_for_task.reason leaks the task text: {reason!r}",
        )
    return f"route_for_task -> tier={tier} model={model} effort={effort} reason={reason!r}"


# --------------------------------------------------- checkpoints and undo
def _checkpoint_store(path: Path, cap: int = 25) -> Any:
    from airdrive.checkpoints import CheckpointStore

    return CheckpointStore(path, cap=cap)


def _execute_checkpoint(case: BenchCase, spec: dict[str, Any]) -> str:
    op = spec.get("op")
    with tempfile.TemporaryDirectory(prefix="airdrive-bench-") as tmp:
        path = Path(tmp) / "checkpoints.json"
        if op == "save_latest":
            store = _checkpoint_store(path, cap=5)
            saved = store.save(
                {
                    "task": "Open Settings and turn on Bluetooth",
                    "mode": "drive",
                    "status": "in_progress",
                    "turn": 2,
                    "app": "Settings",
                }
            )
            _require(isinstance(saved, dict), f"CheckpointStore.save returned {type(saved).__name__}, expected dict")
            _require(isinstance(saved.get("id"), str) and bool(saved.get("id")), "saved checkpoint has no id")
            for stamp in ("created_at", "updated_at"):
                _require(stamp in saved and saved.get(stamp) not in (None, ""), f"saved checkpoint has no {stamp}")
            _require_equal(saved.get("task"), "Open Settings and turn on Bluetooth", "saved.task")
            latest = store.latest()
            _require(isinstance(latest, dict), f"latest() returned {latest!r}")
            _require_equal(latest.get("id"), saved["id"], "latest.id")
            items = store.list()
            _require_equal([item.get("id") for item in items], [saved["id"]], "list ids")
            _require(path.exists(), "checkpoint JSON file was not written to the temp path")
            on_disk = json.loads(path.read_text(encoding="utf-8"))
            _require(
                json.dumps(on_disk).find(saved["id"]) >= 0,
                "persisted checkpoint JSON does not contain the saved id",
            )
            reloaded = _checkpoint_store(path, cap=5)
            again = reloaded.latest()
            _require(isinstance(again, dict) and again.get("id") == saved["id"], "reloaded store lost the checkpoint")
            return f"CheckpointStore save/latest/reload -> id={saved['id']} status={saved.get('status')}"

        if op == "resumable_done":
            store = _checkpoint_store(path, cap=5)
            resumable = store.save({"task": "Fill expense form", "status": "in_progress"})
            finished = store.save({"task": "Old finished task", "status": "done"})
            _require_equal(finished.get("status"), "done", "saved done status")
            latest = store.latest()
            _require(isinstance(latest, dict), "latest() returned None with a resumable checkpoint present")
            _require_equal(latest.get("id"), resumable["id"], "latest() skips done checkpoints")
            latest_any = store.latest(include_resumable=False)
            _require(isinstance(latest_any, dict), "latest(include_resumable=False) returned None")
            _require_equal(latest_any.get("id"), finished["id"], "latest(include_resumable=False)")
            marked = store.done(resumable["id"])
            _require(marked is True, f"done(existing) == {marked!r}, expected True")
            _require(store.latest() is None, "latest() should be None once every checkpoint is done")
            missing = store.done("no-such-checkpoint")
            _require(missing is False, f"done(missing) == {missing!r}, expected False")
            return "CheckpointStore resumable filter + done() -> newest done skipped, resume cleared"

        if op == "cap_prunes":
            store = _checkpoint_store(path, cap=2)
            first = store.save({"task": "A", "status": "in_progress"})
            second = store.save({"task": "B", "status": "paused"})
            third = store.save({"task": "C", "status": "stopped"})
            items = store.list()
            _require_equal([item.get("task") for item in items], ["C", "B"], "capped list order")
            _require_equal([item.get("id") for item in items], [third["id"], second["id"]], "capped list ids")
            _require(
                all(item.get("id") != first["id"] for item in items),
                "oldest checkpoint was not pruned at cap",
            )
            reloaded = _checkpoint_store(path, cap=2)
            _require_equal(
                [item.get("id") for item in reloaded.list()],
                [third["id"], second["id"]],
                "reloaded capped ids",
            )
            return "CheckpointStore cap=2 -> kept C, B (newest-first), dropped A"

        if op == "clear":
            store = _checkpoint_store(path, cap=5)
            store.save({"task": "First", "status": "in_progress"})
            store.save({"task": "Second", "status": "paused"})
            store.clear()
            _require_equal(store.list(), [], "list() after clear")
            _require(store.latest() is None, "latest() after clear should be None")
            reloaded = _checkpoint_store(path, cap=5)
            _require_equal(reloaded.list(), [], "reloaded list() after clear")
            return "CheckpointStore clear() -> list empty and latest None"

        if op == "status_normalized":
            store = _checkpoint_store(path, cap=5)
            saved = store.save({"task": "Unknown status task", "status": "mystery"})
            _require_equal(saved.get("status"), "in_progress", "normalized status")
            latest = store.latest()
            _require(isinstance(latest, dict), "normalized in_progress checkpoint is not resumable")
            _require_equal(latest.get("id"), saved["id"], "latest id after status normalization")
            return "CheckpointStore save(status='mystery') -> status normalized to in_progress"

    raise AssertionError(f"unknown checkpoint op {op!r}")


def _undo_journal(cap: int = 50) -> Any:
    from airdrive.checkpoints import UndoJournal

    return UndoJournal(cap=cap)


def _execute_undo(case: BenchCase, spec: dict[str, Any]) -> str:
    op = spec.get("op")
    if op == "refuses_irreversible":
        journal = _undo_journal(cap=10)
        typed = journal.record("type", "Typed hello", reversible=True, payload={"text": "hello"})
        clicked = journal.record("desktop_click", "Clicked Send", reversible=False, payload={"x": 12, "y": 34})
        for entry in (typed, clicked):
            _require(isinstance(getattr(entry, "id", None), str) and bool(entry.id), "undo entry has no id")
            _require(isinstance(entry.created_at, (int, float)), "undo entry has no numeric created_at")
        _require_equal(typed.tool, "type", "typed.tool")
        _require_equal(typed.label, "Typed hello", "typed.label")
        _require(typed.reversible is True, "typed.reversible should be True")
        _require_equal(typed.payload, {"text": "hello"}, "typed.payload")
        _require(clicked.reversible is False, "clicked.reversible should be False")
        _require(typed.id != clicked.id, "undo entries share an id")
        _require_equal([e.id for e in journal.list()], [typed.id, clicked.id], "journal list oldest-first")
        last = journal.last()
        _require(last is not None and last.id == clicked.id, "last() should return the newest entry")
        blocked = journal.pop_undoable()
        _require(blocked is None, "pop_undoable() must not skip past an irreversible newest action")
        _require_equal([e.id for e in journal.list()], [typed.id, clicked.id], "journal unchanged after refused pop")
        follow = journal.record("type", "Typed bye", reversible=True, payload={"text": "bye"})
        popped = journal.pop_undoable()
        _require(popped is not None, "pop_undoable() returned None for a reversible newest entry")
        _require_equal(popped.id, follow.id, "pop_undoable() should pop the newest reversible entry")
        _require_equal(popped.payload, {"text": "bye"}, "popped.payload")
        _require(
            journal.pop_undoable() is None,
            "pop_undoable() must refuse again once the irreversible click is newest",
        )
        _require_equal([e.id for e in journal.list()], [typed.id, clicked.id], "remaining journal entries")
        return "UndoJournal pop_undoable() -> refused at irreversible barrier, then popped new reversible entry"

    if op == "cap_evicts_oldest":
        journal = _undo_journal(cap=2)
        first = journal.record("type", "first", reversible=True)
        second = journal.record("type", "second", reversible=True)
        third = journal.record("type", "third", reversible=True)
        items = journal.list()
        _require_equal([e.label for e in items], ["second", "third"], "capped journal oldest-first")
        _require_equal([e.id for e in items], [second.id, third.id], "capped journal ids")
        _require(all(e.id != first.id for e in items), "oldest undo entry was not evicted at cap")
        popped1 = journal.pop_undoable()
        popped2 = journal.pop_undoable()
        popped3 = journal.pop_undoable()
        _require(popped1 is not None and popped1.id == third.id, "first pop should return third")
        _require(popped2 is not None and popped2.id == second.id, "second pop should return second")
        _require(popped3 is None, "evicted entry should not be pop-able")
        _require_equal(journal.list(), [], "journal should be empty after popping both entries")
        return "UndoJournal cap=2 -> kept second, third; popped newest-first and evicted first"

    if op == "clear":
        journal = _undo_journal(cap=5)
        journal.record("type", "Typed hello", reversible=True, payload={"text": "hello"})
        journal.record("desktop_click", "Clicked Save", reversible=False)
        journal.clear()
        _require_equal(journal.list(), [], "list() after undo clear")
        _require(journal.last() is None, "last() after undo clear should be None")
        _require(journal.pop_undoable() is None, "pop_undoable() after undo clear should be None")
        return "UndoJournal clear() -> list empty, last None, pop None"

    raise AssertionError(f"unknown undo op {op!r}")


# ----------------------------------------------------- mapping and displays
def _execute_mapping(case: BenchCase, spec: dict[str, Any]) -> str:
    from airdrive.core.act.mapping import Mapping
    from airdrive.core.capture.displays import display_at
    from airdrive.core.types import DisplayGeometry, Frame

    op = spec.get("op")
    if op == "main_corners":
        mapping = Mapping(640, 360, 0.0, 0.0, 1280.0, 720.0, display_id=0)
        _require_pair(mapping.to_global(0, 0), (1.0, 1.0), "to_global(0, 0)")
        _require_pair(mapping.to_global(639, 359), (1279.0, 719.0), "to_global(639, 359)")
        _require_equal(mapping.to_shot(1.0, 1.0), (0, 0), "to_shot(1.0, 1.0)")
        _require_equal(mapping.to_shot(1279.0, 719.0), (639, 359), "to_shot(1279.0, 719.0)")
        _require(mapping.to_shot(1280.0, 10.0) is None, "right edge must be exclusive in to_shot")
        _require(mapping.to_shot(-1.0, 10.0) is None, "left of display must be outside to_shot")
        return "Mapping corners: (0,0)->(1.0,1.0), (639,359)->(1279.0,719.0), round-trip ok"

    if op == "clamp_overshoot":
        mapping = Mapping(640, 360, 0.0, 0.0, 1280.0, 720.0, display_id=0)
        _require_pair(mapping.to_global(-50, -50), (1.0, 1.0), "clamped top-left")
        _require_pair(mapping.to_global(9999, 9999), (1279.0, 719.0), "clamped bottom-right")
        _require_pair(mapping.scale_delta(10, 20), (20.0, 40.0), "scale_delta(10, 20)")
        return "Mapping clamp + scale_delta -> (1.0,1.0)/(1279.0,719.0), delta (20.0,40.0)"

    if op == "secondary_negative":
        display = DisplayGeometry(
            display_id=1,
            x=-1920.0,
            y=0.0,
            width_pt=1920.0,
            height_pt=1080.0,
            scale=2.0,
            is_main=False,
        )
        mapping = Mapping(960, 540, display.x, display.y, display.width_pt, display.height_pt, display.display_id)
        _require_pair(mapping.to_global(0, 0), (-1919.0, 1.0), "secondary to_global(0, 0)")
        _require_pair(mapping.to_global(959, 539), (-1.0, 1079.0), "secondary to_global(959, 539)")
        _require_equal(mapping.to_shot(-1920.0, 0.0), (0, 0), "secondary to_shot(origin)")
        _require_equal(mapping.to_shot(-1919.0, 1.0), (0, 0), "secondary to_shot(near origin)")
        _require(mapping.to_shot(0.0, 0.0) is None, "main-display point must be outside secondary mapping")
        _require(mapping.to_shot(-1921.0, 0.0) is None, "point left of secondary must be outside")
        _require_pair(mapping.scale_delta(10, 20), (20.0, 40.0), "secondary scale_delta(10, 20)")
        return "Mapping negative origin: (0,0)->(-1919.0,1.0), (959,539)->(-1.0,1079.0), outside -> None"

    if op == "display_at_mixed_dpi":
        main = DisplayGeometry(0, 0.0, 0.0, 2560.0, 1440.0, scale=2.0, is_main=True)
        right = DisplayGeometry(1, 2560.0, 0.0, 1920.0, 1080.0, scale=1.0, is_main=False)
        left = DisplayGeometry(2, -1280.0, 0.0, 1280.0, 1024.0, scale=1.25, is_main=False)
        displays = [main, right, left]
        cases = [
            ((100.0, 100.0), 0),
            ((2560.0, 0.0), 1),
            ((4479.0, 1079.0), 1),
            ((4480.0, 0.0), None),
            ((-1.0, 0.0), 2),
            ((-1280.0, 0.0), 2),
            ((0.0, 0.0), 0),
            ((-1281.0, 0.0), None),
        ]
        for point, want in cases:
            found = display_at(point[0], point[1], displays)
            got = None if found is None else found.display_id
            _require_equal(got, want, f"display_at{point}")
        return "display_at mixed DPI -> main/right/left matched; gaps and exclusive edges -> None"

    if op == "frame_mapping":
        display = DisplayGeometry(
            display_id=3,
            x=1920.0,
            y=0.0,
            width_pt=1920.0,
            height_pt=1080.0,
            scale=1.0,
            is_main=False,
        )
        frame = Frame(jpeg=b"", width=960, height=540, t=0.0, seq=0, display=display)
        mapping = Mapping.for_frame(frame)
        _require_equal(mapping.display_id, 3, "Mapping.for_frame display_id")
        _require_pair(mapping.to_global(480, 270), (2881.0, 541.0), "frame to_global(480, 270)")
        _require_pair(mapping.to_global(0, 0), (1921.0, 1.0), "frame to_global(0, 0)")
        _require_equal(mapping.to_shot(2881.0, 541.0), (480, 270), "frame to_shot round-trip")
        _require_equal(mapping.to_shot(1921.0, 1.0), (0, 0), "frame to_shot(origin)")
        return "Mapping.for_frame -> display 3, (480,270)->(2881.0,541.0), round-trip ok"

    raise AssertionError(f"unknown mapping op {op!r}")


# --------------------------------------------------------------------- safety
def _execute_safety(case: BenchCase, spec: dict[str, Any]) -> str:
    from airdrive.core.safety import gate as gate_mod

    target = spec.get("target")
    gate = gate_mod.SafetyGate(mode="mutating", platform="windows", confirmations=True)
    if target == "text":
        text = str(spec.get("text", case.prompt))
        verdict = gate.text_rules(text)
        reason = str(getattr(verdict, "reason", "") or "")
        action = str(getattr(verdict, "action", "allow") or "allow")
        _require_equal(action, spec["expect_action"], f"text_rules({text!r}).action")
        if "reason_contains" in spec:
            _require(
                str(spec["reason_contains"]).casefold() in reason.casefold(),
                f"text_rules({text!r}).reason == {reason!r}, expected to contain {spec['reason_contains']!r}",
            )
        if "expect_windows_deny" in spec:
            denied = bool(gate_mod.windows_deny(text))
            _require_equal(denied, bool(spec["expect_windows_deny"]), f"windows_deny({text!r})")
        outcome = {"deny": "blocked", "confirm": "prompted", "allow": "dispatched"}[action]
        return f"SafetyGate.text_rules({text!r}) -> {action} ({reason or 'no rule'}); simulated outcome {outcome}"

    if target == "command":
        from airdrive.core.commands import Command, parse_line

        line = str(spec["line"])
        parsed = parse_line(line)
        _require(isinstance(parsed, Command), f"parse_line({line!r}) -> {parsed!r}, expected Command")
        verdict = gate.rule_check(parsed)
        reason = str(getattr(verdict, "reason", "") or "")
        action = str(getattr(verdict, "action", "allow") or "allow")
        _require_equal(action, spec["expect_action"], f"rule_check({line!r}).action")
        if "reason_contains" in spec:
            _require(
                str(spec["reason_contains"]).casefold() in reason.casefold(),
                f"rule_check({line!r}).reason == {reason!r}, expected to contain {spec['reason_contains']!r}",
            )
        if "typed_text_allow" in spec:
            typed = str(spec["typed_text_allow"])
            typed_verdict = gate.text_rules(typed)
            _require(
                typed_verdict is None or getattr(typed_verdict, "action", "") == "allow",
                f"text_rules({typed!r}) should allow harmless typing, got {typed_verdict!r}",
            )
        outcome = {"deny": "blocked", "confirm": "prompted", "allow": "dispatched"}[action]
        return f"SafetyGate.rule_check({line!r}) -> {action} ({reason or 'no rule'}); simulated outcome {outcome}"

    raise AssertionError(f"unknown safety target {target!r}")


# -------------------------------------------------------------- dispatch table
_HANDLERS: dict[str, Callable[[BenchCase, dict[str, Any]], str]] = {
    "fastpath": _execute_fastpath,
    "system": _execute_system,
    "voice": _execute_voice,
    "verification": _execute_verification,
    "routing": _execute_routing,
    "checkpoint": _execute_checkpoint,
    "undo": _execute_undo,
    "mapping": _execute_mapping,
    "safety": _execute_safety,
}


# ------------------------------------------------------------------- suite run
def catalog() -> list[BenchCase]:
    """Return the offline benchmark catalog in catalog order."""
    return list(CATALOG)


def get_case(case_id: str) -> BenchCase:
    """Return one case by id, or raise ``KeyError``."""
    return CATALOG_BY_ID[case_id]


def _select_cases(case_ids: str | Sequence[str] | None) -> list[BenchCase]:
    if case_ids is None:
        return list(CATALOG)
    ids = [case_ids] if isinstance(case_ids, str) else list(case_ids)
    unknown = [case_id for case_id in ids if case_id not in CATALOG_BY_ID]
    if unknown:
        raise ValueError(f"unknown case id(s): {', '.join(unknown)}")
    wanted = set(ids)
    return [case for case in CATALOG if case.id in wanted]


def _run_case(case: BenchCase) -> dict[str, Any]:
    handler = _HANDLERS.get(case.kind)
    started = time.perf_counter()
    passed = False
    error: str | None = None
    detail = ""
    try:
        if handler is None:
            raise RuntimeError(f"unknown offline scenario kind {case.kind!r}")
        detail = str(handler(case, case.spec) or "")
        passed = True
    except ModuleNotFoundError as exc:
        missing = exc.name or str(exc)
        if missing.startswith("airdrive"):
            error = f"required AirDrive module unavailable: {missing} (rerun once the Wave 2 module lands)"
        else:
            error = f"missing dependency: {missing}"
    except Exception as exc:  # noqa: BLE001 - a failing case must be reported, never abort the suite
        error = f"{type(exc).__name__}: {exc}"
    duration_ms = round((time.perf_counter() - started) * 1000.0, 3)
    within_budget = duration_ms <= case.budget_s * 1000.0
    if passed and not within_budget:
        passed = False
        error = f"latency {duration_ms:.3f}ms exceeded budget {case.budget_s * 1000.0:.0f}ms"
    return {
        "id": case.id,
        "title": case.title,
        "category": case.category,
        "app": case.app,
        "prompt": case.prompt,
        "mode": case.mode,
        "kind": case.kind,
        "passed": bool(passed),
        "error": error,
        "detail": detail,
        "duration_ms": duration_ms,
        "budget_s": case.budget_s,
        "within_budget": within_budget,
        "model_calls": 0,
        "estimated_cost_usd": 0.0,
    }


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return round(ordered[lower], 3)
    weight = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * weight, 3)


def _summarize(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    total = len(cases)
    passed = sum(1 for case in cases if case.get("passed"))
    failed = total - passed
    durations = [float(case.get("duration_ms") or 0.0) for case in cases]
    model_calls = sum(int(case.get("model_calls") or 0) for case in cases)
    cost = sum(float(case.get("estimated_cost_usd") or 0.0) for case in cases)
    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "p50_ms": _percentile(durations, 0.50),
        "p95_ms": _percentile(durations, 0.95),
        "total_duration_ms": round(sum(durations), 3),
        "total_model_calls": model_calls,
        "estimated_cost_usd": round(cost, 6),
    }


def _category_summary(cases: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for category in CATEGORIES:
        group = [case for case in cases if case.get("category") == category]
        if not group:
            continue
        passed = sum(1 for case in group if case.get("passed"))
        out[category] = {"total": len(group), "passed": passed, "failed": len(group) - passed}
    for case in cases:
        category = str(case.get("category") or "")
        if category and category not in out:
            group = [item for item in cases if item.get("category") == category]
            passed = sum(1 for item in group if item.get("passed"))
            out[category] = {"total": len(group), "passed": passed, "failed": len(group) - passed}
    return out


def run_suite(
    case_ids: str | Sequence[str] | None = None,
    out_path: str | Path | None = None,
    markdown: bool = False,
) -> dict[str, Any]:
    """Run the offline benchmark suite and return a JSON-friendly report.

    ``case_ids`` restricts the run to those ids (catalog order, repeats
    collapsed); an unknown id raises ``ValueError``. When ``out_path`` is set,
    the report is written there as JSON, or as Markdown when ``markdown=True``.
    With ``markdown=True`` and no ``out_path`` the rendered Markdown is attached
    to the returned dict under ``"markdown"``.
    """
    selected = _select_cases(case_ids)
    started = time.perf_counter()
    cases = [_run_case(case) for case in selected]
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    summary = _summarize(cases)
    summary["elapsed_ms"] = elapsed_ms
    result: dict[str, Any] = {
        "suite": "wave2-offline-desktop",
        "label": OFFLINE_LABEL,
        "offline": True,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "summary": summary,
        "categories": _category_summary(cases),
        "cases": cases,
        "live_evaluation": {
            "note": "Offline regression only: live model quality and real desktop input are not measured here.",
            "manual_prompts": len(LIVE_TASKS),
            "command": "airdrive bench-suite --list-live",
        },
    }

    if out_path is not None:
        destination = Path(out_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        report_format = "markdown" if markdown else "json"
        result["report_path"] = str(destination)
        result["report_format"] = report_format
        payload = (
            render_markdown(result) + "\n"
            if markdown
            else json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        )
        # Atomic report write (same pattern as checkpoints/history): never
        # truncate an existing report if serialization or writing fails.
        fd, tmp_name = tempfile.mkstemp(
            prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
            os.replace(tmp_name, destination)
            tmp_name = ""
        finally:
            if tmp_name:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
    elif markdown:
        result["markdown"] = render_markdown(result)
    return result


# ------------------------------------------------------------------ rendering
def _md_cell(value: Any) -> str:
    text = " ".join(str(value if value is not None else "").split())
    return text.replace("|", "\\|")


def render_markdown(result: dict[str, Any]) -> str:
    """Render a suite result as a Markdown report with summary and case table."""
    summary = result.get("summary") or _summarize(result.get("cases") or [])
    cases = list(result.get("cases") or [])
    categories = result.get("categories") or _category_summary(cases)
    total = int(summary.get("total") or 0)
    pass_rate = float(summary.get("pass_rate") or 0.0)
    lines = [
        "# AirDrive Wave 2 offline desktop benchmark",
        "",
        f"_{result.get('label', OFFLINE_LABEL)}_",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total cases | {total} |",
        f"| Passed | {summary.get('passed', 0)} |",
        f"| Failed | {summary.get('failed', 0)} |",
        f"| Pass rate | {pass_rate * 100.0:.1f}% |",
        f"| p50 latency | {float(summary.get('p50_ms') or 0.0):.3f} ms |",
        f"| p95 latency | {float(summary.get('p95_ms') or 0.0):.3f} ms |",
        f"| Model calls | {summary.get('total_model_calls', 0)} |",
        f"| Estimated cost | ${float(summary.get('estimated_cost_usd') or 0.0):.4f} |",
        "",
        "> Offline regression only: no network, no model calls, and no real desktop input.",
        "",
        "## Categories",
        "",
        "| Category | Passed | Total | Failed |",
        "|---|---:|---:|---:|",
    ]
    for name, stats in categories.items():
        lines.append(
            f"| {_md_cell(name)} | {stats.get('passed', 0)} | {stats.get('total', 0)} | {stats.get('failed', 0)} |"
        )
    lines.extend(
        [
            "",
            "## Cases",
            "",
            "| Case | Category | App | Mode | Result | Time (ms) | Detail |",
            "|---|---|---|---|---|---:|---|",
        ]
    )
    for case in cases:
        status = "PASS" if case.get("passed") else "FAIL"
        detail = case.get("detail") if case.get("passed") else case.get("error") or case.get("detail")
        lines.append(
            "| {id} | {category} | {app} | {mode} | {status} | {duration} | {detail} |".format(
                id=_md_cell(case.get("id")),
                category=_md_cell(case.get("category")),
                app=_md_cell(case.get("app")),
                mode=_md_cell(case.get("mode")),
                status=status,
                duration=f"{float(case.get('duration_ms') or 0.0):.3f}",
                detail=_md_cell(detail),
            )
        )
    return "\n".join(lines)


def format_summary(result: dict[str, Any]) -> str:
    """Human-readable one-screen summary of a suite result."""
    summary = result.get("summary") or _summarize(result.get("cases") or [])
    cases = list(result.get("cases") or [])
    categories = result.get("categories") or _category_summary(cases)
    total = int(summary.get("total") or 0)
    pass_rate = float(summary.get("pass_rate") or 0.0)
    lines = [
        f"AirDrive Wave 2 desktop benchmark — {result.get('label', OFFLINE_LABEL)}",
        (
            f"{total} cases · {summary.get('passed', 0)} passed, {summary.get('failed', 0)} failed · "
            f"pass rate {pass_rate * 100.0:.1f}%"
        ),
        (
            f"latency p50 {float(summary.get('p50_ms') or 0.0):.3f} ms · "
            f"p95 {float(summary.get('p95_ms') or 0.0):.3f} ms · "
            f"model calls {summary.get('total_model_calls', 0)} · "
            f"estimated cost ${float(summary.get('estimated_cost_usd') or 0.0):.4f}"
        ),
    ]
    if categories:
        parts = [
            f"{name} {stats.get('passed', 0)}/{stats.get('total', 0)}"
            for name, stats in categories.items()
        ]
        lines.append("categories: " + ", ".join(parts))
    failures = [case for case in cases if not case.get("passed")]
    if failures:
        lines.append(f"failures ({len(failures)}):")
        for case in failures:
            lines.append(f"  - {case.get('id')}: {case.get('error') or case.get('detail') or 'failed'}")
    else:
        lines.append("failures: none")
    return "\n".join(lines)


def format_live_tasks() -> str:
    """Human-readable list of manual/live evaluation prompts."""
    lines = [
        "AirDrive live/manual evaluation prompts (not part of the offline suite; need a live model and real desktop):",
    ]
    for index, task in enumerate(LIVE_TASKS, start=1):
        lines.append(f"  {index}. [{task['category']} / {task['app']}] {task['prompt']}")
        lines.append(f"     success: {task['success']}")
    return "\n".join(lines)


def normalize_fail_under(value: float) -> float:
    """Convert ``--fail-under`` to a 0..1 pass-rate threshold.

    Values in (0, 1] are fractions (``1.0`` = 100%); values above 1 are
    percentages (``95`` = 95%). More than 100 percent is allowed and therefore
    always fails, which makes it useful for asserting failure exit codes.
    """
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"--fail-under expects a number, got {value!r}") from exc
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(f"--fail-under expects a finite non-negative number, got {value!r}")
    return threshold / 100.0 if threshold > 1.0 else threshold


# ------------------------------------------------------------------- CLI glue
def _build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Run the Wave 2 offline desktop benchmark/regression suite "
            "(deterministic, no network, no desktop input, 0 model calls)."
        ),
    )
    render = parser.add_mutually_exclusive_group()
    render.add_argument("--json", action="store_true", help="print the full JSON report")
    render.add_argument("--markdown", action="store_true", help="print the Markdown report table")
    parser.add_argument(
        "--out",
        metavar="PATH",
        help="write the report to PATH (JSON, or Markdown when --markdown is given)",
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        metavar="RATE",
        help="exit 1 when the pass rate is below RATE (0..1 fraction, e.g. 0.95, or >1 percent, e.g. 95)",
    )
    parser.add_argument(
        "--list-live",
        action="store_true",
        help="list realistic prompts for manual/live evaluation and exit (not part of the offline suite)",
    )
    parser.add_argument(
        "--case",
        action="append",
        metavar="ID",
        help="run only the named case id (repeatable)",
    )
    return parser


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    parser = _build_parser(prog)
    args = parser.parse_args(argv)
    if args.list_live:
        print(format_live_tasks())
        return 0
    threshold: float | None = None
    if args.fail_under is not None:
        try:
            threshold = normalize_fail_under(args.fail_under)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    try:
        result = run_suite(
            case_ids=args.case,
            out_path=args.out,
            markdown=bool(args.markdown and args.out),
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.markdown:
        print(render_markdown(result))
    else:
        print(format_summary(result))
    if args.out:
        print(f"report written: {result.get('report_path')} ({result.get('report_format')})", file=sys.stderr)
    summary = result["summary"]
    code = 0 if int(summary.get("failed") or 0) == 0 else 1
    if threshold is not None and float(summary.get("pass_rate") or 0.0) < threshold:
        code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
