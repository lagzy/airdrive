"""Speed-path tests for the Pi harness: terminate hint, prompt cache key, cache warming."""
from __future__ import annotations

import asyncio
import json
import re
import subprocess
from pathlib import Path

import pytest

import airdrive.pi_harness as pi_harness
from airdrive.core.clock import SessionClock
from airdrive.core.safety import KillSwitch, SafetyGate
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.engine import AirDriveExecutor
from airdrive.pi_harness import PiHarness, PiService, models_config, pi_node_path
from airdrive.pi_tools import PiToolHost

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = ROOT / "airdrive" / "pi_runtime" / "bridge.mjs"
SDK_INDEX = (
    ROOT
    / "airdrive"
    / "pi_runtime"
    / "node_modules"
    / "@earendil-works"
    / "pi-coding-agent"
    / "dist"
    / "index.js"
)


@pytest.fixture(autouse=True)
def _fixed_foreground(monkeypatch):
    monkeypatch.setattr(
        pi_harness,
        "foreground_window_info",
        lambda: {"app": "DemoApp", "title": "Demo Window"},
    )


# ---------------------------------------------------------------- host fakes
class _Signal:
    def __init__(self, name, records):
        self.name = name
        self.records = records

    def emit(self, *args):
        self.records.append((self.name, args))


class _FakeBridge:
    def __init__(self):
        self.records = []
        for name in ("draw_cmd", "pointer", "agent_action", "agent_drag", "answer_text", "say_text", "clipboard_image"):
            setattr(self, name, _Signal(name, self.records))


class _FakeBackend:
    def post(self, event):
        return None


class _FakeEngine:
    def __init__(self):
        self.bridge = _FakeBridge()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
        self._shutdown_requested = False
        self.steps = []

    async def _fresh_frame(self, timeout=1.0):
        return Frame(b"", 1280, 720, 0.0, 0, self.display)

    def _pointer_frame(self, frame):
        return (640, 360)

    def _step_start(self, label):
        self.steps.append(("start", label))

    def _step_end(self, ok, dur):
        self.steps.append(("end", ok))


def _make_host(*, mode="drive"):
    engine = _FakeEngine()
    ks = KillSwitch()
    clock = SessionClock()
    executor = AirDriveExecutor(
        _FakeBackend(),
        clock,
        ks,
        live=False,
        bridge=engine.bridge,
        step_start=engine._step_start,
        step_end=engine._step_end,
        display_rect=(0.0, 0.0, 1280.0, 720.0),
    )
    gate = SafetyGate(None, live=False, confirmations=False, platform="windows")
    host = PiToolHost(
        engine,
        executor=executor,
        killswitch=ks,
        gate=gate,
        mode=mode,
        task_text="test task",
    )
    return host, engine


def test_executor_emits_drag_path_for_virtual_cursor():
    from airdrive.core.commands import Command, parse_line

    engine = _FakeEngine()
    ks = KillSwitch()
    clock = SessionClock()
    executor = AirDriveExecutor(
        _FakeBackend(),
        clock,
        ks,
        live=False,
        bridge=engine.bridge,
        step_start=engine._step_start,
        step_end=engine._step_end,
        display_rect=(0.0, 0.0, 1280.0, 720.0),
    )
    frame = Frame(b"", 1280, 720, 0.0, 0, engine.display)
    cmd = parse_line("drag 100 200 500 400", width=1280, height=720)
    assert isinstance(cmd, Command)
    asyncio.run(executor.execute(cmd, frame))
    drags = [args for name, args in engine.bridge.records if name == "agent_drag"]
    assert drags == [("Drag", 100.0, 200.0, 500.0, 400.0, 1280, 720)]
    assert not [args for name, args in engine.bridge.records if name == "agent_action"]


def test_desktop_draw_option_filtering_and_id_limits():
    host, _ = _make_host()

    async def go():
        ok = await host.call(
            "desktop_draw",
            {"kind": "box", "x": 1, "y": 1, "w": 10, "h": 5, "width": 3, "color": "#ffaa00", "label": "hi"},
            "d1",
        )
        assert not ok["isError"], ok["text"]

        bad_speed = await host.call(
            "desktop_draw", {"kind": "circle", "x": 5, "y": 5, "r": 5, "speed": "fast"}, "d2"
        )
        assert bad_speed["isError"] and "speed" in bad_speed["text"]

        line = await host.call(
            "desktop_draw", {"kind": "line", "x": 1, "y": 1, "x2": 5, "y2": 5, "label": "drop"}, "d3"
        )
        assert not line["isError"], line["text"]

        bad_id = await host.call(
            "desktop_draw", {"kind": "text", "x": 2, "y": 2, "text": "x", "id": "a" * 25}, "d4"
        )
        assert bad_id["isError"] and "id" in bad_id["text"]

    asyncio.run(go())


def test_desktop_answer_marks_terminate_only_on_success():
    host, engine = _make_host()
    guide, guide_engine = _make_host(mode="guide")

    async def go():
        r = await host.call("desktop_answer", {"text": "Hello answer"}, "t1")
        assert not r["isError"] and r.get("terminate") is True
        assert host.last_summary == "Shown answer"
        assert [args[0] for name, args in engine.bridge.records if name == "answer_text"] == [
            "Hello answer"
        ]

        # Failed answers must not terminate the run.
        r = await host.call("desktop_answer", {"text": "   "}, "t2")
        assert r["isError"] and "terminate" not in r

        # Non-answer tools keep the old result shape and let the agent continue.
        r = await host.call("desktop_wait", {"ms": 1}, "t3")
        assert not r["isError"] and "terminate" not in r

        # Guide answers may need a following annotation turn: never terminate.
        r = await guide.call("desktop_answer", {"text": "Guide answer"}, "t4")
        assert not r["isError"] and "terminate" not in r
        assert any(name == "answer_text" for name, _ in guide_engine.bridge.records)

    asyncio.run(go())


def test_pi_service_jsonl_tool_result_preserves_terminate_flag():
    host, _ = _make_host()

    async def go():
        service = PiService()
        sent = []

        async def fake_send(record):
            sent.append(record)

        service._send = fake_send
        service._tool_handler = lambda name, args, call_id: host.call(name, args, call_id)
        await service._dispatch_tool(
            {
                "id": "tool-1",
                "tool": "desktop_answer",
                "args": {"text": "Hi"},
                "toolCallId": "call-1",
            }
        )
        assert len(sent) == 1
        record = sent[0]
        assert record["type"] == "tool_result" and record["ok"] is True
        assert record["result"]["terminate"] is True
        assert record["result"]["isError"] is False
        # Exact JSON wire form Node parses from the JSONL line.
        wire = json.loads(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
        assert wire["result"]["terminate"] is True

    asyncio.run(go())


# ---------------------------------------------------------------- PiHarness fallback
class _RunEngine:
    _shutdown_requested = False
    _recent_tasks: list = []

    async def _fresh_frame(self, timeout=1.0):
        return None


class _RunHost:
    def __init__(self, last_summary=""):
        self.last_summary = last_summary
        self.tool_calls = 0

    async def call(self, name, args, tool_call_id=""):
        return {"text": "ok", "details": {}, "isError": False}


class _RunService:
    def __init__(self, done):
        self.done = dict(done)

    async def start_prompt(self, *, text, images, model, effort, event_callback, tool_handler):
        fut = asyncio.get_running_loop().create_future()
        fut.set_result(dict(self.done))
        return fut


def _run_harness(done, last_summary=""):
    return PiHarness(
        _RunService(done),
        engine=_RunEngine(),
        host=_RunHost(last_summary),
        model="muse-ember-1.1",
        effort="low",
        mode="guide",
    )


def test_pi_harness_run_falls_back_when_terminated_turn_has_no_text():
    async def go():
        res = await _run_harness({"ok": True, "text": ""}, last_summary="Shown answer").run(
            "Explain the dialog"
        )
        assert res.status == "done" and res.error is None
        assert res.summary == "Shown answer"

        res = await _run_harness({"ok": True, "text": ""}, last_summary="").run(
            "Explain the dialog"
        )
        assert res.status == "done" and res.error is None
        assert res.summary == "Done"

        res = await _run_harness(
            {"ok": True, "text": "I showed the answer."}, last_summary="Shown answer"
        ).run("Explain the dialog")
        assert res.status == "done" and res.summary == "I showed the answer."

    asyncio.run(go())


# ---------------------------------------------------------------- config
def test_models_config_enables_prompt_cache_key_without_affinity_headers():
    cfg = models_config()
    models = cfg["providers"]["airdrive-proxy"]["models"]
    assert models
    for model in models:
        compat = model["compat"]
        assert compat["promptCacheKeyMode"] == "enabled"
        assert compat["sendSessionAffinityHeaders"] is False
        assert compat["maxTokensField"] == "max_tokens"
        assert not compat.get("supportsLongCacheRetention")
        assert "session_id" not in compat
        assert model["maxTokens"] > 0


# ---------------------------------------------------------------- Node bridge
def _run_node(node: str, script: str, *, cwd: Path | None = None, esm: bool = False) -> str:
    cmd = [node]
    if esm:
        cmd.append("--input-type=module")
    cmd += ["-e", script]
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, (proc.stderr or proc.stdout).strip()
    return proc.stdout


def _extract_tool_result_helper(source: str) -> str:
    match = re.search(r"  function toolResultForHost\(result\) \{.*?\n  \}\n", source, re.S)
    assert match, "toolResultForHost helper not found in bridge.mjs"
    return match.group(0)


def test_bridge_tool_result_helper_forwards_terminate_to_sdk_result():
    node = pi_node_path()
    if not node:
        pytest.skip("Node.js not installed")
    source = BRIDGE.read_text(encoding="utf-8")
    assert re.search(
        r"const result = await requestHost\(def\.name, params, toolCallId, signal\);"
        r"[\s\S]*?return toolResultForHost\(result\);",
        source,
    ), "delegatedTool must return the mapped AgentToolResult"
    helper = _extract_tool_result_helper(source)
    script = helper + r"""
const assert = require("node:assert/strict");
const ok = toolResultForHost({
  text: "Answer card is now visible on screen.",
  details: { answer_chars: 5, overlay: true },
  isError: false,
  terminate: true,
  images: [{ data: "AAAA", mimeType: "image/png" }],
});
assert.equal(ok.terminate, true);
assert.equal(ok.isError, false);
assert.deepEqual(ok.content, [
  { type: "text", text: "Answer card is now visible on screen." },
  { type: "image", data: "AAAA", mimeType: "image/png" },
]);
assert.deepEqual(ok.details, { answer_chars: 5, overlay: true });

const plain = toolResultForHost({ text: "Waited.", details: {}, isError: false });
assert.equal(plain.terminate, false);
assert.equal(toolResultForHost(undefined).terminate, false);
assert.equal(toolResultForHost({ text: "odd", terminate: "yes" }).terminate, false);
assert.equal(toolResultForHost({ text: "" }).content[0].text, "ok");
"""
    _run_node(node, script)


def test_bridge_returns_leftover_steering_and_marks_steering_urgent():
    source = BRIDGE.read_text(encoding="utf-8")
    assert "URGENT USER UPDATE" in source
    assert "takeLeftoverSteering" in source
    assert "leftoverSteering" in source
    assert "clearSteeringQueue" in source
    assert 'streamingBehavior: "steer"' in source


def test_bridge_settings_disable_cache_warming_in_sdk():
    node = pi_node_path()
    if not node:
        pytest.skip("Node.js not installed")
    if not SDK_INDEX.is_file():
        pytest.skip("Pi SDK runtime not installed")
    source = BRIDGE.read_text(encoding="utf-8")
    match = re.search(
        r"const settingsManager = SettingsManager\.inMemory\(\{(?P<body>.*?)\n  \}\);",
        source,
        re.S,
    )
    assert match, "bridge SettingsManager.inMemory config not found"
    body = match.group("body")
    assert 'cacheWarming: "off"' in body
    script = "\n".join(
        [
            f"import {{ SettingsManager }} from {json.dumps(SDK_INDEX.as_uri())};",
            'import assert from "node:assert/strict";',
            f"const body = {json.dumps(body)};",
            'const settings = Function("return ({" + body + "});")();',
            "const manager = SettingsManager.inMemory(settings);",
            'assert.equal(manager.getCacheWarmingMode(), "off");',
            'assert.equal(manager.getSettings().cacheWarming, "off");',
        ]
    )
    _run_node(node, script, cwd=BRIDGE.parent, esm=True)
