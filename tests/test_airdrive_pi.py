"""AirDrive Pi harness helpers: config, grounding, desktop tools, safety, stop."""
from __future__ import annotations

import asyncio
import json
import sys

import pytest

from airdrive.core.clock import SessionClock
from airdrive.core.safety import KillSwitch, SafetyGate
from airdrive.core.types import DisplayGeometry, Frame

from airdrive import ocr, uia
from airdrive.engine import AirDriveEngine, AirDriveExecutor
from airdrive.pi_harness import (
    PiHarness,
    _child_env,
    _SPOKEN_STOP,
    models_config,
    pi_thinking_level,
)
from airdrive.pi_tools import PiToolHost


@pytest.fixture(autouse=True)
def _windows_brain_host(monkeypatch):
    import brain_host

    brain_host.as_brain_host(monkeypatch, "windows")


# ---------------------------------------------------------------- Pi config
def test_models_config_targets_local_proxy_with_vision_and_compat():
    cfg = models_config()
    provider = cfg["providers"]["airdrive-proxy"]
    assert provider["baseUrl"] == "http://127.0.0.1:8179/v1"
    assert provider["api"] == "openai-completions"
    assert provider["apiKey"] == "local-proxy"  # dummy; real key stays in the proxy
    models = {m["id"]: m for m in provider["models"]}
    muse = models["muse-ember-1.1"]
    assert muse["input"] == ["text", "image"]
    assert muse["reasoning"] is True
    assert muse["contextWindow"] == 128000
    compat = muse["compat"]
    assert compat["supportsStore"] is False
    assert compat["maxTokensField"] == "max_tokens"
    assert compat["supportsStrictMode"] is False
    assert compat["thinkingFormat"] == "openai"
    assert muse["thinkingLevelMap"]["minimal"] == "minimal"
    assert muse["thinkingLevelMap"]["low"] == "low"


def test_thinking_level_mapping():
    assert pi_thinking_level("muse-ember-1.1", "low") == "low"
    assert pi_thinking_level("muse-ember-1.1", "minimal") == "minimal"
    assert pi_thinking_level("muse-ember-1.1", "") == "off"
    assert pi_thinking_level("gpt-6-luna", "none") == "off"
    assert pi_thinking_level("muse-ember-1.1", "bogus") == "low"  # catalog default


def test_child_env_scrubs_model_keys_and_writes_models(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRDRIVE_PI_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("AIRDRIVE_PI_WORKSPACE_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("AIRDRIVE_PI_SESSION_DIR", str(tmp_path / "sessions"))
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "dummy-secret-go")
    monkeypatch.setenv("TYPESAFE_API_KEY", "dummy-secret-typesafe")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "dummy-secret-compat")
    env = _child_env(model="muse-ember-1.1", effort="low")
    assert "dummy-secret" not in json.dumps(env)
    for name in ("OPENCODE_GO_API_KEY", "TYPESAFE_API_KEY", "OPENAI_COMPATIBLE_API_KEY"):
        assert name not in env
    assert env["AIRDRIVE_PI_MODEL"] == "muse-ember-1.1"
    assert env["AIRDRIVE_PI_THINKING"] == "low"
    data = json.loads(open(env["AIRDRIVE_PI_MODELS_PATH"], encoding="utf-8").read())
    assert data["providers"]["airdrive-proxy"]["baseUrl"] == "http://127.0.0.1:8179/v1"


def test_spoken_stop_patterns():
    for text in ("stop", "Stop now.", "cancel it", "abort", "never mind"):
        assert _SPOKEN_STOP.match(text), text
    for text in ("stop the scroll after this", "open amazon"):
        assert not _SPOKEN_STOP.match(text), text


# ---------------------------------------------------------------- UIA rank
def _row(name, x, y, w=40, h=20, aid=""):
    return {
        "name": name,
        "automation_id": aid,
        "control_type": "ButtonControl",
        "x": x,
        "y": y,
        "w": w,
        "h": h,
        "offscreen": False,
    }


def test_rank_controls_orders_and_collapses_duplicate_wrappers():
    display = (0.0, 0.0, 1000.0, 500.0)
    controls = [
        _row("Edge", 100, 100, aid="Appid: Edge"),
        _row("Edge", 100, 100, aid="Appid: Edge"),  # wrapper duplicate
        _row("Microsoft Edge", 300, 100, aid="Edge"),
        _row("Notepad", 500, 100, aid="Notepad"),
    ]
    ranked = uia.rank_controls(controls, "Edge", display=display, frame_w=1000, frame_h=500)
    assert len(ranked) == 2
    assert ranked[0][1].automation_id == "Appid: Edge"
    assert ranked[0][0] > ranked[1][0]
    assert uia.match_controls(controls, "Edge", display=display, frame_w=1000, frame_h=500) is not None


def test_match_controls_refuses_ambiguous_equal_top_scores():
    display = (0.0, 0.0, 1000.0, 500.0)
    controls = [_row("Save", 100, 100, aid="a"), _row("Save", 400, 100, aid="b")]
    assert uia.match_controls(controls, "Save", display=display, frame_w=1000, frame_h=500) is None
    ranked = uia.rank_controls(controls, "Save", display=display, frame_w=1000, frame_h=500)
    assert len(ranked) == 2 and ranked[0][0] == ranked[1][0]


# ---------------------------------------------------------------- tool host fakes
class _Sig:
    def __init__(self, name, records):
        self.name = name
        self.records = records

    def emit(self, *args):
        self.records.append((self.name, args))


class _FakeBridge:
    def __init__(self):
        self.records: list[tuple[str, tuple]] = []
        for name in (
            "draw_cmd",
            "pointer",
            "agent_action",
            "answer_text",
            "say_text",
            "clipboard_image",
        ):
            setattr(self, name, _Sig(name, self.records))

    def events(self, name):
        return [args for n, args in self.records if n == name]


class _FakeBackend:
    max_type_chars = None

    def __init__(self):
        self.events = []

    def post(self, event):
        self.events.append(event)


class _FakeUiaService:
    def __init__(self, owner):
        self.owner = owner

    async def candidates(self, query, **kwargs):
        if self.owner.hide and query.strip().lower() in ("save", "save button"):
            return []
        if query.strip().lower() in ("save", "save button"):
            return [
                uia.UiaTarget(
                    text="Save",
                    x=100,
                    y=200,
                    w=80,
                    h=32,
                    automation_id="saveBtn",
                    control_type="ButtonControl",
                    score=100.0,
                )
            ]
        return []


class _FakeEngine:
    def __init__(self):
        self.bridge = _FakeBridge()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
        self.hide = False
        self._shutdown_requested = False
        self._last_scroll = None
        self.steps = []
        self._uia_svc = _FakeUiaService(self)

    async def _fresh_frame(self, timeout=1.0):
        return Frame(b"", 1280, 720, 0.0, 0, self.display)

    async def _read_ocr(self, frame):
        if self.hide:
            return ocr.OcrResult()
        line = ocr.OcrLine(words=(ocr.OcrWord("Save", 100, 200, 80, 32, 0, True),))
        return ocr.OcrResult(lines=(line,), width=1280, height=720)

    async def _read_uia(self, label, frame):
        if self.hide or "save" not in label.lower():
            return None
        return uia.UiaTarget(
            text="Save",
            x=100,
            y=200,
            w=80,
            h=32,
            automation_id="saveBtn",
            control_type="ButtonControl",
            score=100.0,
        )

    def _uia_service(self):
        return self._uia_svc

    def _pointer_frame(self, frame):
        return (640, 360)

    def _step_start(self, label):
        self.steps.append(("start", label))

    def _step_end(self, ok, dur):
        self.steps.append(("end", ok))

    _point_arrow = staticmethod(AirDriveEngine._point_arrow)


def _make_host(
    *,
    mode="dry-run",
    live=False,
    backend=None,
    gate=None,
    engine=None,
    killswitch=None,
):
    engine = engine or _FakeEngine()
    ks = killswitch or KillSwitch()
    backend = backend or _FakeBackend()
    clock = SessionClock()
    executor = AirDriveExecutor(
        backend,
        clock,
        ks,
        live=live,
        bridge=engine.bridge,
        step_start=engine._step_start,
        step_end=engine._step_end,
        display_rect=(0.0, 0.0, 1280.0, 720.0),
    )
    if gate is None:
        gate = SafetyGate(None, live=live, confirmations=False, platform="windows")
    host = PiToolHost(engine, executor=executor, killswitch=ks, gate=gate, mode=mode, task_text="test task")
    return host, engine, ks, backend


def test_tool_host_grounds_and_draws_in_dry_run():
    host, engine, ks, _ = _make_host()

    async def go():
        r = await host.call("desktop_find_control", {"query": "Save"}, "t1")
        assert not r["isError"]
        cands = r["details"]["candidates"]
        assert cands and cands[0]["source"] == "uia"
        cid = cands[0]["id"]

        r = await host.call("desktop_point", {"control_id": cid}, "t2")
        assert not r["isError"], r
        assert engine.bridge.events("draw_cmd")
        assert engine.bridge.events("pointer")

        r = await host.call("desktop_point", {"x": 200, "y": 200, "style": "highlight"}, "t3")
        assert not r["isError"], r
        cmd = engine.bridge.events("draw_cmd")[-1][0]
        assert cmd.verb == "highlight"
        assert (cmd.args["w"], cmd.args["h"]) == (64, 40)  # visible marker for raw points

        r = await host.call("desktop_click", {"control_id": cid, "count": 2}, "t4")
        assert not r["isError"] and r["text"].startswith("Dry-run")

        r = await host.call("desktop_drag", {"from_x": 100, "from_y": 100, "to_x": 300, "to_y": 300}, "t5")
        assert not r["isError"]
        r = await host.call("desktop_scroll", {"direction": "down", "amount": 2}, "t6")
        assert not r["isError"] and r["details"]["dy"] == 80
        r = await host.call("desktop_type", {"text": "hello"}, "t7")
        assert not r["isError"]
        r = await host.call("desktop_keys", {"keys": "ctrl+l"}, "t8")
        assert not r["isError"] and r["details"]["keys"] == "ctrl+l"
        r = await host.call("desktop_open", {"target": "notepad"}, "t9")
        assert not r["isError"]
        r = await host.call("desktop_draw", {"kind": "box", "x": 10, "y": 20, "w": 100, "h": 60}, "t10")
        assert not r["isError"]
        r = await host.call("desktop_answer", {"text": "Hello answer"}, "t11")
        assert not r["isError"]
        assert engine.bridge.events("answer_text")

        # Coordinates outside the screenshot are refused.
        r = await host.call("desktop_click", {"x": 2000, "y": 10}, "t12")
        assert r["isError"]
        # Stale control ids fail closed.
        engine.hide = True
        r = await host.call("desktop_click", {"control_id": cid}, "t13")
        assert r["isError"] and "moved or is no longer visible" in r["text"]
        engine.hide = False
        # Deny rules still apply even with confirmations off (rules-only gate).
        r = await host.call("desktop_type", {"text": "sudo rm -rf /"}, "t14")
        assert r["isError"] and "Blocked by safety" in r["text"]

        # Guide mode blocks mutations but allows answers/pointing.
        ghost, _, _, _ = _make_host(mode="guide")
        r = await ghost.call("desktop_click", {"x": 10, "y": 10}, "t15")
        assert r["isError"] and "Guide mode" in r["text"]
        r = await ghost.call("desktop_answer", {"text": "Guide answer"}, "t16")
        assert not r["isError"]

    asyncio.run(go())


def test_live_yolo_rules_only_path_posts_without_risk_decider_and_stops_on_close():
    backend = _FakeBackend()
    asks = []

    async def confirm(cmd, verdict):
        asks.append(verdict.reason)
        return False

    gate = SafetyGate(None, live=True, confirmations=False, confirm=confirm, platform="windows")
    host, engine, ks, _ = _make_host(mode="drive", live=True, backend=backend, gate=gate)

    async def go():
        # No decider configured: success proves the rules-only YOLO path ran.
        r = await host.call("desktop_click", {"x": 10, "y": 10}, "c1")
        assert not r["isError"], r
        assert any(ev.kind == "mouse_down" for ev in backend.events)
        assert not asks

        if sys.platform == "win32":
            before = len(backend.events)
            r = await host.call("desktop_keys", {"keys": "alt+f4"}, "c2")
            assert r["isError"] and "Blocked by safety" in r["text"]
            assert asks and "quits or closes" in asks[-1]
            assert len(backend.events) == before

        # Kill switch refuses further tools.
        ks.trigger("test stop")
        r = await host.call("desktop_wait", {"ms": 5}, "c3")
        assert r["isError"] and "stopped" in r["text"].lower()

    asyncio.run(go())


def test_harness_spoken_stop_and_late_utterance():
    class FakeService:
        async def abort(self, timeout=4.0):
            return None

    class FakeEngine:
        loop = None

        def _log(self, msg):
            return None

    ks = KillSwitch()
    harness = PiHarness(
        FakeService(),
        engine=FakeEngine(),
        host=None,
        model="muse-ember-1.1",
        effort="low",
        mode="drive",
        killswitch=ks,
    )
    harness.add_utterance("open amazon")  # not running -> late
    assert harness.take_late_utterances() == ["open amazon"]
    harness._running = True
    harness.add_utterance("stop now")
    assert harness._stopped is True
    assert ks.stopped is True
