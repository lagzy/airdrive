"""Tests for PiToolHost shared game browser, controller diagnostics and focus preflight."""
from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

import airdrive.pi_tools as pi_tools
from airdrive import script_runner
from airdrive.core.types import DisplayGeometry, Frame
from airdrive.pi_tools import (
    PiToolHost,
    checkpoints_view,
    controller_focus_preflight_error,
    state_snapshot_view,
)


class _Bridge:
    pass


class _Engine:
    def __init__(self):
        self.bridge = _Bridge()
        self.display = DisplayGeometry(0, 0.0, 0.0, 1920.0, 1080.0, 1.0)
        self._shutdown_requested = False
        self.frames = 0
        self._shared_game_browser = None

    async def _fresh_frame(self, timeout=1.0):
        self.frames += 1
        return Frame(b"jpg-bytes", 1280, 720, 1.0, self.frames, self.display)


class _Gate:
    confirmations = False

    async def finalize(self, cmd, verdict):
        return verdict


def _host(*, engine=None, mode="drive", browser_session=None, confirmations=False):
    engine = engine or _Engine()
    gate = SimpleNamespace(confirmations=confirmations)
    host = PiToolHost(
        engine,
        executor=SimpleNamespace(execute=None),
        killswitch=SimpleNamespace(stopped=False),
        gate=gate,
        mode=mode,
        task_text="play the game",
        browser_session=browser_session,
    )
    return host, engine


def _controller_outcome(**extra):
    base = {
        "ok": True,
        "status": "done",
        "result": "played",
        "error": "",
        "logs": ["log line"],
        "counts": {"frames": 9, "keys": 2, "mouse": 0, "typed_chars": 0, "scrolls": 0},
        "stats": {"fps": 30, "grab_ms_p50": 3, "backend": "shared"},
        "input_events": [],
        "state_keys": ["best"],
        "stdout": "",
        "stderr": "",
        "exit_code": 0,
        "duration_ms": 1234.0,
        "timed_out": False,
    }
    base.update(extra)
    return base


class _SharedBrowser:
    pid = 4242

    def __init__(self):
        self.running = False
        self.opened = []
        self.bring_calls = 0
        self.closed = 0
        self.observe_calls = 0

    def open(self, url=None, *, include_image=True):
        self.running = True
        self.opened.append(url)
        return {"title": "Game", "url": url or "about:blank", "summary": "Opened game browser"}

    def observe(self, *, include_image=True):
        self.observe_calls += 1
        return {"title": "Game", "url": "https://game.example/", "summary": "Observed page"}

    def status(self):
        return {
            "running": self.running,
            "browser": "chrome",
            "url": "https://game.example/",
            "title": "Game",
            "elements": 2,
            "popups_closed": 0,
        }

    def bring_to_front(self):
        self.bring_calls += 1
        return True

    def close(self):
        self.closed += 1
        self.running = False


class _OwnedBrowser:
    def __init__(self):
        self.running = False
        self.opened = []
        self.closed = 0

    def open(self, url=None, *, include_image=True):
        self.running = True
        self.opened.append(url)
        return {"title": "Owned", "url": url or "about:blank", "summary": "Opened isolated browser"}

    def close(self):
        self.closed += 1
        self.running = False


# ---------------------------------------------------------------- shared browser
def test_shared_browser_open_reuses_session_and_bring_to_front(monkeypatch):
    shared = _SharedBrowser()

    def _boom():
        raise AssertionError("shared session must never create a new browser")

    monkeypatch.setattr(pi_tools, "_new_browser_session", _boom)
    host, _ = _host(browser_session=shared)
    host.gate = _Gate()

    async def go():
        res = await host.call(
            "desktop_browser", {"action": "open", "url": "https://game.example/", "include_image": False}, "o"
        )
        assert not res["isError"], res["text"]
        assert shared.opened == ["https://game.example/"]
        assert shared.bring_calls == 1
        assert host._browser is shared
        assert host._browser_shared is True

    asyncio.run(go())


def test_shared_browser_close_detaches_without_killing_process(monkeypatch):
    shared = _SharedBrowser()
    shared.running = True
    monkeypatch.setattr(
        pi_tools, "_new_browser_session", lambda: (_ for _ in ()).throw(AssertionError("unexpected"))
    )
    host, _ = _host(browser_session=shared)
    host.gate = _Gate()

    async def go():
        res = await host.call("desktop_browser", {"action": "close"}, "c")
        assert not res["isError"], res["text"]
        assert shared.closed == 0
        assert shared.running is True
        assert host._browser is None
        assert host._browser_shared is False
        assert res["details"]["detached"] is True
        assert res["details"]["closed"] is False
        assert res["details"]["running"] is True

    asyncio.run(go())


def test_harness_close_browser_detaches_shared_and_sync_hook_too():
    shared = _SharedBrowser()
    shared.running = True
    host, _ = _host(browser_session=shared)

    asyncio.run(host.close_browser())
    assert shared.closed == 0
    assert shared.running is True
    assert host._browser is None

    shared2 = _SharedBrowser()
    shared2.running = True
    host2, _ = _host(browser_session=shared2)
    host2.close_browser_sync()
    assert shared2.closed == 0
    assert shared2.running is True
    assert host2._browser is None


def test_owned_browser_close_still_closes_process(monkeypatch):
    owned = _OwnedBrowser()
    monkeypatch.setattr(pi_tools, "_new_browser_session", lambda: owned)
    host, _ = _host()
    host.gate = _Gate()

    async def go():
        opened = await host.call(
            "desktop_browser", {"action": "open", "url": "https://example.com/"}, "o"
        )
        assert not opened["isError"], opened["text"]
        assert host._browser is owned and host._browser_shared is False
        closed = await host.call("desktop_browser", {"action": "close"}, "c")
        assert closed["details"]["closed"] is True
        assert owned.closed == 1

        owned2 = _OwnedBrowser()
        monkeypatch.setattr(pi_tools, "_new_browser_session", lambda: owned2)
        again = await host.call(
            "desktop_browser", {"action": "open", "url": "https://example.com/"}, "o2"
        )
        assert not again["isError"], again["text"]
        await host.close_browser()
        assert owned2.closed == 1
        assert host._browser is None

    asyncio.run(go())


# ---------------------------------------------------------------- state snapshot
def test_state_snapshot_view_renders_and_truncates():
    text, detail = state_snapshot_view({"threshold": 0.42, "probe": [1, 2, 3]})
    assert '"threshold":0.42' in text
    assert detail == {"threshold": 0.42, "probe": [1, 2, 3]}

    huge = {"blob": "x" * 5000}
    text, detail = state_snapshot_view(huge)
    assert len(text) <= pi_tools._STATE_SNAPSHOT_MAX_CHARS
    assert "[truncated]" in text
    assert isinstance(detail, str) and "[truncated]" in detail

    assert state_snapshot_view(None) == ("", None)
    assert state_snapshot_view("") == ("", None)


def test_state_snapshot_view_tolerates_invalid_and_non_json_safe():
    cyclic: dict = {}
    cyclic["self"] = cyclic
    text, detail = state_snapshot_view(
        {"nan": float("nan"), "inf": float("inf"), "obj": object(), "cycle": cyclic}
    )
    assert text and detail is not None

    # Non-JSON string is tolerated as plain text rather than crashing.
    text, detail = state_snapshot_view("not json at all")
    assert "not json at all" in text
    assert detail is not None


def test_desktop_controller_includes_state_snapshot_and_diagnostics(monkeypatch):
    called = []

    async def fake_run(code, config, *, timeout_s=None, **kwargs):
        called.append(config)
        return _controller_outcome(
            state_snapshot={"threshold": 0.42, "probe": [1, 2, 3]}
        )

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    monkeypatch.setattr(
        pi_tools, "foreground_window_info", lambda: {"app": "Game", "title": "Game", "pid": 99999}
    )
    host, _ = _host()
    code = "def run(api):\n    api.finish('played')\n"
    res = asyncio.run(host.call("desktop_controller", {"code": code, "seconds": 5}, "c"))
    assert not res["isError"], res["text"]
    assert len(called) == 1
    assert "State snapshot:" in res["text"]
    assert '"threshold":0.42' in res["text"]
    assert res["details"]["state_snapshot"] == {"threshold": 0.42, "probe": [1, 2, 3]}
    assert "log line" in res["text"] and res["details"]["counts"]["frames"] == 9


def test_desktop_controller_snapshot_missing_truncated_and_invalid(monkeypatch):
    outcomes = [
        _controller_outcome(),
        _controller_outcome(state_snapshot={"blob": "x" * 5000}),
        _controller_outcome(state_snapshot={"bad": object(), "nan": float("nan")}),
    ]

    async def fake_run(code, config, *, timeout_s=None, **kwargs):
        return outcomes.pop(0)

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    monkeypatch.setattr(
        pi_tools, "foreground_window_info", lambda: {"app": "Game", "title": "Game", "pid": 99999}
    )
    host, _ = _host()
    code = "def run(api):\n    api.finish('played')\n"

    missing = asyncio.run(host.call("desktop_controller", {"code": code, "seconds": 5}, "1"))
    assert not missing["isError"], missing["text"]
    assert "State snapshot:" not in missing["text"]
    assert missing["details"]["state_snapshot"] is None

    truncated = asyncio.run(host.call("desktop_controller", {"code": code, "seconds": 5}, "2"))
    assert not truncated["isError"], truncated["text"]
    assert "State snapshot:" in truncated["text"]
    snapshot_line = next(
        line for line in truncated["text"].splitlines() if line.startswith("State snapshot:")
    )
    assert len(snapshot_line) <= pi_tools._STATE_SNAPSHOT_MAX_CHARS + len("State snapshot: ")
    assert "[truncated]" in snapshot_line
    assert isinstance(truncated["details"]["state_snapshot"], str)

    invalid = asyncio.run(host.call("desktop_controller", {"code": code, "seconds": 5}, "3"))
    assert not invalid["isError"], invalid["text"]
    assert "State snapshot:" in invalid["text"]
    assert invalid["details"]["state_snapshot"] is not None


# ---------------------------------------------------------------- focus preflight
def test_focus_preflight_helper_blocks_own_window_and_allows_shared_browser():
    own = {"app": "python", "title": "AirDrive", "pid": os.getpid()}
    err = controller_focus_preflight_error(own, owner_pid=os.getpid())
    assert err and "focus" in err.lower()
    assert "target app/game" in err

    flagged = {"app": "AirDrive", "title": "Overlay", "own": True}
    assert controller_focus_preflight_error(flagged, owner_pid=os.getpid())

    chrome = {"app": "chrome", "title": "Game", "pid": 5555}
    assert controller_focus_preflight_error(chrome, owner_pid=os.getpid()) is None
    assert (
        controller_focus_preflight_error(
            chrome, owner_pid=os.getpid(), shared_browser_pids=(5555,)
        )
        is None
    )
    # Shared game browser PID is explicitly allowed even if marked as own-related.
    assert (
        controller_focus_preflight_error(
            {"pid": 7777, "own": True}, owner_pid=os.getpid(), shared_browser_pids=[7777]
        )
        is None
    )
    assert controller_focus_preflight_error(None, owner_pid=os.getpid()) is None


def test_desktop_controller_focus_preflight_blocks_own_window(monkeypatch):
    called = []

    async def fake_run(code, config, *, timeout_s=None, **kwargs):
        called.append(config)
        return _controller_outcome()

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    monkeypatch.setattr(
        pi_tools,
        "foreground_window_info",
        lambda: {"app": "python", "title": "AirDrive", "pid": os.getpid()},
    )
    host, _ = _host()
    code = "def run(api):\n    api.finish('played')\n"
    res = asyncio.run(host.call("desktop_controller", {"code": code, "seconds": 5}, "c"))
    assert res["isError"] is True
    assert called == []
    assert "focus" in res["text"].lower()
    assert "target app/game" in res["text"]

    # Guide and dry-run keep their existing mode errors, not the focus preflight.
    for mode in ("guide", "dry-run"):
        h, _ = _host(mode=mode)
        mode_res = asyncio.run(h.call("desktop_controller", {"code": code, "seconds": 5}, mode))
        assert mode_res["isError"] is True
        assert "AirDrive's own window" not in mode_res["text"]
        if mode == "dry-run":
            assert "only runs in live Drive mode" in mode_res["text"]
        else:
            assert "Guide mode" in mode_res["text"]
        assert called == []


def test_desktop_controller_focus_preflight_allows_shared_browser_pid(monkeypatch):
    called = []

    async def fake_run(code, config, *, timeout_s=None, **kwargs):
        called.append(config)
        return _controller_outcome()

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    monkeypatch.setattr(
        pi_tools,
        "foreground_window_info",
        lambda: {"app": "chrome", "title": "Game", "pid": 7777},
    )
    shared = _SharedBrowser()
    shared.pid = 7777
    host, _ = _host(browser_session=shared)
    code = "def run(api):\n    api.finish('played')\n"
    res = asyncio.run(host.call("desktop_controller", {"code": code, "seconds": 5}, "c"))
    assert not res["isError"], res["text"]
    assert len(called) == 1


# ---------------------------------------------------------------- controller checkpoints
def test_checkpoints_view_accepts_bounded_strings_and_dicts():
    text, detail = checkpoints_view([{"step": 1, "score": 10}, "level up"])
    assert '{"step":1,"score":10}' in text
    assert "level up" in text
    assert detail == [{"step": 1, "score": 10}, "level up"]
    assert json.loads(json.dumps(detail)) == detail

    # Missing/invalid shapes are tolerated.
    assert checkpoints_view(None) == ("", None)
    assert checkpoints_view("not a list") == ("", None)
    assert checkpoints_view([]) == ("", None)
    assert checkpoints_view([object(), 3, None]) == ("", None)
    assert checkpoints_view([""]) == ("", None)

    # Non-JSON-safe values become bounded JSON-safe data.
    cyclic: dict = {}
    cyclic["self"] = cyclic
    text, detail = checkpoints_view([{"nan": float("nan"), "obj": object(), "cycle": cyclic}])
    assert text and detail
    json.dumps(detail)

    huge = [{"i": i, "blob": "x" * 5000} for i in range(80)]
    text, detail = checkpoints_view(huge)
    assert len(text) <= pi_tools._CHECKPOINTS_MAX_CHARS
    assert "[truncated]" in text
    assert isinstance(detail, str) and "[truncated]" in detail


def test_desktop_controller_includes_checkpoints_and_tolerates_invalid(monkeypatch):
    outcomes = [
        _controller_outcome(
            checkpoints=[{"step": 1, "score": 10}, "level up"]
        ),
        _controller_outcome(checkpoints="bad shape"),
        _controller_outcome(checkpoints=[object(), {"nan": float("nan")}]),
        _controller_outcome(checkpoints=[{"blob": "x" * 5000} for _ in range(60)]),
    ]

    async def fake_run(code, config, *, timeout_s=None, **kwargs):
        return outcomes.pop(0)

    monkeypatch.setattr(script_runner, "run_controller_subprocess", fake_run)
    monkeypatch.setattr(
        pi_tools, "foreground_window_info", lambda: {"app": "Game", "title": "Game", "pid": 99999}
    )
    host, _ = _host()
    code = "def run(api):\n    api.finish('played')\n"

    good = asyncio.run(host.call("desktop_controller", {"code": code, "seconds": 5}, "1"))
    assert not good["isError"], good["text"]
    assert "Checkpoints:" in good["text"]
    assert '"step":1' in good["text"] and "level up" in good["text"]
    assert good["details"]["checkpoints"] == [{"step": 1, "score": 10}, "level up"]

    bad = asyncio.run(host.call("desktop_controller", {"code": code, "seconds": 5}, "2"))
    assert not bad["isError"], bad["text"]
    assert "Checkpoints:" not in bad["text"]
    assert bad["details"]["checkpoints"] is None

    mixed = asyncio.run(host.call("desktop_controller", {"code": code, "seconds": 5}, "3"))
    assert not mixed["isError"], mixed["text"]
    assert "Checkpoints:" in mixed["text"]
    assert json.loads(json.dumps(mixed["details"]["checkpoints"])) == mixed["details"]["checkpoints"]

    huge = asyncio.run(host.call("desktop_controller", {"code": code, "seconds": 5}, "4"))
    assert not huge["isError"], huge["text"]
    line = next(l for l in huge["text"].splitlines() if l.startswith("Checkpoints:"))
    assert len(line) <= pi_tools._CHECKPOINTS_MAX_CHARS + len("Checkpoints: ")
    assert "[truncated]" in line
    assert isinstance(huge["details"]["checkpoints"], str)


# ---------------------------------------------------------------- sequence flattened args
def _sequence_host(monkeypatch, calls):
    host, _ = _host(mode="drive")
    host.gate = _Gate()
    monkeypatch.setattr(
        pi_tools, "foreground_window_info", lambda: {"app": "Game", "title": "Game", "pid": 99999}
    )

    def recorder(name):
        async def fake(args):
            calls.append((name, args))
            details: dict = {"ok": True, "args": args}
            if name == "desktop_click":
                details["center"] = [args.get("x"), args.get("y")]
            if name == "desktop_find_control":
                details["candidates"] = [{"id": "c7", "center": [140, 216]}]
            return {"text": f"{name} ok", "details": details, "isError": False}

        return fake

    for name in ("desktop_click", "desktop_type", "desktop_keys", "desktop_wait", "desktop_find_control"):
        host._dispatch[name] = recorder(name)
    return host


def test_sequence_accepts_flattened_step_args(monkeypatch):
    calls = []
    host = _sequence_host(monkeypatch, calls)

    async def go():
        res = await host.call(
            "desktop_sequence",
            {
                "steps": [
                    {"tool": "desktop_click", "x": 300, "y": 54},
                    {"tool": "desktop_type", "text": "hello"},
                    {"tool": "desktop_keys", "keys": "return"},
                ]
            },
            "flat",
        )
        assert not res["isError"], res["text"]
        assert res["details"]["ok"] is True
        assert [name for name, _ in calls] == ["desktop_click", "desktop_type", "desktop_keys"]
        assert calls[0][1] == {"x": 300, "y": 54}
        assert calls[1][1] == {"text": "hello"}
        assert calls[2][1] == {"keys": "return"}

        # Nested args remain unchanged; args + extra keys merge when disjoint.
        calls.clear()
        nested = await host.call(
            "desktop_sequence",
            {
                "steps": [
                    {"tool": "desktop_click", "args": {"x": 10, "y": 20}},
                    {"tool": "desktop_click", "args": {"x": 30}, "y": 40},
                ]
            },
            "nested",
        )
        assert not nested["isError"], nested["text"]
        assert calls == [
            ("desktop_click", {"x": 10, "y": 20}),
            ("desktop_click", {"x": 30, "y": 40}),
        ]

        # Flattened refs are validated and resolved from normalized args.
        calls.clear()
        refs = await host.call(
            "desktop_sequence",
            {
                "steps": [
                    {"tool": "desktop_find_control", "query": "Save"},
                    {
                        "tool": "desktop_click",
                        "control_id": {"$from_step": 1, "path": "details.candidates.0.id"},
                    },
                ]
            },
            "flatrefs",
        )
        assert not refs["isError"], refs["text"]
        assert calls[1][1] == {"control_id": "c7"}

        # Conflicting duplicate keys are rejected during planning.
        calls.clear()
        bad = await host.call(
            "desktop_sequence",
            {"steps": [{"tool": "desktop_click", "args": {"x": 1}, "x": 2}]},
            "conflict",
        )
        assert bad["isError"]
        assert "both" in bad["text"] and "x" in bad["text"]
        assert calls == []

    asyncio.run(go())


# ---------------------------------------------------------------- desktop_open shared browser
def _open_host(monkeypatch, *, browser_session=None):
    host, engine = _host(mode="drive", browser_session=browser_session)
    host.gate = _Gate()
    monkeypatch.setattr(
        pi_tools, "foreground_window_info", lambda: {"app": "chrome", "title": "Game", "pid": 7777}
    )
    executed = []

    class _Exec:
        async def execute(self, cmd, frame):
            executed.append(cmd)
            return SimpleNamespace(error=None)

    host.executor = _Exec()
    return host, executed


def test_desktop_open_url_uses_running_shared_browser(monkeypatch):
    shared = _SharedBrowser()
    shared.running = True
    host, executed = _open_host(monkeypatch, browser_session=shared)

    def _no_os_open(*args, **kwargs):
        raise AssertionError("desktop_open must not call open_targets for a shared browser URL")

    monkeypatch.setattr(pi_tools.open_targets, "open_target", _no_os_open)

    async def go():
        res = await host.call(
            "desktop_open", {"target": "https://game.example/play"}, "o1"
        )
        assert not res["isError"], res["text"]
        assert shared.opened == ["https://game.example/play"]
        assert shared.bring_calls == 1
        assert executed == []
        assert res["details"]["session"] == "shared"
        assert res["details"]["url"] == "https://game.example/play"
        assert res["details"]["brought_to_front"] is True
        assert "foreground" in res["details"]
        assert "shared game browser" in res["text"]

    asyncio.run(go())


def test_desktop_open_url_without_shared_browser_keeps_os_open(monkeypatch):
    host, executed = _open_host(monkeypatch, browser_session=None)
    monkeypatch.setattr(
        pi_tools, "foreground_window_info", lambda: {"app": "notepad", "title": "Untitled", "pid": 1}
    )

    async def go():
        res = await host.call("desktop_open", {"target": "notepad"}, "o2")
        assert not res["isError"], res["text"]
        assert len(executed) == 1 and executed[0].verb == "open"
        assert host._browser is None
        assert res["details"]["live"] is True
        assert "matched_target" in res["details"]

    asyncio.run(go())


def test_desktop_open_non_url_with_shared_browser_keeps_os_open(monkeypatch):
    shared = _SharedBrowser()
    shared.running = True
    host, executed = _open_host(monkeypatch, browser_session=shared)
    monkeypatch.setattr(
        pi_tools, "foreground_window_info", lambda: {"app": "notepad", "title": "Untitled", "pid": 1}
    )

    async def go():
        res = await host.call("desktop_open", {"target": "notepad"}, "o3")
        assert not res["isError"], res["text"]
        assert shared.opened == []
        assert shared.bring_calls == 0
        assert len(executed) == 1 and executed[0].verb == "open"

    asyncio.run(go())
