"""Wave 2 engine tests: adaptive routing, checkpoints, pause/resume, undo,
persistent task history, and bridge signals."""
from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

import airdrive.engine as engine_mod
from airdrive import fastpath
from airdrive.bridge import Bridge
from airdrive.checkpoints import CheckpointStore, UndoJournal
from airdrive.core import config as config_mod
from airdrive.core.clock import SessionClock
from airdrive.core.commands import parse_line
from airdrive.core.safety import KillSwitch
from airdrive.core.types import DisplayGeometry
from airdrive.engine import AirDriveEngine, LocalOutcome
from airdrive.history import TaskHistory
from airdrive.model_routing import (
    FAST_MODEL,
    KIMI_FAST_MODEL,
    route_for_task,
)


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


def _engine(tmp_path, *, mode: str = "drive", **kwargs) -> AirDriveEngine:
    engine = AirDriveEngine(_Bridge(), mode=mode, **kwargs)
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


def _frame():
    display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
    return SimpleNamespace(width=1280, height=720, seq=1, display=display)


# ------------------------------------------------------------------ routing
def test_route_simple_fast_default_kimi_and_flash_models():
    default = route_for_task(
        "open notepad", base_model="muse-ember-1.1", base_effort="medium"
    )
    assert default.tier == "fast"
    assert default.model == FAST_MODEL
    assert default.effort == "low"

    kimi = route_for_task(
        "volume up", base_model="kimi-k3.1-pro", base_effort="high"
    )
    assert kimi.tier == "fast"
    assert kimi.model == KIMI_FAST_MODEL
    assert kimi.effort == "low"

    haiku = route_for_task(
        "scroll down", base_model="claude-haiku-5-5", base_effort="high"
    )
    assert haiku.tier == "fast"
    assert haiku.model == "claude-haiku-5-5"
    assert haiku.effort == "low"

    flash = route_for_task(
        "click Save", base_model="deepseek-v4.1-flash-fast", base_effort="max"
    )
    assert flash.tier == "fast"
    assert flash.model == "deepseek-v4.1-flash-fast"
    assert flash.effort == "low"


def test_route_complex_disabled_guide_corrections_and_long_keep_primary():
    base = dict(base_model="muse-ember-1.1", base_effort="high")

    complex_ = route_for_task(
        "compare the two plans and research the script", **base
    )
    assert complex_.tier == "primary"
    assert complex_.model == "muse-ember-1.1"
    assert complex_.effort == "high"
    assert "compare" not in complex_.reason

    disabled = route_for_task("open notepad", adaptive=False, **base)
    assert disabled.tier == "primary"
    assert (disabled.model, disabled.effort) == ("muse-ember-1.1", "high")

    guide = route_for_task("open notepad", mode="guide", **base)
    assert guide.tier == "primary"
    assert (guide.model, guide.effort) == ("muse-ember-1.1", "high")

    corrected = route_for_task("open notepad", corrections=1, **base)
    assert corrected.tier == "primary"
    assert (corrected.model, corrected.effort) == ("muse-ember-1.1", "high")

    long_task = route_for_task(
        "open the settings window and then go to the display tab", **base
    )
    assert long_task.tier == "primary"
    assert long_task.effort == "high"

    too_long = route_for_task(
        "please just click the save button over there on the right side now quickly",
        **base,
    )
    assert too_long.tier == "primary"


def test_route_never_lowers_primary_effort_for_hard_tasks_and_handles_empty():
    d = route_for_task(
        "debug this python script", base_model="kimi-k3.1-pro", base_effort="max"
    )
    assert d.tier == "primary"
    assert d.model == "kimi-k3.1-pro"
    assert d.effort == "max"

    empty = route_for_task("   ", base_model="muse-ember-1.1", base_effort="low")
    assert empty.tier == "primary"


# ------------------------------------------------------------------ config
def test_config_adaptive_routing_serialization_and_validation(tmp_path):
    cfg = config_mod.Config()
    assert cfg.adaptive_routing is True
    assert cfg.public_dict()["adaptive_routing"] is True

    path = tmp_path / "airdrive.toml"
    path.write_text("adaptive_routing = false\n", encoding="utf-8")
    loaded = config_mod.load_config(path)
    assert loaded.adaptive_routing is False
    assert loaded.public_dict()["adaptive_routing"] is False

    bad = tmp_path / "bad.toml"
    bad.write_text('adaptive_routing = "yes"\n', encoding="utf-8")
    with pytest.raises(config_mod.ConfigError):
        config_mod.load_config(bad)


# ------------------------------------------------------------------ checkpoints
def test_checkpoint_store_persists_atomic_caps_and_tolerant_load(tmp_path):
    path = tmp_path / "checkpoints.json"
    store = CheckpointStore(path)
    assert store.cap == 25
    cp = store.save(
        {
            "task": "organize downloads",
            "mode": "drive",
            "status": "in_progress",
            "steps": [{"label": "Open Downloads", "done": True}],
            "last_action": "Open Downloads",
            "route": {"model": FAST_MODEL, "effort": "low", "tier": "fast", "reason": "short"},
        }
    )
    assert cp["id"]
    assert path.is_file()
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["checkpoints"][0]["id"] == cp["id"]
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]

    reloaded = CheckpointStore(path)
    latest = reloaded.latest()
    assert latest and latest["task"] == "organize downloads"
    assert latest["route"]["tier"] == "fast"

    # Updating keeps created_at and moves the record to the top.
    time.sleep(0.01)
    updated = reloaded.save({"id": cp["id"], "task": "organize downloads", "status": "paused"})
    assert updated["created_at"] == cp["created_at"]
    assert updated["status"] == "paused"
    assert len(reloaded.list()) == 1

    assert reloaded.done(cp["id"]) is True
    assert reloaded.latest(include_resumable=True) is None
    assert reloaded.latest(include_resumable=False)["status"] == "done"
    assert reloaded.done("missing") is False

    # Credentials never reach disk.
    secret = "sk-1234567890abcdef"
    stored = reloaded.save({"task": f"use key {secret}", "status": "error"})
    assert secret not in json.dumps(stored)
    assert secret not in path.read_text(encoding="utf-8")

    # Cap enforcement (default 25) in-memory and on disk.
    mem = CheckpointStore(None)
    for i in range(30):
        mem.save({"task": f"task {i}", "status": "in_progress"})
    assert len(mem.list()) == 25
    assert all(item["task"] != "task 0" for item in mem.list())

    # Corrupt JSON is tolerated.
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    assert CheckpointStore(corrupt).list() == []

    reloaded.clear()
    assert reloaded.list() == []
    assert json.loads(path.read_text(encoding="utf-8"))["checkpoints"] == []


def test_checkpoint_latest_skips_stale_done_checkpoints():
    store = CheckpointStore(None)
    stopped = store.save({"task": "resume me", "status": "stopped"})
    time.sleep(0.01)
    store.save({"task": "finished", "status": "done"})
    assert store.latest(include_resumable=True)["id"] == stopped["id"]
    assert store.latest(include_resumable=False)["task"] == "finished"


# ------------------------------------------------------------------ history
def test_task_history_caps_trims_persists_and_rerun(tmp_path):
    path = tmp_path / "history.json"
    hist = TaskHistory(path)
    assert hist.cap == 50
    with pytest.raises(ValueError):
        hist.add("   ", "drive", "done", "", 1.0, 0.1)
    entry_id = hist.add("  open notepad  ", "drive", "done", "Opened", 100.0, 1.5)
    entry = hist.get(entry_id)
    assert entry and entry["task"] == "open notepad"
    assert entry["status"] == "done"
    assert entry["duration"] == 1.5
    assert TaskHistory(path).get(entry_id)["task"] == "open notepad"

    mem = TaskHistory(None)
    ids = [mem.add(f"task {i}", "drive", "done", "", float(i), 0.1) for i in range(55)]
    listed = mem.list()
    assert len(listed) == 50
    assert listed[0]["id"] == ids[-1]
    assert all(row["id"] != ids[0] for row in listed)

    # Engine rerun: idle submits the original task, active queues safely.
    engine = _engine(tmp_path)
    submitted: list[str] = []
    engine._submit_text = lambda text: submitted.append(text)
    assert engine.rerun_task(entry_id) is True
    assert submitted == ["open notepad"]
    assert engine.rerun_task("missing") is False

    engine._task_active = True
    assert engine.rerun_task(entry_id) is True
    assert engine._pending_input_texts() == ["open notepad"]


# ------------------------------------------------------------------ pause
def test_pause_wait_resume_and_stop_responsiveness(tmp_path):
    engine = _engine(tmp_path)

    async def go():
        # Immediate when not paused.
        await asyncio.wait_for(engine._wait_if_paused(), timeout=0.05)

        engine.pause_task()
        assert engine._paused is True
        assert engine.bridge.paused_changed.calls == [(True,)]
        waiter = asyncio.create_task(engine._wait_if_paused())
        await asyncio.sleep(0.08)
        assert not waiter.done()

        engine.resume_task()
        await asyncio.wait_for(waiter, timeout=0.5)
        assert engine.bridge.paused_changed.calls == [(True,), (False,)]

        # Stop wakes a paused wait and clears the paused flag.
        ks = KillSwitch()
        engine._paused = True
        engine._task_active = True
        engine._active_killswitch = ks
        blocked = asyncio.create_task(engine._wait_if_paused(ks))
        engine._task_handle = blocked
        await asyncio.sleep(0.05)
        assert not blocked.done()
        started = time.monotonic()
        await asyncio.wait_for(engine._stop_task_async(force_after=0.3), timeout=1.0)
        assert time.monotonic() - started < 0.8
        assert blocked.done()
        assert engine._paused is False
        assert engine.bridge.paused_changed.calls[-1] == (False,)
        engine._task_active = False

    asyncio.run(go())


def test_toggle_pause_and_new_task_clears_pause(tmp_path):
    engine = _engine(tmp_path)
    engine.toggle_pause()
    assert engine._paused is True
    engine.toggle_pause()
    assert engine._paused is False

    engine.pause_task()
    assert engine._paused is True

    async def noop(*args, **kwargs):
        return None

    engine._task_body = noop

    async def start():
        # Starting a task clears any lingering pause flag.
        engine._start_task("hello", from_voice=False, from_partial=False)
        assert engine._paused is False
        await asyncio.sleep(0)
        await engine._task_handle

    asyncio.run(start())


def test_run_command_list_honors_pause(tmp_path):
    engine = _engine(tmp_path)
    cmd = parse_line("scroll 10 10 0 60", width=1280, height=720)
    assert cmd is not None

    class Executor:
        live = True

        def __init__(self):
            self.executed = []

        async def execute(self, c, frame):
            self.executed.append(c)
            return SimpleNamespace(error=None)

    executor = Executor()

    async def go():
        engine._paused = True
        task = asyncio.create_task(
            engine._run_command_list([cmd], _frame(), executor, KillSwitch())
        )
        await asyncio.sleep(0.08)
        assert executor.executed == []
        engine._paused = False
        await asyncio.wait_for(task, timeout=0.5)
        assert [c.verb for c in executor.executed] == ["scroll"]

    asyncio.run(go())


# ------------------------------------------------------------------ resume
def test_resume_checkpoint_builds_prompt_skips_done_and_preserves_dry_run(tmp_path):
    engine = _engine(tmp_path, mode="drive")
    store = engine._checkpoint_store()
    store.save(
        {
            "task": "organize downloads",
            "mode": "dry-run",
            "status": "stopped",
            "steps": [
                {"label": "Open Downloads", "done": True},
                {"label": "Sort files", "done": False},
            ],
            "last_action": "Sort files",
        }
    )
    time.sleep(0.01)
    store.save({"task": "already finished", "mode": "drive", "status": "done"})

    submitted: list[str] = []
    engine._submit_text = lambda text: submitted.append(text)
    assert asyncio.run(engine._resume_checkpoint_async()) is True
    assert engine.mode == "dry-run"
    assert len(submitted) == 1
    prompt = submitted[0]
    assert "organize downloads" in prompt
    assert "Open Downloads" in prompt
    assert "Already completed steps" in prompt
    assert "Sort files" not in prompt
    assert engine._adopt_checkpoint["task"] == "organize downloads"

    # Active task is ignored unless paused.
    engine._task_active = True
    engine._paused = False
    assert engine.resume_checkpoint() is False
    assert asyncio.run(engine._resume_checkpoint_async()) is False
    engine._paused = True
    assert engine.resume_checkpoint() is True
    assert engine._paused is False
    engine._task_active = False

    # Only a done checkpoint -> nothing to resume.
    only_done = _engine(tmp_path / "done_only")
    only_done._checkpoint_store().save({"task": "old", "status": "done"})
    assert asyncio.run(only_done._resume_checkpoint_async()) is False
    assert only_done.resume_checkpoint() is False


# ------------------------------------------------------------------ undo
def test_undo_journal_records_caps_and_pops_only_undoable():
    journal = UndoJournal(cap=3)
    for i in range(5):
        journal.record("tool", f"label {i}", reversible=(i % 2 == 1), payload={"i": i})
    assert len(journal.list()) == 3
    assert journal.last().label == "label 4"
    # Newest is non-reversible: pop_undoable must leave it alone.
    assert journal.pop_undoable() is None
    journal.record("tool", "undoable", reversible=True, payload={"action": "x"})
    popped = journal.pop_undoable()
    assert popped is not None and popped.label == "undoable"
    assert journal.last().label == "label 4"
    journal.clear()
    assert journal.list() == [] and journal.last() is None


def test_undo_volume_inverse_and_dry_run_simulation(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    calls: list[tuple[str, str]] = []

    class FakeSystem:
        def perform(self, action, target=""):
            calls.append((action, target))
            return f"{action} ok"

    monkeypatch.setattr(engine_mod, "system_actions", FakeSystem())
    parsed = fastpath.ParsedLocal("system", raw="volume up 2", action="volume_up", text="2")
    out = asyncio.run(engine._handle_system(parsed, "drive"))
    assert out is LocalOutcome.HANDLED
    assert calls == [("volume_up", "2")]
    entry = engine._undo_journal().last()
    assert entry is not None and entry.reversible is True

    asyncio.run(engine._undo_last_async())
    assert calls == [("volume_up", "2"), ("volume_down", "2")]
    assert any("Undid volume up" in str(c[0]) for c in engine.bridge.say_text.calls)
    assert engine._undo_journal().last() is None

    # Dry-run reports simulation and sends no input (entry is kept).
    engine._record_action("volume_down", {"target": "3"}, {"live": True})
    engine.mode = "dry-run"
    asyncio.run(engine._undo_last_async())
    assert calls == [("volume_up", "2"), ("volume_down", "2")]
    assert any("Dry-run" in str(c[0]) and "simulation" in str(c[0]) for c in engine.bridge.say_text.calls)
    assert engine._undo_journal().last() is not None


def test_undo_scroll_reverses_at_same_point_with_fresh_executor(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    engine._record_action("scroll", {"x": 100, "y": 200, "dx": 0, "dy": 60}, {"live": True})
    entry = engine._undo_journal().last()
    assert entry and entry.reversible and entry.payload["action"] == "scroll"

    executed = []

    class FakeExecutor:
        live = True

        async def execute(self, cmd, frame):
            executed.append((cmd, frame))
            return SimpleNamespace(error=None)

        def release_all(self):
            pass

    frame = _frame()

    async def fresh(timeout=1.0):
        return frame

    monkeypatch.setattr(engine, "_fresh_frame", fresh)
    monkeypatch.setattr(
        engine, "_make_local_executor", lambda *, live: (FakeExecutor(), KillSwitch())
    )
    asyncio.run(engine._undo_last_async())
    assert len(executed) == 1
    cmd, used_frame = executed[0]
    assert used_frame is frame
    assert cmd.verb == "scroll"
    assert (cmd.args["x"], cmd.args["y"], cmd.args["dx"], cmd.args["dy"]) == (100, 200, 0, -60)
    assert engine._undo_journal().last() is None
    assert any("Undid scroll" in str(c[0]) for c in engine.bridge.say_text.calls)


def test_undo_non_auto_actions_report_manual_hint_and_never_execute(tmp_path, monkeypatch):
    engine = _engine(tmp_path)
    monkeypatch.setattr(
        engine,
        "_make_local_executor",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("must not execute")),
    )
    engine._record_action("desktop_click", {"control_id": "c1"}, {"live": True})
    entry = engine._undo_journal().last()
    assert entry is not None
    assert entry.reversible is False
    assert "Ctrl+Z" in entry.payload["hint"]

    asyncio.run(engine._undo_last_async())
    assert any("Ctrl+Z" in str(c[0]) for c in engine.bridge.say_text.calls)
    # The manual entry stays until the user handles it.
    assert engine._undo_journal().last() is not None

    # Typed secrets are not stored in the journal.
    engine._undo_journal().clear()
    engine._record_action(
        "desktop_type", {"text": "sk-1234567890abcdef"}, {"live": True}
    )
    entry = engine._undo_journal().last()
    assert entry is not None
    assert "sk-1234567890abcdef" not in json.dumps(entry.payload)


# ------------------------------------------------------------------ history & Pi
class _FakePiHarness:
    created: list["_FakePiHarness"] = []

    def __init__(self, service, *, engine, host, model, effort, mode, **kwargs):
        self.service = service
        self.engine = engine
        self.host = host
        self.model = model
        self.effort = effort
        self.mode = mode
        self._running = False
        self._stopped = False
        self._late: list[str] = []
        _FakePiHarness.created.append(self)

    async def run(self, text):
        self._running = True
        try:
            return SimpleNamespace(
                status="done", summary="ok", error=None, turns=1, commands=0, elapsed=0.0
            )
        finally:
            self._running = False

    def take_late_utterances(self):
        out = list(self._late)
        self._late.clear()
        return out

    def interrupt(self, reason="user stopped"):
        self._stopped = True

    def add_utterance(self, text):
        return None


class _FakeHost:
    def __init__(self, engine, *, executor, killswitch, gate, mode, task_text):
        self.engine = engine
        self.task_text = task_text
        self.mutated = False
        self.spec: list[bool] = []

    def set_speculative(self, enabled):
        self.spec.append(bool(enabled))

    async def call(self, name, args, tool_call_id=""):
        return {"text": "ok", "details": {}, "isError": False}


def _pi_engine(tmp_path, monkeypatch, *, mode="dry-run", base_effort="medium"):
    engine = _engine(tmp_path, mode=mode)
    engine.planner_model = "muse-ember-1.1"
    engine.reasoning_effort = base_effort
    engine.action_speed = "balanced"
    engine.confirm_mode = "yolo"
    engine.custom_instructions = ""
    engine.decider = None
    engine.clock = SessionClock()
    engine.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
    engine._task_active = True
    engine._task_started = time.monotonic()
    engine._shutdown_requested = False

    class FakeExecutor:
        def __init__(self, *a, **k):
            self.user_event_count = lambda: 0
            self.live = bool(k.get("live", False))

        def release_all(self):
            pass

    async def ensure_service():
        return object()

    engine._ensure_pi_service = ensure_service
    monkeypatch.setattr(engine_mod, "AirDriveExecutor", FakeExecutor)
    monkeypatch.setattr(engine_mod, "PiToolHost", _FakeHost)
    monkeypatch.setattr(engine_mod, "PiHarness", _FakePiHarness)
    monkeypatch.setattr(engine_mod, "make_input_backend", lambda live: SimpleNamespace())
    monkeypatch.setattr(engine_mod, "SafetyGate", lambda *a, **k: SimpleNamespace())
    _FakePiHarness.created.clear()
    return engine


def test_route_passed_to_pi_start_and_history_emitted_once(tmp_path, monkeypatch):
    engine = _pi_engine(tmp_path, monkeypatch, base_effort="medium")
    engine._begin_checkpoint("open notepad")
    assert asyncio.run(
        engine._task_body_pi("open notepad", from_voice=False, from_partial=False)
    ) is True
    harness = _FakePiHarness.created[-1]
    assert (harness.model, harness.effort) == (FAST_MODEL, "low")
    # User's primary model/effort settings are never modified.
    assert engine.planner_model == "muse-ember-1.1"
    assert engine.reasoning_effort == "medium"
    assert any("route:" in str(c[0]) and "tier=fast" in str(c[0]) for c in engine.bridge.log.calls)
    assert len(engine.bridge.history_changed.calls) == 1
    history = engine.get_history()
    assert len(history) == 1
    assert history[0]["task"] == "open notepad"
    assert history[0]["status"] == "done"
    cp = engine.get_latest_checkpoint()
    assert cp and cp["status"] == "done" and cp["route"]["tier"] == "fast"

    # Complex task keeps the primary model and effort; still one history entry.
    engine2 = _pi_engine(tmp_path / "b", monkeypatch, base_effort="high")
    engine2._begin_checkpoint("compare plans")
    assert asyncio.run(
        engine2._task_body_pi(
            "compare the two plans and research the best option",
            from_voice=False,
            from_partial=False,
        )
    ) is True
    harness2 = _FakePiHarness.created[-1]
    assert (harness2.model, harness2.effort) == ("muse-ember-1.1", "high")
    assert engine2.planner_model == "muse-ember-1.1"
    assert len(engine2.bridge.history_changed.calls) == 1
    assert engine2.get_history()[0]["status"] == "done"


def test_route_passed_for_speculative_partial_pi_start(tmp_path, monkeypatch):
    engine = _pi_engine(tmp_path, monkeypatch, base_effort="medium")
    assert asyncio.run(
        engine._task_body_pi("open notepad", from_voice=True, from_partial=True)
    ) is True
    harness = _FakePiHarness.created[-1]
    assert (harness.model, harness.effort) == (FAST_MODEL, "low")
    assert engine.planner_model == "muse-ember-1.1"


def test_task_body_local_records_history_once_and_emits(tmp_path):
    engine = _engine(tmp_path)
    engine._task_active = True
    engine._task_started = time.monotonic() - 0.05
    engine._shutdown_requested = True
    engine._begin_checkpoint("open notepad")

    async def local(text, *, from_voice):
        engine._task_final_status = "done"
        engine._task_final_summary = "Opened notepad"
        return LocalOutcome.HANDLED

    engine._try_local_task = local
    asyncio.run(engine._task_body("open notepad", from_voice=False, from_partial=False))
    assert len(engine.bridge.history_changed.calls) == 1
    rows = engine.get_history()
    assert len(rows) == 1
    assert rows[0]["task"] == "open notepad"
    assert rows[0]["status"] == "done"
    assert rows[0]["summary"] == "Opened notepad"
    cp = engine.get_latest_checkpoint()
    assert cp and cp["status"] == "done"


# ------------------------------------------------------------------ _record_action contract
def test_record_action_contract_updates_checkpoint_and_never_raises(tmp_path):
    engine = _engine(tmp_path)
    engine._begin_checkpoint("scroll task")
    engine._record_action("desktop_scroll", {"direction": "down", "amount": 2}, {"live": True})
    cp = engine.get_latest_checkpoint()
    assert cp and cp["last_action"] == "Scroll"
    journal = engine._undo_journal()
    entry = journal.last()
    assert entry and entry.reversible and entry.payload["action"] == "scroll"
    assert entry.payload["dy"] > 0

    # Malformed inputs never raise.
    engine._record_action(None, None, None)
    engine._record_action("desktop_click", "not-a-dict", object(), object())
    # Observation-only tools are not journaled.
    before = len(journal.list())
    engine._record_action("desktop_observe", {}, {"live": True})
    assert len(journal.list()) == before


def test_undo_overlay_clear_uses_existing_overlay_path(tmp_path):
    engine = _engine(tmp_path)
    engine._record_action("desktop_draw", {"kind": "box"}, {"live": True})
    entry = engine._undo_journal().last()
    assert entry and entry.reversible and entry.payload == {"action": "overlay_clear"}
    asyncio.run(engine._undo_last_async())
    assert engine.bridge.draw_cmd.calls
    cmd, fw, fh = engine.bridge.draw_cmd.calls[-1]
    assert cmd.verb == "clear"


# ------------------------------------------------------------------ bridge
def test_bridge_exposes_pause_and_history_signals():
    bridge = Bridge()
    paused: list[bool] = []
    history: list[list] = []
    bridge.paused_changed.connect(lambda v: paused.append(bool(v)))
    bridge.history_changed.connect(lambda rows: history.append(list(rows)))
    bridge.paused_changed.emit(True)
    bridge.history_changed.emit([{"id": "1"}])
    assert paused == [True]
    assert history == [[{"id": "1"}]]
