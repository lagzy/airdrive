"""Wave 5 engine safety: spoken confirmations, post-consent revalidation, orb arming."""
from __future__ import annotations

import asyncio
import io
import os
import sys
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and sys.platform == "win32":
    font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(font_dir):
        os.environ.setdefault("QT_QPA_FONTDIR", font_dir)

from airdrive import fastpath, orb
from airdrive import engine as engine_mod
from airdrive.core.capture.displays import DisplayGeometry
from airdrive.core.clock import SessionClock
from airdrive.core.commands import parse_line
from airdrive.core.safety import KillSwitch
from airdrive.core.safety.gate import Verdict
from airdrive.core.types import Frame
from airdrive.engine import (
    AirDriveEngine,
    LocalOutcome,
    _LocalStopped,
    _LocalTerminalFailure,
    _classify_voice_confirmation,
)


# --------------------------------------------------------------------- helpers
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
        ):
            setattr(self, name, _Signal())


class _Brain:
    _running = True

    def __init__(self) -> None:
        self.utterances: list[str] = []

    def add_utterance(self, text: str) -> None:
        self.utterances.append(text)


def _engine() -> AirDriveEngine:
    engine = AirDriveEngine(_Bridge())
    engine._shutdown_requested = False
    engine.mode = "drive"
    engine.confirm_mode = "risky"
    engine.decider = None
    engine.clock = SessionClock()
    engine.display = DisplayGeometry(0, 0.0, 0.0, 1280.0, 720.0, 1.0)
    engine.cfg = SimpleNamespace(
        heartbeat_s=2.0,
        confirmations=True,
        risk_threshold=0.6,
        risk_timeout_s=2.5,
        risk_check="local",
        risk_fast_path=False,
    )
    return engine


def _cmd():
    cmd = parse_line("click 10 20", width=1280, height=720)
    assert cmd is not None
    return cmd


def _verdict(**kwargs) -> SimpleNamespace:
    data = {"reason": "local click command"}
    data.update(kwargs)
    return SimpleNamespace(**data)


async def _start_confirm(engine: AirDriveEngine, verdict=None, *, after_id: int | None = None):
    task = asyncio.create_task(engine._gui_confirm(_cmd(), verdict or _verdict()))
    pending = None
    for _ in range(200):
        candidate = engine._pending_confirm
        if candidate is not None and (after_id is None or candidate.id != after_id):
            pending = candidate
            break
        await asyncio.sleep(0)
    assert pending is not None
    return task, pending


def _jpeg_frame(
    seq: int = 1,
    *,
    width: int = 320,
    height: int = 240,
    bg: tuple[int, int, int] = (245, 245, 245),
    marks: tuple[tuple[tuple[int, int, int, int], tuple[int, int, int]], ...] = (),
    t: float = 0.0,
) -> Frame:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)
    for rect, color in marks:
        draw.rectangle(rect, fill=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    display = DisplayGeometry(0, 0.0, 0.0, float(width), float(height), 1.0)
    return Frame(buf.getvalue(), width, height, t, seq, display)


class _Executor:
    live = True

    def __init__(self) -> None:
        self.executed: list[tuple] = []

    async def execute(self, cmd, frame):
        self.executed.append((cmd, frame))
        return SimpleNamespace(error=None)

    def release_all(self) -> None:
        pass


class _Ks:
    stopped = False

    def trigger(self, reason: str = "") -> None:
        self.stopped = True


# ------------------------------------------------------------------ classifier
@pytest.mark.parametrize(
    "text",
    [
        "yes",
        "Yeah!",
        " yep ",
        "sure",
        "ok",
        "okay.",
        "approve",
        "go ahead",
        "confirm",
        "yes please",
        "да",
        "Подтверждаю",
    ],
)
def test_voice_confirmation_affirmatives_are_whole_utterance(text):
    assert _classify_voice_confirmation(text) == ("approve", "")


@pytest.mark.parametrize("text", ["no", "nope", "cancel", "stop", "deny", "нет", "нет."])
def test_voice_confirmation_negatives_are_whole_utterance(text):
    assert _classify_voice_confirmation(text) == ("deny", "")


@pytest.mark.parametrize(
    ("text", "correction"),
    [
        ("no, open Chrome", "open Chrome"),
        ("No, scroll down", "scroll down"),
        ("nope, open settings", "open settings"),
        ("нет, открой настройки", "открой настройки"),
    ],
)
def test_voice_confirmation_no_correction(text, correction):
    assert _classify_voice_confirmation(text) == ("deny_correct", correction)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "maybe",
        "yes no",
        "yes, open Chrome",
        "go ahead and open Chrome",
        "confirm the payment",
        "open chrome",
    ],
)
def test_voice_confirmation_ambiguity_does_nothing(text):
    assert _classify_voice_confirmation(text) == ("ambiguous", "")


# -------------------------------------------------------- spoken confirmation
def test_voice_final_approves_and_denies_pending_confirmation():
    async def run() -> None:
        for phrase in ("yes", "yeah", "yep", "sure", "ok", "okay", "approve", "go ahead", "confirm", "да", "подтверждаю"):
            engine = _engine()
            task, pending = await _start_confirm(engine)
            await engine._voice_final(phrase)
            assert await asyncio.wait_for(task, 1.0) is True, phrase
            assert engine._pending_confirm is None

        for phrase in ("no", "nope", "cancel", "deny", "нет"):
            engine = _engine()
            task, pending = await _start_confirm(engine)
            await engine._voice_final(phrase)
            assert await asyncio.wait_for(task, 1.0) is False, phrase
            assert engine._pending_confirm is None

    asyncio.run(run())


def test_voice_final_no_correction_denies_and_steers_correction():
    async def run() -> None:
        engine = _engine()
        engine._task_active = True
        brain = _Brain()
        engine._active_brain = brain
        task, _pending = await _start_confirm(engine)
        await engine._voice_final("no, open Chrome")
        assert await asyncio.wait_for(task, 1.0) is False
        assert brain.utterances == ["open Chrome"]

        # With no running brain the correction is queued for the task instead.
        engine2 = _engine()
        engine2._task_active = True
        task2, _pending2 = await _start_confirm(engine2)
        await engine2._voice_final("no, open settings")
        assert await asyncio.wait_for(task2, 1.0) is False
        assert engine2._pending_input_texts() == ["open settings"]

    asyncio.run(run())


def test_voice_final_ambiguous_keeps_confirmation_pending_and_starts_nothing():
    async def run() -> None:
        engine = _engine()
        task, pending = await _start_confirm(engine)
        for phrase in ("maybe", "yes no", "open chrome", "yes, open chrome"):
            await engine._voice_final(phrase)
            assert not task.done(), phrase
            assert engine._pending_confirm is pending
            assert engine._task_handle is None
        engine._answer_confirm(False)
        assert await asyncio.wait_for(task, 1.0) is False

    asyncio.run(run())


def test_voice_final_stale_utterance_cannot_answer_confirmation():
    async def run() -> None:
        # A final whose utterance started (partial) before the prompt was shown.
        engine = _engine()
        engine._voice_partial("yes")
        task, pending = await _start_confirm(engine)
        await engine._voice_final("yes")
        assert not task.done()
        assert engine._pending_confirm is pending
        # A fresh utterance after the prompt was shown can answer it.
        engine._voice_processing(True)
        await engine._voice_final("yes")
        assert await asyncio.wait_for(task, 1.0) is True

        # A final whose STT processing began before the prompt was shown.
        engine2 = _engine()
        engine2._voice_processing(True)
        task2, pending2 = await _start_confirm(engine2)
        await engine2._voice_final("yes")
        assert not task2.done()
        assert engine2._pending_confirm is pending2
        engine2._voice_processing(False)
        engine2._answer_confirm(True)
        assert await asyncio.wait_for(task2, 1.0) is True

    asyncio.run(run())


def test_confirmation_invocation_id_binding_blocks_stale_resolution():
    async def run() -> None:
        engine = _engine()
        engine._voice_partial("yes")
        task1, pending1 = await _start_confirm(engine)
        await engine._voice_final("yes")
        assert not task1.done()

        # A newer confirmation replaces the old one (old fails closed).
        task2, pending2 = await _start_confirm(engine, after_id=pending1.id)
        assert pending2.id > pending1.id
        assert await asyncio.wait_for(task1, 1.0) is False

        # Old invocation ids cannot approve the new confirmation.
        assert engine._resolve_confirm(pending1.id, True) is False
        assert engine._resolve_confirm(pending1, True) is False
        assert not task2.done()

        # A fresh spoken answer after the new prompt was shown approves only it.
        engine._voice_partial("yes")
        await engine._voice_final("yes")
        assert await asyncio.wait_for(task2, 1.0) is True

    asyncio.run(run())


def test_spoken_stop_wins_over_pending_confirmation():
    async def run() -> None:
        engine = _engine()
        engine._task_active = True
        stops: list[bool] = []
        engine.stop_task = lambda: stops.append(True)
        task, _pending = await _start_confirm(engine)
        await engine._voice_final("stop")
        assert stops == [True]
        assert await asyncio.wait_for(task, 1.0) is False
        assert engine._pending_confirm is None

        # Fast partial stop also denies the pending confirmation immediately.
        engine2 = _engine()
        engine2._task_active = True
        stops2: list[bool] = []
        engine2.stop_task = lambda: stops2.append(True)
        task2, _pending2 = await _start_confirm(engine2)
        assert engine2._voice_fast_stop("stop now") is True
        assert stops2 == [True]
        assert await asyncio.wait_for(task2, 1.0) is False

    asyncio.run(run())


@pytest.mark.parametrize(
    "flag_source",
    [
        "risk",
        "high",
        "requires_physical",
        "flags_dict",
        "cmd_flag",
    ],
)
def test_voice_yes_never_approves_high_risk_confirmation(flag_source):
    async def run() -> None:
        engine = _engine()
        cmd = _cmd()
        if flag_source == "risk":
            verdict = _verdict(risk=0.92)
        elif flag_source == "high":
            verdict = _verdict(high=True)
        elif flag_source == "requires_physical":
            verdict = _verdict(requires_physical=True)
        elif flag_source == "flags_dict":
            verdict = _verdict(flags={"requires_physical": True})
        else:
            setattr(cmd, "requires_physical", True)
            verdict = _verdict()
        task = asyncio.create_task(engine._gui_confirm(cmd, verdict))
        for _ in range(50):
            if engine._pending_confirm is not None:
                break
            await asyncio.sleep(0)
        pending = engine._pending_confirm
        assert pending is not None and pending.high_risk
        await engine._voice_final("yes")
        assert not task.done(), flag_source
        assert engine._pending_confirm is pending
        # Explicit click/answer still works.
        engine._answer_confirm(True)
        assert await asyncio.wait_for(task, 1.0) is True

    asyncio.run(run())


def test_zero_risk_verdict_still_allows_spoken_yes():
    async def run() -> None:
        engine = _engine()
        task, _pending = await _start_confirm(engine, _verdict(risk=0.0))
        assert not engine._pending_confirm.high_risk
        await engine._voice_final("yes")
        assert await asyncio.wait_for(task, 1.0) is True

    asyncio.run(run())


def test_sequence_confirmation_flags_high_risk_and_allows_voice_otherwise():
    async def run() -> None:
        engine = _engine()
        plan = [{"tool": "desktop_type", "args": {"text": "secret", "requires_physical": True}}]
        task = asyncio.create_task(engine._confirm_sequence(plan, None, "sensitive"))
        for _ in range(50):
            if engine._pending_confirm is not None:
                break
            await asyncio.sleep(0)
        assert engine._pending_confirm.high_risk
        await engine._voice_final("yes")
        assert not task.done()
        engine._answer_confirm(True)
        assert await asyncio.wait_for(task, 1.0) is True

    asyncio.run(run())


# ---------------------------------------------- post-consent local revalidation
def _confirm_engine_with_frames(engine, frames, foreground):
    queue = list(frames)

    async def fresh(timeout=1.0):
        return queue.pop(0) if queue else None

    snapshots = list(foreground)

    def snap():
        if len(snapshots) > 1:
            return snapshots.pop(0)
        return snapshots[0] if snapshots else {"app": "chrome", "title": "Doc"}

    engine._fresh_frame = fresh
    engine._foreground_snapshot = snap
    return engine


def test_post_consent_revalidation_uses_fresh_frame_when_screen_and_foreground_match():
    async def run() -> None:
        engine = _engine()
        marks = (((100, 100, 132, 132), (10, 10, 10)),)
        frame1 = _jpeg_frame(1, marks=marks)
        frame2 = _jpeg_frame(2, marks=marks)
        _confirm_engine_with_frames(engine, [frame2], [{"app": "chrome", "title": "Doc"}])
        engine._gui_confirm = lambda cmd, verdict: asyncio.sleep(0, result=True)
        cmd = parse_line("click 116 116", width=320, height=240)
        assert cmd is not None
        fresh = await engine._maybe_confirm_local(cmd, frame1)
        assert fresh is frame2

        executor = _Executor()
        engine2 = _engine()
        _confirm_engine_with_frames(engine2, [frame2], [{"app": "chrome", "title": "Doc"}])
        engine2._gui_confirm = lambda cmd, verdict: asyncio.sleep(0, result=True)
        await engine2._run_command_list([cmd], frame1, executor, KillSwitch())
        assert len(executor.executed) == 1
        assert executor.executed[0][1] is frame2

    asyncio.run(run())


def test_post_consent_revalidation_aborts_on_changed_screen():
    async def run() -> None:
        engine = _engine()
        marks = (((100, 100, 132, 132), (10, 10, 10)),)
        frame1 = _jpeg_frame(1, marks=marks)
        frame2 = _jpeg_frame(2, bg=(5, 5, 5), marks=marks)
        _confirm_engine_with_frames(engine, [frame2], [{"app": "chrome", "title": "Doc"}])
        engine._gui_confirm = lambda cmd, verdict: asyncio.sleep(0, result=True)
        cmd = parse_line("click 116 116", width=320, height=240)
        assert cmd is not None
        with pytest.raises(_LocalTerminalFailure):
            await engine._maybe_confirm_local(cmd, frame1)

        # Nothing is executed when the screen changed while waiting.
        engine2 = _engine()
        _confirm_engine_with_frames(engine2, [frame2], [{"app": "chrome", "title": "Doc"}])
        engine2._gui_confirm = lambda cmd, verdict: asyncio.sleep(0, result=True)
        executor = _Executor()
        with pytest.raises(_LocalTerminalFailure):
            await engine2._run_command_list([cmd], frame1, executor, KillSwitch())
        assert executor.executed == []

    asyncio.run(run())


def test_post_consent_revalidation_aborts_on_changed_foreground_or_target():
    async def run() -> None:
        marks = (((100, 100, 132, 132), (10, 10, 10)),)
        frame1 = _jpeg_frame(1, marks=marks)
        frame2 = _jpeg_frame(2, marks=marks)
        cmd = parse_line("click 116 116", width=320, height=240)
        assert cmd is not None

        engine = _engine()
        _confirm_engine_with_frames(
            engine,
            [frame2],
            [
                {"app": "chrome", "title": "Doc"},
                {"app": "notepad", "title": "Other"},
            ],
        )
        engine._gui_confirm = lambda cmd, verdict: asyncio.sleep(0, result=True)
        with pytest.raises(_LocalTerminalFailure):
            await engine._maybe_confirm_local(cmd, frame1)

        # Missing fresh frame fails closed too.
        engine2 = _engine()
        _confirm_engine_with_frames(engine2, [None], [{"app": "chrome", "title": "Doc"}])
        engine2._gui_confirm = lambda cmd, verdict: asyncio.sleep(0, result=True)
        with pytest.raises(_LocalTerminalFailure):
            await engine2._maybe_confirm_local(cmd, frame1)

        # Target patch changed while the rest of the frame is identical.
        engine3 = _engine()
        frame2_patch = _jpeg_frame(
            2, marks=(((100, 100, 132, 132), (200, 20, 20)),)
        )
        assert AirDriveEngine._target_patch_changed(frame1, frame2_patch, 116, 116) is True
        assert AirDriveEngine._target_patch_changed(frame1, frame1, 116, 116) is False
        _confirm_engine_with_frames(
            engine3, [frame2_patch], [{"app": "chrome", "title": "Doc"}]
        )
        engine3._gui_confirm = lambda cmd, verdict: asyncio.sleep(0, result=True)
        with pytest.raises(_LocalTerminalFailure):
            await engine3._maybe_confirm_local(cmd, frame1)

    asyncio.run(run())


def test_sequence_post_consent_revalidation_fails_closed_on_change():
    async def run() -> None:
        marks = (((100, 100, 132, 132), (10, 10, 10)),)
        frame1 = _jpeg_frame(1, marks=marks)
        frame_same = _jpeg_frame(2, marks=marks)
        frame_changed = _jpeg_frame(2, bg=(0, 0, 0), marks=marks)
        plan = [{"tool": "desktop_click", "args": {"x": 116, "y": 116}}]

        # Unchanged screen and foreground: consent survives revalidation.
        engine = _engine()
        queue = [frame1, frame_same]
        engine._fresh_frame = lambda timeout=1.0: asyncio.sleep(
            0, result=queue.pop(0) if queue else None
        )
        engine._foreground_snapshot = lambda: {"app": "chrome", "title": "Doc"}
        task = asyncio.create_task(engine._confirm_sequence(plan, None, "risky"))
        for _ in range(50):
            if engine._pending_confirm is not None:
                break
            await asyncio.sleep(0)
        engine._answer_confirm(True)
        assert await asyncio.wait_for(task, 1.0) is True

        # Screen changed while waiting: fail closed.
        engine2 = _engine()
        queue2 = [frame1, frame_changed]
        engine2._fresh_frame = lambda timeout=1.0: asyncio.sleep(
            0, result=queue2.pop(0) if queue2 else None
        )
        engine2._foreground_snapshot = lambda: {"app": "chrome", "title": "Doc"}
        task2 = asyncio.create_task(engine2._confirm_sequence(plan, None, "risky"))
        for _ in range(50):
            if engine2._pending_confirm is not None:
                break
            await asyncio.sleep(0)
        engine2._answer_confirm(True)
        assert await asyncio.wait_for(task2, 1.0) is False

        # Foreground changed while waiting: fail closed.
        engine3 = _engine()
        queue3 = [frame1, frame_same]
        engine3._fresh_frame = lambda timeout=1.0: asyncio.sleep(
            0, result=queue3.pop(0) if queue3 else None
        )
        snaps = iter(
            [
                {"app": "chrome", "title": "Doc"},
                {"app": "notepad", "title": "Other"},
            ]
        )
        engine3._foreground_snapshot = lambda: next(snaps)
        task3 = asyncio.create_task(engine3._confirm_sequence(plan, None, "risky"))
        for _ in range(50):
            if engine3._pending_confirm is not None:
                break
            await asyncio.sleep(0)
        await engine3._voice_final("yes")
        assert await asyncio.wait_for(task3, 1.0) is False

    asyncio.run(run())


def test_clicklabel_post_confirm_revalidation_aborts_before_old_coords_click():
    async def run() -> None:
        engine = _engine()
        marks = (((100, 100, 132, 132), (10, 10, 10)),)
        found = _jpeg_frame(1, marks=marks)
        fresh = _jpeg_frame(2, bg=(0, 0, 0), marks=marks)
        frames = [found, fresh]

        async def fresh_frame(timeout=1.0):
            return frames.pop(0) if frames else fresh

        engine._fresh_frame = fresh_frame
        engine._foreground_snapshot = lambda: {"app": "chrome", "title": "Doc"}
        engine._step_start = lambda *a, **k: None
        engine._step_end = lambda *a, **k: None
        engine._set_state = lambda *a, **k: None
        engine._remember_task = lambda *a, **k: None

        async def locate(label, frame):
            return SimpleNamespace(center=(116.0, 116.0)), frame

        async def gate(cmd, frame, *, label, live):
            async def answer():
                await asyncio.sleep(0.01)
                await engine._voice_final("yes")

            asyncio.create_task(answer())
            ok = await engine._gui_confirm(cmd, _verdict())
            if not ok:
                raise _LocalStopped()

        executor = _Executor()
        engine._locate_click_target = locate
        engine._gate_local_click = gate
        engine._make_local_executor = lambda *, live: (executor, _Ks())
        parsed = fastpath.ParsedLocal(
            "clicklabel", raw="click the Save button", text="Save", action="click"
        )
        with pytest.raises(_LocalTerminalFailure):
            await engine._handle_clicklabel(parsed, "drive")
        assert executor.executed == []
        assert engine._confirm_seq >= 1

    asyncio.run(run())


# ----------------------------------------------------------- orb arming guard
@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _pump(app, n: int = 4) -> None:
    for _ in range(n):
        app.processEvents()


def test_orb_confirm_card_arming_blocks_clicks_until_armed(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    card = orb.ConfirmCard(arm_delay_ms=10_000)
    allowed: list[bool] = []
    canceled: list[bool] = []
    card.allow_clicked.connect(lambda: allowed.append(True))
    card.cancel_clicked.connect(lambda: canceled.append(True))
    try:
        card.resize(528, 180)
        card.show()
        card.set_content("click the Save button", "sends a click")
        _pump(qapp)
        assert card.arm_delay_ms() == 10_000
        assert not card.is_armed()
        assert not card.allow_btn.isEnabled()
        assert card.arm_remaining_ms() > 0
        assert "unlock" in card.allow_btn.toolTip().lower()

        # Clicking Allow during arming does nothing.
        QTest.mouseClick(card.allow_btn, Qt.MouseButton.LeftButton)
        _pump(qapp)
        assert allowed == []

        # Deterministically finish arming (no real 400 ms wait).
        card._arm_deadline = time.monotonic() - 0.001
        card._check_armed()
        assert card.is_armed()
        assert card.allow_btn.isEnabled()
        assert card.arm_remaining_ms() == 0

        QTest.mouseClick(card.allow_btn, Qt.MouseButton.LeftButton)
        _pump(qapp)
        assert allowed == [True]

        # A replaced confirmation re-arms: old armed state cannot leak.
        card.set_content("click another button", "sends another click")
        assert not card.is_armed()
        assert not card.allow_btn.isEnabled()
        QTest.mouseClick(card.allow_btn, Qt.MouseButton.LeftButton)
        _pump(qapp)
        assert allowed == [True]

        # Cancel is available immediately even while Allow is arming.
        QTest.mouseClick(card.cancel_btn, Qt.MouseButton.LeftButton)
        _pump(qapp)
        assert canceled == [True]
    finally:
        card.close()
        card.deleteLater()
        qapp.processEvents()


def test_orb_confirm_card_arming_timer_unlocks(qapp):
    from PySide6.QtTest import QTest

    card = orb.ConfirmCard(arm_delay_ms=25)
    try:
        card.set_content("click", "reason")
        assert not card.is_armed()
        deadline = time.monotonic() + 1.0
        while not card.is_armed() and time.monotonic() < deadline:
            QTest.qWait(10)
            qapp.processEvents()
        assert card.is_armed()
        assert card.allow_btn.isEnabled()
    finally:
        card.disarm()
        card.deleteLater()
        qapp.processEvents()


def test_orb_confirm_card_ignores_keys_while_arming_then_allows(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    card = orb.ConfirmCard(arm_delay_ms=10_000)
    allowed: list[bool] = []
    canceled: list[bool] = []
    card.allow_clicked.connect(lambda: allowed.append(True))
    card.cancel_clicked.connect(lambda: canceled.append(True))
    try:
        card.resize(528, 180)
        card.show()
        card.setFocus()
        card.set_content("click the Save button", "sends a click")
        _pump(qapp)

        # Stray Return/Space/typing during arming are ignored.
        QTest.keyClick(card, Qt.Key.Key_A)
        QTest.keyClick(card, Qt.Key.Key_Return)
        QTest.keyClick(card, Qt.Key.Key_Enter)
        QTest.keyClick(card, Qt.Key.Key_Space)
        _pump(qapp)
        assert allowed == []

        card._arm_deadline = time.monotonic() - 0.001
        card._check_armed()
        QTest.keyClick(card, Qt.Key.Key_Space)
        _pump(qapp)
        assert allowed == [True]

        # Return also approves once armed, after a fresh re-arm.
        card.set_content("click another", "reason")
        card._arm_deadline = time.monotonic() - 0.001
        card._check_armed()
        QTest.keyClick(card, Qt.Key.Key_Return)
        _pump(qapp)
        assert allowed == [True, True]

        # Escape cancels immediately even during arming.
        card.set_content("click once more", "reason")
        QTest.keyClick(card, Qt.Key.Key_Escape)
        _pump(qapp)
        assert canceled == [True]
    finally:
        card.close()
        card.deleteLater()
        qapp.processEvents()


def test_orb_ask_panel_confirm_arming_and_key_routing(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    panel = orb.AskPanel()
    replies: list[bool] = []
    panel.confirm_reply.connect(replies.append)
    try:
        panel.confirm_card.set_arm_delay(10_000)
        panel.show_confirm("click the Save button", "sends a click", 10.0)
        _pump(qapp)
        assert panel.confirm_active()
        assert not panel.confirm_card.is_armed()

        # Space/Return/typing during arming never approve or submit.
        panel.entry.setFocus()
        QTest.keyClick(panel, Qt.Key.Key_Space)
        QTest.keyClick(panel, Qt.Key.Key_Return)
        QTest.keyClicks(panel.entry, "abc")
        _pump(qapp)
        assert replies == []
        assert panel.entry.text() == ""
        assert panel.confirm_active()

        # Armed: Space activates Allow through the panel key router.
        panel.confirm_card._arm_deadline = time.monotonic() - 0.001
        panel.confirm_card._check_armed()
        QTest.keyClick(panel, Qt.Key.Key_Space)
        _pump(qapp)
        assert replies == [True]
        assert not panel.confirm_active()

        # Escape cancels while arming.
        panel.show_confirm("click again", "reason", 10.0)
        _pump(qapp)
        QTest.keyClick(panel, Qt.Key.Key_Escape)
        _pump(qapp)
        assert replies == [True, False]
        assert not panel.confirm_active()
    finally:
        if panel.confirm_active():
            panel.close_confirm()
        panel.hide_panel()
        panel.deleteLater()
        qapp.processEvents()


def test_porcelain_confirm_card_arming_blocks_clicks_and_keys(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from airdrive import porcelain

    card = porcelain.ConfirmCard(arm_delay_ms=10_000)
    allowed: list[bool] = []
    canceled: list[bool] = []
    card.allow_clicked.connect(lambda: allowed.append(True))
    card.cancel_clicked.connect(lambda: canceled.append(True))
    try:
        card.resize(528, 180)
        card.show()
        card.set_content("click the Save button", "sends a click")
        _pump(qapp)
        assert card.arm_delay_ms() == 10_000
        assert not card.is_armed()
        assert not card.allow_btn.isEnabled()
        assert card.arm_remaining_ms() > 0
        assert "unlock" in card.allow_btn.toolTip().lower()

        # Clicks, Space/Return, and typing during arming are ignored.
        QTest.mouseClick(card.allow_btn, Qt.MouseButton.LeftButton)
        QTest.keyClick(card, Qt.Key.Key_Space)
        QTest.keyClick(card, Qt.Key.Key_Return)
        QTest.keyClick(card, Qt.Key.Key_A)
        _pump(qapp)
        assert allowed == []

        card._arm_deadline = time.monotonic() - 0.001
        card._check_armed()
        assert card.is_armed()
        assert card.allow_btn.isEnabled()
        QTest.mouseClick(card.allow_btn, Qt.MouseButton.LeftButton)
        _pump(qapp)
        assert allowed == [True]

        # A replaced confirmation re-arms; Cancel still works immediately.
        card.set_content("click another button", "sends another click")
        assert not card.is_armed()
        assert not card.allow_btn.isEnabled()
        QTest.mouseClick(card.allow_btn, Qt.MouseButton.LeftButton)
        _pump(qapp)
        assert allowed == [True]
        QTest.mouseClick(card.cancel_btn, Qt.MouseButton.LeftButton)
        _pump(qapp)
        assert canceled == [True]
    finally:
        card.close()
        card.deleteLater()
        qapp.processEvents()


def test_porcelain_ask_panel_confirm_arming_and_key_routing(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from airdrive import porcelain

    panel = porcelain.AskPanel()
    replies: list[bool] = []
    panel.confirm_reply.connect(replies.append)
    try:
        panel.confirm_card.set_arm_delay(10_000)
        panel.show_confirm("click the Save button", "sends a click", 10.0)
        _pump(qapp)
        assert panel.confirm_active()
        assert not panel.confirm_card.is_armed()
        assert not panel.confirm_card.allow_btn.isEnabled()

        # Stray keys, Y shortcut, and typed text are swallowed while arming.
        panel.entry.setFocus()
        QTest.keyClicks(panel.entry, "abc")
        QTest.keyClick(panel, Qt.Key.Key_Space)
        QTest.keyClick(panel, Qt.Key.Key_Return)
        QTest.keyClick(panel, Qt.Key.Key_Y)
        _pump(qapp)
        assert replies == []
        assert panel.entry.text() == ""
        assert panel.confirm_active()

        # Armed: Allow button keyboard activation works once.
        panel.confirm_card._arm_deadline = time.monotonic() - 0.001
        panel.confirm_card._check_armed()
        assert panel.confirm_card.allow_btn.isEnabled()
        panel.confirm_card.allow_btn.setFocus()
        QTest.keyClick(panel.confirm_card.allow_btn, Qt.Key.Key_Space)
        _pump(qapp)
        assert replies == [True]
        assert not panel.confirm_active()

        # Escape cancels immediately during arming.
        panel.show_confirm("click again", "reason", 10.0)
        _pump(qapp)
        assert not panel.confirm_card.is_armed()
        QTest.keyClick(panel, Qt.Key.Key_Escape)
        _pump(qapp)
        assert replies == [True, False]
        assert not panel.confirm_active()

        # The Y shortcut is gated by arming too and works from Cancel focus
        # once armed; Return on focused Cancel never approves.
        panel.show_confirm("click once more", "reason", 10.0)
        _pump(qapp)
        panel.confirm_card.cancel_btn.setFocus()
        _pump(qapp)
        QTest.keyClick(panel.confirm_card.cancel_btn, Qt.Key.Key_Y)
        _pump(qapp)
        assert replies == [True, False]
        assert panel.confirm_active()
        panel.confirm_card._arm_deadline = time.monotonic() - 0.001
        panel.confirm_card._check_armed()
        QTest.keyClick(panel.confirm_card.cancel_btn, Qt.Key.Key_Return)
        _pump(qapp)
        assert replies == [True, False]
        assert panel.confirm_active()
        QTest.keyClick(panel.confirm_card.cancel_btn, Qt.Key.Key_Y)
        _pump(qapp)
        assert replies == [True, False, True]
        assert not panel.confirm_active()
    finally:
        if panel.confirm_active():
            panel.close_confirm()
        panel.hide_panel()
        panel.deleteLater()
        qapp.processEvents()
