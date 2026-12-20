"""Offscreen tests for the persistent porcelain control capsule."""
from __future__ import annotations

import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and sys.platform == "win32":
    font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(font_dir):
        os.environ.setdefault("QT_QPA_FONTDIR", font_dir)

from PySide6.QtCore import QObject, QRect, Qt, Signal
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from airdrive.porcelain import AirDriveUi, ControlCapsule, SubtitleWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def ui(qapp):
    ui = AirDriveUi()
    yield ui
    try:
        ui.panel.hide_panel()
    except Exception:
        pass
    for widget in (ui.subtitles, ui.panel, ui.orb):
        widget.hide()
    ui.deleteLater()
    qapp.processEvents()


def _pump(app, n: int = 3) -> None:
    for _ in range(n):
        app.processEvents()


def _settle(cap: ControlCapsule, app) -> None:
    """Snap animated capsule geometry so positional assertions are stable."""
    cap.finish_geometry_animation()
    _pump(app)


def test_capsule_window_flags_and_class_compat(ui, qapp):
    assert SubtitleWindow is ControlCapsule
    assert isinstance(ui.subtitles, ControlCapsule)
    cap = ui.subtitles
    flags = cap.windowFlags()
    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.Tool
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.WindowDoesNotAcceptFocus
    assert not (flags & Qt.WindowType.WindowTransparentForInput)
    assert not cap.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    assert cap.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert cap.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert cap.height() == int(cap.PILL_H + 2 * cap.S)
    for btn in (cap.mic_btn, cap.stop_btn, cap.clear_btn, cap.expand_btn):
        assert btn.focusPolicy() == Qt.FocusPolicy.NoFocus


def test_capsule_visible_with_orb_and_repositions(ui, qapp):
    cap = ui.subtitles
    assert not cap.isVisible()
    ui.show()
    _pump(qapp)
    assert ui.orb.isVisible()
    assert cap.isVisible()

    orb_g = ui.orb.geometry()
    cap_g = cap.geometry()
    assert cap_g.top() > orb_g.bottom()
    assert abs(cap_g.center().x() - orb_g.center().x()) <= 1

    ui.move_orb(orb_g.x() + 40, orb_g.y() + 25)
    _pump(qapp)
    _settle(cap, qapp)
    moved_orb = ui.orb.geometry()
    moved_cap = cap.geometry()
    assert moved_cap.top() > moved_orb.bottom()
    assert abs(moved_cap.center().x() - moved_orb.center().x()) <= 1
    assert moved_cap.top() != cap_g.top()

    screen = QApplication.primaryScreen().availableGeometry()
    ui.move_orb(screen.left() - 200, screen.top() + 20)
    _pump(qapp)
    _settle(cap, qapp)
    clamped = cap.geometry()
    assert clamped.left() >= screen.left()
    assert cap.isVisible()

    ui._hide_all()
    _pump(qapp)
    assert not cap.isVisible()
    assert not ui.orb.isVisible()

    ui.show()
    _pump(qapp)
    assert cap.isVisible()


def test_capsule_buttons_emit_facade_signals(ui, qapp):
    cap = ui.subtitles
    ui.show()
    _pump(qapp)

    stops: list[int] = []
    mutes: list[bool] = []
    clears: list[int] = []
    ui.stop_clicked.connect(lambda: stops.append(1))
    ui.mute_toggled.connect(mutes.append)
    ui.clear_clicked.connect(lambda: clears.append(1))

    # Stop is disabled when idle, enabled while working/processing.
    assert not cap.stop_btn.isEnabled()
    QTest.mouseClick(cap.stop_btn, Qt.MouseButton.LeftButton)
    assert stops == []
    ui.set_state("working", "Clicking button")
    _pump(qapp)
    assert cap.stop_btn.isEnabled()
    QTest.mouseClick(cap.stop_btn, Qt.MouseButton.LeftButton)
    assert stops == [1]

    # Mic toggles muted and updates the panel + capsule visuals.
    assert cap.mic_btn.isEnabled()
    QTest.mouseClick(cap.mic_btn, Qt.MouseButton.LeftButton)
    assert mutes == [True]
    assert cap.muted()
    assert cap.mic_btn._kind == "mic_off"
    assert ui.panel.muted()
    QTest.mouseClick(cap.mic_btn, Qt.MouseButton.LeftButton)
    assert mutes == [True, False]
    assert not cap.muted()
    assert cap.mic_btn._kind == "mic"

    # Clear is disabled until drawings exist.
    assert not cap.clear_btn.isEnabled()
    QTest.mouseClick(cap.clear_btn, Qt.MouseButton.LeftButton)
    assert clears == []
    ui.set_drawing_count(2)
    _pump(qapp)
    assert cap.clear_btn.isEnabled()
    QTest.mouseClick(cap.clear_btn, Qt.MouseButton.LeftButton)
    assert clears == [1]

    # Expand toggles the panel and updates the chevron state.
    assert not ui.panel.isVisible()
    assert cap.expand_btn._kind == "chevron_down"
    QTest.mouseClick(cap.expand_btn, Qt.MouseButton.LeftButton)
    _pump(qapp)
    assert ui.panel.isVisible()
    assert cap.expand_btn._kind == "chevron_up"
    assert cap.isVisible()
    QTest.mouseClick(cap.expand_btn, Qt.MouseButton.LeftButton)
    _pump(qapp)
    assert not ui.panel.isVisible()
    assert cap.expand_btn._kind == "chevron_down"


def test_drawing_count_enables_clear_and_shows_tooltip(ui):
    cap = ui.subtitles
    assert cap.drawing_count() == 0
    assert not cap.clear_btn.isEnabled()
    ui.set_drawing_count(0)
    assert not cap.clear_btn.isEnabled()

    ui.set_drawing_count(1)
    assert cap.clear_btn.isEnabled()
    assert "1 drawing" in cap.clear_btn.toolTip()
    ui.set_drawing_count(3)
    assert cap.clear_btn.isEnabled()
    assert "3 drawings" in cap.clear_btn.toolTip()
    ui.set_drawing_count(-2)
    assert cap.drawing_count() == 0
    assert not cap.clear_btn.isEnabled()

    # The same setter is what app.py wires to bridge.drawings_changed.
    class FakeBridge(QObject):
        drawings_changed = Signal(int)

    bridge = FakeBridge()
    bridge.drawings_changed.connect(ui.set_drawing_count)
    bridge.drawings_changed.emit(4)
    assert cap.drawing_count() == 4
    assert cap.clear_btn.isEnabled()
    assert "4" in cap.clear_btn.toolTip()


def test_muted_typing_and_caption_state_text(ui, qapp):
    cap = ui.subtitles
    ui.show()
    _pump(qapp)
    ui.set_task("")
    ui.set_state("idle")
    ui.set_muted(False)
    ui.set_voice_mode("voice")
    _pump(qapp)
    assert cap._display_text() == ("Ready", False)

    ui.set_muted(True)
    assert cap._display_text()[0] == "Mic muted"
    assert cap.mic_btn._kind == "mic_off"
    assert not cap.mic_btn._active
    ui.set_muted(False)
    assert cap.mic_btn._kind == "mic"
    assert cap.mic_btn._active

    ui.set_voice_mode("typing")
    assert cap.mic_btn._kind == "mic_off"
    assert not cap.mic_btn._active
    assert cap._display_text()[0] == "Typing"
    ui.set_voice_mode("voice")
    assert cap.mic_btn._kind == "mic"

    ui.set_state("listening", "Listening…")
    assert cap._display_text() == ("Listening…", False)
    assert not cap.stop_btn.isEnabled()

    # Live partial and final captions override status text transiently.
    ui.set_transcript("partial", "hello there")
    assert cap._display_text() == ("hello there", True)
    assert not cap._caption_final
    ui.set_transcript("final", "done speaking")
    assert cap._display_text() == ("done speaking", True)
    assert cap._caption_final
    assert cap.isVisible()

    # Opening the panel hides the transient caption but keeps the capsule.
    ui.show_panel()
    _pump(qapp)
    assert cap.isVisible()
    assert cap._display_text() == ("Listening…", False)
    ui.hide_panel()
    _pump(qapp)

    # Expiry clears only the caption text, never the capsule window.
    cap.show_caption("temporary words", final=False)
    assert cap._display_text()[0] == "temporary words"
    cap._caption_hide_at = 0.0
    cap._tick()
    assert cap.isVisible()
    assert cap._display_text()[0] == "Listening…"

    # Typing mode + muted text and long text stay compact (<= 2 lines box).
    ui.set_state("working", "A very long status " * 40)
    _pump(qapp)
    assert cap.height() == int(cap.PILL_H + 2 * cap.S)
    assert cap.width() <= 480
    assert not cap.grab().isNull()


def test_capsule_waveform_follows_real_mic_level(ui, qapp):
    cap = ui.subtitles
    ui.show()
    ui.set_state("listening", "Listening…")
    _pump(qapp)

    silent = cap._bar_heights()
    assert max(silent) <= cap.WAVE_BASE_H + 0.01

    # Quiet vs loud microphone samples produce different wave heights.
    for _ in range(cap.WAVE_BARS):
        ui.set_level(0.25)
        cap._tick()
    quiet = max(cap._bar_heights())
    cap._reset_wave()
    for _ in range(cap.WAVE_BARS):
        ui.set_level(0.95)
        cap._tick()
    loud = max(cap._bar_heights())
    assert quiet > max(silent) + 0.5
    assert loud > quiet + 4.0
    assert cap._anim.isActive()
    assert any(v > 0.0 for v in cap._wave_hist)

    # With no fresh microphone input the bars decay back to rest and the
    # animation timer stops; nothing oscillates synthetically.
    ui.set_state("idle")
    cap.hide_caption()
    cap._level_at = 0.0
    for _ in range(40):
        cap._step_wave(1.0)
    cap._ensure_tick()
    assert max(cap._bar_heights()) <= cap.WAVE_BASE_H + 0.01
    assert not cap._anim.isActive()

    # Silent samples do not start the timer; stale peaks do not survive a
    # hide/reshow cycle.
    ui.set_level(0.0)
    assert not cap._anim.isActive()
    for _ in range(cap.WAVE_BARS):
        ui.set_level(0.9)
        cap._tick()
    assert max(cap._bar_heights()) > cap.WAVE_BASE_H
    cap.hide_capsule()
    cap._level_at = 0.0
    cap.show_capsule()
    _pump(qapp)
    assert max(cap._bar_heights()) <= cap.WAVE_BASE_H + 0.01
    assert not cap._anim.isActive()

    # Muted / typing-only modes ignore incoming levels and show flat bars.
    ui.set_voice_mode("voice")
    cap.set_level(0.9)
    cap._tick()
    assert max(cap._bar_heights()) > cap.WAVE_BASE_H
    ui.set_muted(True)
    cap.set_level(1.0)
    assert cap._bar_heights() == [3.2] * cap.WAVE_BARS
    ui.set_muted(False)
    ui.set_voice_mode("typing")
    cap.set_level(1.0)
    assert cap._bar_heights() == [3.2] * cap.WAVE_BARS
    ui.set_voice_mode("voice")


def test_ai_replies_appear_only_in_capsule_not_overlay_bubble(ui, qapp):
    from airdrive.bridge import Bridge
    from airdrive.overlay import AirDriveOverlay

    bridge = Bridge()
    ov = AirDriveOverlay(bridge, preview_size=(800, 600))
    try:
        # Mirror app.py wiring: AI replies go to the capsule, not the panel
        # transcript or the old overlay speech bubble.
        bridge.say_text.connect(ui.show_say)
        ui.show()
        ui.show_panel()
        _pump(qapp)
        bridge.say_text.emit("Here is the answer")
        _pump(qapp)

        cap = ui.subtitles
        assert ov._say is None
        assert cap._display_text() == ("Here is the answer", True)
        assert ui.panel.transcript_line._text == ""
        assert "Here is the answer" not in ui.panel.transcript_line.toolTip()
    finally:
        ov._timer.stop()
        ov.close()


def test_capsule_animation_timer_only_runs_while_active(ui, qapp):
    cap = ui.subtitles
    ui.show()
    _pump(qapp)
    ui.set_state("idle")
    cap.hide_caption()
    _pump(qapp)
    assert not cap._anim.isActive()

    # Working without microphone input no longer runs a synthetic timer.
    ui.set_state("working", "Action")
    _pump(qapp)
    assert not cap._anim.isActive()

    # Real sound starts the waveform timer, and stale input stops it.
    for _ in range(cap.WAVE_BARS):
        cap.set_level(0.8)
        cap._tick()
    _pump(qapp)
    assert cap._anim.isActive()
    ui.set_state("idle")
    cap.hide_caption()
    cap._level_at = 0.0
    for _ in range(40):
        cap._step_wave(1.0)
    cap._ensure_tick()
    assert not cap._anim.isActive()


def test_anchor_and_panel_open_below_capsule(ui, qapp):
    ui.show()
    _pump(qapp)
    orb_g = QRect(ui.orb.geometry())
    cap_g = QRect(ui.subtitles.geometry())
    anchor = ui.say_anchor_rect()
    assert anchor is not None
    assert anchor.bottom() == cap_g.bottom()
    assert anchor.bottom() > orb_g.bottom()

    ui.show_panel()
    _pump(qapp)
    assert ui.panel.isVisible()
    panel_g = ui.panel.geometry()
    # AskPanel draws its card inside PANEL_SHADOW, starting below the anchor.
    from airdrive.porcelain import PANEL_SHADOW

    card_top = panel_g.top() + PANEL_SHADOW
    assert card_top > cap_g.bottom()
    assert ui.subtitles.isVisible()
    ui.hide_panel()
    _pump(qapp)
