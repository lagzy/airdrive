"""Wave 0 UI tests: capsule motion/accessibility, reduced motion, onboarding, diagnostics."""
from __future__ import annotations

import math
import os
import sys
import types
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and sys.platform == "win32":
    font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(font_dir):
        os.environ.setdefault("QT_QPA_FONTDIR", font_dir)

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from airdrive import porcelain
from airdrive.porcelain import (
    AirDriveUi,
    CARD,
    DIM,
    INK_SOFT,
    MIN_FONT_PX,
    MUTED,
    PANEL_BG,
    SUBTLE,
    SettingsDialog,
    _STATE_UI,
    _TONE_STYLE,
    _font,
    _mono_font,
    _norm_stt_model,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def ui(qapp):
    instance = AirDriveUi()
    yield instance
    try:
        instance.panel.hide_panel()
        instance.panel.hide_panel()
    except Exception:
        pass
    for widget in (instance.subtitles, instance.panel, instance.orb):
        widget.hide()
    instance.deleteLater()
    qapp.processEvents()


def _pump(app, n: int = 3) -> None:
    for _ in range(n):
        app.processEvents()


def _luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    channels = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]

    def linear(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(c) for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(fg: str, bg: str) -> float:
    a, b = _luminance(fg), _luminance(bg)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


def test_contrast_tokens_and_minimum_type_sizes(qapp):
    for token in (MUTED, SUBTLE, DIM, INK_SOFT):
        for bg in (PANEL_BG, CARD, "#ffffff"):
            assert _contrast(token, bg) >= 4.5, (token, bg)
    for name, (_label_text, color, _pulse) in _STATE_UI.items():
        for bg in (PANEL_BG, CARD):
            assert _contrast(color, bg) >= 4.5, (name, color, bg)
    for name, (_bg, fg) in _TONE_STYLE.items():
        fg_hex = fg.name()
        for bg in (PANEL_BG, CARD):
            assert _contrast(fg_hex, bg) >= 4.5, (name, fg_hex, bg)

    assert _font(8.0).pixelSize() >= int(round(MIN_FONT_PX))
    assert _mono_font(6.0).pixelSize() >= int(round(MIN_FONT_PX))
    cap = porcelain.ControlCapsule()
    try:
        assert cap._cap_font().pixelSize() >= 12
    finally:
        cap.deleteLater()


def test_capsule_button_hit_targets_and_accessible_state_names(ui, qapp):
    cap = ui.subtitles
    ui.show()
    _pump(qapp)
    cap.finish_geometry_animation()
    assert cap.height() == int(cap.PILL_H + 2 * cap.S)
    for btn in (cap.mic_btn, cap.stop_btn, cap.clear_btn, cap.expand_btn):
        assert btn.width() >= 32 and btn.height() >= 32
        assert btn.isEnabled() or btn is cap.stop_btn or btn is cap.clear_btn
        assert btn.accessibleName().strip()
        assert not btn.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        g = btn.geometry()
        assert g.left() >= 0 and g.top() >= 0
        assert g.right() < cap.width() and g.bottom() < cap.height()

    assert "Mute" in cap.mic_btn.accessibleName()
    ui.set_muted(True)
    assert "Unmute" in cap.mic_btn.accessibleName()
    ui.set_muted(False)
    ui.set_voice_mode("typing")
    assert "typing" in cap.mic_btn.accessibleName().lower()
    ui.set_voice_mode("voice")

    ui.set_state("working", "Doing work")
    _pump(qapp)
    assert cap.stop_btn.isEnabled()
    assert cap.stop_btn.accessibleName() == "Stop task"
    ui.set_state("idle")
    _pump(qapp)
    assert not cap.stop_btn.isEnabled()

    ui.set_drawing_count(2)
    assert cap.clear_btn.isEnabled()
    assert "2" in cap.clear_btn.accessibleName()
    ui.set_drawing_count(0)
    assert "none" in cap.clear_btn.accessibleName().lower()

    assert cap.expand_btn.accessibleName() == "Open panel"
    cap.set_panel_open(True)
    assert cap.expand_btn.accessibleName() == "Hide panel"

    # Buttons still receive clicks while the capsule is alive/interactive.
    mutes: list[bool] = []
    ui.mute_toggled.connect(mutes.append)
    QTest.mouseClick(cap.mic_btn, Qt.MouseButton.LeftButton)
    assert mutes == [True]
    QTest.mouseClick(cap.mic_btn, Qt.MouseButton.LeftButton)
    assert mutes == [True, False]
    assert not cap.grab().isNull()


def test_capsule_geometry_quantized_debounced_and_stops_timers(ui, qapp):
    cap = ui.subtitles
    ui.show()
    _pump(qapp)
    cap.finish_geometry_animation()
    assert cap.GEO_ANIM_S == pytest.approx(0.18)
    assert not cap.is_geometry_animating()
    assert not cap._anim.isActive()

    base_text = "hello there streaming caption"
    cap.show_caption(base_text, final=False)
    _pump(qapp)
    cap.finish_geometry_animation()
    assert not cap.is_geometry_animating()
    assert cap._pill_w % cap.WIDTH_QUANT == 0.0
    assert cap.width() == int(math.ceil(cap._pill_w + 2 * cap.S))
    start_w = cap._pill_w

    # Small shrink while streaming is absorbed by hysteresis: no width jitter.
    shorter = base_text[:-1]
    cap.show_caption(shorter, final=False)
    assert cap._layout_want_w == start_w
    assert not cap.is_geometry_animating()

    # A real grow coalesces on the debounce timer, then animates smoothly.
    cap.show_caption(base_text + " with noticeably more words streaming now", final=False)
    assert cap._caption_geo_timer.isActive()
    assert cap._layout_want_w == start_w
    QTest.qWait(cap.CAPTION_DEBOUNCE_MS + 40)
    assert cap._layout_want_w > start_w
    floor_w = cap._geo_from_w
    assert cap.is_geometry_animating()
    assert floor_w == pytest.approx(start_w, abs=1.0)
    cap.finish_geometry_animation()
    assert not cap.is_geometry_animating()
    assert cap._pill_w == pytest.approx(cap._layout_want_w)
    assert not cap._geo_timer.isActive()

    # Final caption applies immediately (still animated, snaps on finish).
    cap.show_caption("short final", final=True)
    cap.finish_geometry_animation()
    assert cap._pill_w < start_w
    assert not cap.is_geometry_animating()

    cap.hide_caption()
    cap.finish_geometry_animation()
    cap._ensure_tick()
    _pump(qapp)
    assert not cap._anim.isActive()
    assert not cap.is_geometry_animating()
    assert not cap._geo_timer.isActive()
    assert not cap._caption_geo_timer.isActive()


def test_panel_motion_is_subtle_and_timers_stop_when_settled(ui, qapp):
    panel = ui.panel
    ui.show()
    _pump(qapp)
    panel.hide_panel()
    _pump(qapp)
    assert not panel.isVisible()

    panel.show_panel(activate=False)
    _pump(qapp)
    assert panel.isVisible()
    assert panel._reveal_anim
    assert panel._anim_timer.isActive()
    panel.finish_animations()
    assert not panel._reveal_anim
    assert panel._reveal_t == pytest.approx(1.0)
    assert not panel._anim_timer.isActive()
    assert panel.windowOpacity() == pytest.approx(1.0)

    before_h = panel.height()
    panel.set_task("Long task title " * 10)
    panel.set_steps([
        {"label": "Step one", "done": True, "dur": 1.2},
        {"label": "Step two", "done": False, "icon": "●"},
        {"label": "Step three", "done": False},
    ])
    _pump(qapp)
    assert panel._height_anim or panel.height() != before_h
    panel.finish_animations()
    assert not panel._anim_timer.isActive()
    assert not panel._height_anim
    assert panel.height() == panel._panel_height
    assert panel.height() > before_h

    panel.hide_panel()
    _pump(qapp)
    assert not panel.isVisible()
    assert not panel._anim_timer.isActive()
    # Second hide closes any short fade ghost immediately.
    panel.hide_panel()
    _pump(qapp)
    assert panel._fade_ghost is None


def test_reduced_motion_setting_and_settings_defaults(ui, qapp):
    fresh = AirDriveUi()
    try:
        defaults = fresh.settings()
        assert defaults["stt_model"] == "parakeet"
        assert defaults["reduced_motion"] is False
        assert defaults["onboarded_v1"] is False
    finally:
        for widget in (fresh.subtitles, fresh.panel, fresh.orb):
            widget.hide()
        fresh.deleteLater()
        qapp.processEvents()
    assert _norm_stt_model("") == "parakeet"
    assert _norm_stt_model(None) == "parakeet"
    assert _norm_stt_model("cohere") == "cohere"

    dlg = SettingsDialog()
    try:
        assert dlg.settings()["stt_model"] == "parakeet"
        assert dlg.settings()["reduced_motion"] is False
        dlg.set_settings({"reduced_motion": True, "stt_model": "parakeet"})
        assert dlg.settings()["reduced_motion"] is True
        dlg.set_settings({"reduced_motion": False})
        assert dlg.settings()["reduced_motion"] is False
        assert dlg.close_btn.width() >= 32 and dlg.close_btn.height() >= 32
    finally:
        dlg.close()
        dlg.deleteLater()

    assert ui.settings()["reduced_motion"] is False
    assert hasattr(ui.orb, "set_reduced_motion")
    calls: list[bool] = []
    monkeypatch_orb = ui.orb
    monkeypatch_orb.set_reduced_motion = lambda enabled: calls.append(bool(enabled))  # type: ignore[method-assign]
    ui.set_settings({"reduced_motion": True})
    assert ui.settings()["reduced_motion"] is True
    assert ui.panel._reduced_motion is True
    assert ui.subtitles._reduced_motion is True
    assert calls == [True]
    ui.set_settings({"reduced_motion": False})
    assert calls == [True, False]

    # Reduced motion makes geometry/panel changes settle immediately.
    ui.set_settings({"reduced_motion": True})
    ui.show()
    _pump(qapp)
    cap = ui.subtitles
    cap.finish_geometry_animation()
    before = cap.geometry()
    orb_g = ui.orb.geometry()
    ui.move_orb(orb_g.x() + 45, orb_g.y() + 30)
    _pump(qapp)
    assert not cap.is_geometry_animating()
    assert cap.geometry() != before
    cap.show_caption("instant caption", final=True)
    _pump(qapp)
    assert not cap.is_geometry_animating()
    ui.show_panel()
    _pump(qapp)
    assert ui.panel.isVisible()
    assert not ui.panel._reveal_anim
    assert not ui.panel._anim_timer.isActive()
    ui.hide_panel()
    _pump(qapp)
    assert not ui.panel.isVisible()


def _fake_doctor(monkeypatch, text: str):
    import airdrive

    module = types.ModuleType("airdrive.doctor")
    module.format_report = lambda: text  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "airdrive.doctor", module)
    monkeypatch.setattr(airdrive, "doctor", module, raising=False)
    return module


def test_error_notice_is_persistent_with_recovery_actions(ui, qapp, monkeypatch):
    ui.show()
    _pump(qapp)
    panel = ui.panel
    panel.show_error("Something could not be completed")
    _pump(qapp)
    panel.finish_animations()
    assert panel._error_notice_active
    assert panel.error_frame.isVisible()
    assert panel.notice.text() == "Something could not be completed"
    assert not hasattr(panel, "_error_timer")
    assert panel.copy_diagnostics_btn.height() >= 30
    assert panel.open_logs_btn.height() >= 30
    assert panel.dismiss_error_btn.height() >= 30
    for btn in (panel.copy_diagnostics_btn, panel.open_logs_btn, panel.dismiss_error_btn):
        assert btn.accessibleName().strip()
        assert btn.toolTip().strip()

    # Persistence: normal event-loop turns do not clear the error.
    QTest.qWait(120)
    _pump(qapp)
    assert panel._error_notice_active
    assert panel.error_frame.isVisible()

    _fake_doctor(monkeypatch, "DIAGNOSTIC REPORT")
    QTest.mouseClick(panel.copy_diagnostics_btn, Qt.MouseButton.LeftButton)
    assert QApplication.clipboard().text() == "DIAGNOSTIC REPORT"
    assert panel.copy_diagnostics_btn.text() == "Copied"

    opened: list[Path] = []
    monkeypatch.setattr(porcelain, "_open_in_file_manager", lambda path: opened.append(Path(path)) or True)
    QTest.mouseClick(panel.open_logs_btn, Qt.MouseButton.LeftButton)
    assert opened and opened[-1] == Path.home() / ".airdrive"
    # Opening logs does not dismiss the error.
    assert panel._error_notice_active

    QTest.mouseClick(panel.dismiss_error_btn, Qt.MouseButton.LeftButton)
    _pump(qapp)
    panel.finish_animations()
    assert not panel._error_notice_active
    assert not panel.error_frame.isVisible()
    assert not panel.notice.isVisible()

    # Next state change also clears a persistent error.
    panel.show_error("Second failure")
    _pump(qapp)
    panel.finish_animations()
    assert panel._error_notice_active
    panel.set_state("idle")
    _pump(qapp)
    panel.finish_animations()
    assert not panel._error_notice_active
    assert not panel.error_frame.isVisible()


def test_reduced_motion_stops_status_dot_pulse(ui, qapp):
    panel = ui.panel
    ui.show_panel()
    panel.finish_animations()
    panel.set_state("thinking")
    _pump(qapp)
    assert panel._pulse_timer.isActive()
    assert panel.status_dot._pulse is True
    ui.set_settings({"reduced_motion": True})
    panel.set_state("thinking")
    _pump(qapp)
    assert not panel._pulse_timer.isActive()
    assert panel.status_dot._pulse is False
    ui.hide_panel()
    _pump(qapp)


def test_onboarding_is_non_blocking_and_one_time(ui, qapp):
    panel = ui.panel
    assert hasattr(ui, "show_onboarding")
    ui.show_onboarding()
    _pump(qapp)
    assert panel.isVisible()
    assert panel.onboarding_frame.isVisible()
    assert panel._onboarding_active
    assert ui.settings()["onboarded_v1"] is True
    assert panel.onboarding_dismiss_btn.height() >= 30
    assert panel.onboarding_dismiss_btn.accessibleName().strip()
    panel.finish_animations()

    # Calling again is a one-time no-op (does not reopen after dismissal).
    QTest.mouseClick(panel.onboarding_dismiss_btn, Qt.MouseButton.LeftButton)
    _pump(qapp)
    panel.finish_animations()
    assert not panel.onboarding_frame.isVisible()
    ui.hide_panel()
    _pump(qapp)
    ui.show_onboarding()
    _pump(qapp)
    assert not panel.isVisible()

    # A UI initialized with onboarded_v1=True never shows the welcome hint.
    done = AirDriveUi({"onboarded_v1": True})
    try:
        done.show_onboarding()
        _pump(qapp)
        assert not done.panel.isVisible()
        assert not done.panel.onboarding_frame.isVisible()
    finally:
        for widget in (done.subtitles, done.panel, done.orb):
            widget.hide()
        done.deleteLater()
        qapp.processEvents()


def test_remaining_controls_have_accessible_names(ui, qapp):
    panel = ui.panel
    assert panel.settings_btn.accessibleName().strip()
    assert panel.quit_btn.accessibleName().strip()
    assert panel.entry.accessibleName().strip()
    assert panel.ask_box.mic_btn.accessibleName().strip()
    assert panel.ask_box.voice_btn.accessibleName().strip()
    assert panel.ask_box.send_btn.accessibleName().strip()
    assert panel.segmented.accessibleName().strip()
    assert panel.status_label.accessibleName().strip()
    assert panel.onboarding_dismiss_btn.accessibleName().strip()

    dlg = SettingsDialog()
    try:
        for widget in (
            dlg.close_btn,
            dlg.instructions,
            dlg.speed_combo,
            dlg.voice_combo,
            dlg.talk_combo,
            dlg.mic_combo,
            dlg.confirm_combo,
            dlg.stt_combo,
            dlg.reduced_motion_combo,
            dlg.model_combo,
            dlg.effort_combo,
            dlg.quit_btn,
            dlg.cancel_btn,
            dlg.save_btn,
        ):
            assert widget.accessibleName().strip()
        assert dlg.reduced_motion_combo.toolTip().strip()
    finally:
        dlg.close()
        dlg.deleteLater()
