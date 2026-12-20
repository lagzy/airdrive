"""Fluid orb rendering, no-ring silhouette, motion, and microphone reactivity tests."""
from __future__ import annotations

import math
import os
import sys
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and sys.platform == "win32":
    font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(font_dir):
        os.environ.setdefault("QT_QPA_FONTDIR", font_dir)

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from airdrive.orb import OrbWindow
from airdrive.porcelain import AirDriveUi


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _render(state: str, *, t: float = 1.7, age: float = 0.9,
            level: float | None = None, size: int = 152) -> QImage:
    cls = type(f"OrbFluidTest{size}", (OrbWindow,), {"SIZE": size})
    orb = cls()
    orb.set_state(state)
    orb.set_preview_time(t, state_age=age, level=level)
    img = orb.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
    orb.close()
    orb.deleteLater()
    return img


def _pixels(img: QImage) -> list[int]:
    return [img.pixel(x, y) for y in range(img.height()) for x in range(img.width())]


def test_fluid_orb_states_render_without_outer_rings(qapp):
    for state in ("idle", "listening", "processing", "thinking", "working", "done", "error"):
        img = _render(state, level=0.72 if state == "listening" else None)
        assert not img.isNull()
        visible = sum(1 for rgba in _pixels(img) if (rgba >> 24) & 0xFF)
        assert visible > 4000, state
        # No orbiting particles/rings outside the liquid sphere: points well
        # beyond the maximum wobble/swell silhouette stay fully transparent.
        cx = cy = img.width() // 2
        for i in range(8):
            ang = math.tau * i / 8.0
            x = int(round(cx + math.cos(ang) * 68.0))
            y = int(round(cy + math.sin(ang) * 68.0))
            assert ((img.pixel(x, y) >> 24) & 0xFF) == 0, (state, i)


def test_orb_state_transition_blends_old_and_new(qapp):
    orb = OrbWindow()
    orb.set_state("idle")
    orb.set_preview_time(1.7)
    old = orb.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
    orb.set_state("working")
    assert orb._prev_state == "idle" and orb._transition == 0.0
    orb._transition = 0.5
    mid = orb.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
    orb._transition = 1.0
    new = orb.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
    old_px, mid_px, new_px = _pixels(old), _pixels(mid), _pixels(new)
    assert sum(1 for a, b in zip(mid_px, old_px) if a != b) > 300
    assert sum(1 for a, b in zip(mid_px, new_px) if a != b) > 300
    assert sum(1 for a, b in zip(old_px, new_px) if a != b) > 500
    orb.close()
    orb.deleteLater()

    orb2 = OrbWindow()
    orb2.set_state("idle")
    orb2.set_state("working")
    orb2._transition = 0.0
    orb2._last_tick = time.monotonic() - 0.03
    orb2._tick()
    assert 0.0 < orb2._transition < 1.0
    orb2._transition = 0.99
    orb2._last_tick = time.monotonic() - 0.1
    orb2._tick()
    assert orb2._prev_state is None and orb2._transition == 1.0
    orb2.close()
    orb2.deleteLater()


def test_listening_orb_reacts_to_real_level(qapp):
    calm = _render("listening", t=1.7, level=0.0)
    loud = _render("listening", t=1.7, level=0.85)
    calm_again = _render("listening", t=1.7, level=0.0)
    assert _pixels(calm) == _pixels(calm_again)
    diff = sum(1 for a, b in zip(_pixels(calm), _pixels(loud)) if a != b)
    assert diff > 1000
    # Loud input also visibly swells the liquid silhouette beyond the calm orb.
    def bounds(img: QImage) -> tuple[int, int]:
        xs = [x for y in range(img.height()) for x in range(img.width())
              if ((img.pixel(x, y) >> 24) & 0xFF) > 40]
        return min(xs), max(xs)
    calm_span = bounds(calm)[1] - bounds(calm)[0]
    loud_span = bounds(loud)[1] - bounds(loud)[0]
    assert loud_span > calm_span


def test_orb_fluid_motion_changes_frames_over_time(qapp):
    for state, level in (("idle", None), ("working", None), ("listening", 0.55)):
        a = _render(state, t=1.5, level=level)
        b = _render(state, t=2.1, level=level)
        diff = sum(1 for pa, pb in zip(_pixels(a), _pixels(b)) if pa != pb)
        assert diff > 500, state


def test_orb_level_smoothing_decay_and_clear(qapp):
    orb = OrbWindow()
    orb.set_level(0.8)
    t = orb._level_at
    orb._step_level(t)
    assert 0.2 < orb._level < 0.5
    for _ in range(12):
        orb._step_level(t)
    assert orb._level > 0.75
    # No fresh level for > 0.16 s decays back to rest.
    orb._level_at = t - 10.0
    for _ in range(80):
        orb._step_level(t)
    assert orb._level == 0.0
    orb.set_level(0.6)
    orb._step_level(time.monotonic())
    assert orb._level > 0.0
    orb.clear_level()
    assert orb._level == 0.0 and orb._level_target == 0.0
    orb.close()
    orb.deleteLater()


def test_ui_level_forwards_to_orb_and_respects_mute_and_typing(qapp):
    ui = AirDriveUi()
    try:
        ui.set_level(0.6)
        assert ui.orb._level_target == pytest.approx(0.6)
        assert ui.subtitles._wave_hist[-1] == pytest.approx(0.6)

        ui.set_muted(True)
        assert ui.orb._level == 0.0 and ui.orb._level_target == 0.0
        ui.set_level(0.9)
        assert ui.orb._level_target == 0.0

        ui.set_muted(False)
        ui.set_voice_mode("typing")
        ui.set_level(0.9)
        assert ui.orb._level_target == 0.0

        ui.set_voice_mode("voice")
        ui.set_level(0.45)
        assert ui.orb._level_target == pytest.approx(0.45)

        # Real UI toggles (panel mute / capsule mute / panel voice button)
        # stay in sync and clear the fluid orb immediately.
        ui.panel.mute_toggled.emit(True)
        assert ui.panel.muted() and ui.subtitles.muted()
        assert ui.orb._level == 0.0 and ui.orb._level_target == 0.0
        ui.panel.mute_toggled.emit(False)
        assert not ui.panel.muted() and not ui.subtitles.muted()
        ui.set_level(0.6)
        assert ui.orb._level_target == pytest.approx(0.6)

        ui.subtitles.mute_toggled.emit(True)
        assert ui.panel.muted() and ui.subtitles.muted()
        assert ui.orb._level == 0.0 and ui.orb._level_target == 0.0
        ui.subtitles.mute_toggled.emit(False)
        ui.set_level(0.4)
        assert ui.orb._level_target == pytest.approx(0.4)

        ui.panel.voice_mode_changed.emit("typing")
        assert ui.subtitles._voice_mode == "typing"
        assert ui.orb._level == 0.0 and ui.orb._level_target == 0.0
        ui.panel.voice_mode_changed.emit("voice")
        ui.set_level(0.5)
        assert ui.orb._level_target == pytest.approx(0.5)
    finally:
        for widget in (ui.subtitles, ui.panel, ui.orb):
            widget.hide()
        ui.deleteLater()
        qapp.processEvents()
