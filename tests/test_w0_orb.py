"""Wave 0 U1: orb reduced-motion mode and non-colour state signatures."""
from __future__ import annotations

import os
import sys

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.environ.get("QT_QPA_PLATFORM") == "offscreen" and sys.platform == "win32":
    font_dir = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    if os.path.isdir(font_dir):
        os.environ.setdefault("QT_QPA_FONTDIR", font_dir)

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from airdrive.orb import OrbWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _render(state: str, *, t: float = 1.7, age: float = 0.9,
            level: float | None = None, reduced: bool = False,
            size: int = 152) -> QImage:
    cls = type(f"OrbW0Test{size}{int(reduced)}", (OrbWindow,), {"SIZE": size})
    orb = cls()
    orb.set_reduced_motion(reduced)
    orb.set_state(state)
    orb.set_preview_time(t, state_age=age, level=level)
    img = orb.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
    orb.close()
    orb.deleteLater()
    return img


def _pixels(img: QImage) -> list[int]:
    return [img.pixel(x, y) for y in range(img.height()) for x in range(img.width())]


def _luma_pixels(img: QImage, bg: int = 24) -> list[int]:
    """Grayscale screenshot equivalent (alpha composited over dark neutral)."""
    out: list[int] = []
    for y in range(img.height()):
        for x in range(img.width()):
            c = img.pixelColor(x, y)
            a = c.alpha() / 255.0
            lum = (c.red() * 299 + c.green() * 587 + c.blue() * 114) // 1000
            out.append(int(round(lum * a + bg * (1.0 - a))))
    return out


def _diff(a: list[int], b: list[int], threshold: int = 8) -> int:
    return sum(1 for x, y in zip(a, b) if abs(x - y) >= threshold)


def _bounds(img: QImage, threshold: int = 40) -> tuple[int, int, int, int]:
    xs: list[int] = []
    ys: list[int] = []
    for y in range(img.height()):
        for x in range(img.width()):
            if ((img.pixel(x, y) >> 24) & 0xFF) > threshold:
                xs.append(x)
                ys.append(y)
    assert xs and ys
    return min(xs), min(ys), max(xs), max(ys)


def test_state_signatures_are_distinguishable_in_grayscale(qapp):
    states = ("idle", "thinking", "working", "processing")
    gray = {s: _luma_pixels(_render(s, reduced=True)) for s in states}
    assert _diff(gray["thinking"], gray["working"]) > 1200
    assert _diff(gray["idle"], gray["processing"]) > 1200
    assert _diff(gray["thinking"], gray["idle"]) > 800
    assert _diff(gray["working"], gray["idle"]) > 800
    assert _diff(gray["thinking"], gray["processing"]) > 1200


def test_processing_is_flattened_horizontally(qapp):
    idle = _render("idle", reduced=True)
    processing = _render("processing", reduced=True)
    ix0, iy0, ix1, iy1 = _bounds(idle)
    px0, py0, px1, py1 = _bounds(processing)
    idle_w, idle_h = ix1 - ix0 + 1, iy1 - iy0 + 1
    proc_w, proc_h = px1 - px0 + 1, py1 - py0 + 1
    assert proc_h / proc_w < idle_h / idle_w * 0.9
    assert proc_w >= idle_w * 0.95


def test_state_signatures_animate_when_motion_allowed(qapp):
    for state in ("thinking", "working", "processing", "error"):
        a = _luma_pixels(_render(state, t=1.5))
        b = _luma_pixels(_render(state, t=2.1))
        assert _diff(a, b, threshold=5) > 300, state


def test_reduced_motion_freezes_frames_over_time(qapp):
    cases = (
        ("idle", None),
        ("thinking", None),
        ("working", None),
        ("processing", None),
        ("done", None),
        ("error", None),
        ("listening", 0.65),
    )
    for state, level in cases:
        a = _render(state, t=1.4, level=level, reduced=True)
        b = _render(state, t=3.7, level=level, reduced=True)
        assert _pixels(a) == _pixels(b), state


def test_reduced_motion_keeps_real_listening_reaction(qapp):
    calm = _render("listening", level=0.0, reduced=True)
    loud = _render("listening", level=0.85, reduced=True)
    assert _diff(_luma_pixels(calm), _luma_pixels(loud)) > 1200
    x0, _, x1, _ = _bounds(calm)
    lx0, _, lx1, _ = _bounds(loud)
    assert (lx1 - lx0) > (x1 - x0)


def test_reduced_motion_avoids_error_pulse(qapp):
    moving_a = _luma_pixels(_render("error", t=1.40))
    moving_b = _luma_pixels(_render("error", t=1.70))
    assert _diff(moving_a, moving_b, threshold=5) > 100
    reduced_a = _luma_pixels(_render("error", t=1.40, reduced=True))
    reduced_b = _luma_pixels(_render("error", t=1.70, reduced=True))
    assert _diff(reduced_a, reduced_b) == 0


def test_preview_time_is_deterministic_with_reduced_motion(qapp):
    a = _render("working", t=2.0, reduced=True)
    b = _render("working", t=2.0, reduced=True)
    assert _pixels(a) == _pixels(b)
    early = _luma_pixels(_render("done", t=2.0, age=0.05, reduced=True))
    settled = _luma_pixels(_render("done", t=2.0, age=0.9, reduced=True))
    assert _diff(early, settled, threshold=5) > 100


def test_reduced_motion_stops_repaint_timer_and_renders_static_states(qapp):
    orb = OrbWindow()
    try:
        assert orb.reduced_motion is False
        orb.show()
        qapp.processEvents()
        assert orb._anim.isActive()

        orb.set_reduced_motion(True)
        assert orb.reduced_motion is True
        assert not orb._anim.isActive()

        orb.set_state("idle")
        orb.set_preview_time(1.7, state_age=0.9)
        idle = orb.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
        orb.set_state("processing")
        orb.set_preview_time(1.7, state_age=0.9)
        processing = orb.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
        assert orb._prev_state is None and orb._transition == 1.0
        assert _diff(_luma_pixels(idle), _luma_pixels(processing)) > 800

        # A transition in flight collapses cleanly when reduced motion turns on.
        orb.set_reduced_motion(False)
        assert orb._anim.isActive()
        orb.set_state("idle")
        orb.set_state("working")
        assert orb._prev_state == "idle"
        orb.set_reduced_motion(True)
        assert orb._prev_state is None and orb._transition == 1.0
        assert not orb._anim.isActive()
    finally:
        orb.hide()
        orb.close()
        orb.deleteLater()
        qapp.processEvents()


def test_reduced_motion_listening_level_updates_without_timer(qapp):
    orb = OrbWindow()
    try:
        orb.set_reduced_motion(True)
        orb.set_state("listening")
        assert not orb._anim.isActive()
        orb.set_level(0.0)
        calm = orb.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
        orb.set_level(0.85)
        assert orb._level == pytest.approx(0.85)
        loud = orb.grab().toImage().convertToFormat(QImage.Format.Format_ARGB32)
        assert _diff(_luma_pixels(calm), _luma_pixels(loud)) > 800
        orb.clear_level()
        assert orb._level == 0.0 and orb._level_target == 0.0
    finally:
        orb.hide()
        orb.close()
        orb.deleteLater()
        qapp.processEvents()
