"""Fluid Porcelain Light orb renderer for AirDrive.

The orb is a glassy sphere filled with overlapping colour currents that flow on
Lissajous paths (no orbiting particles/asteroids and no rings around the orb).
Its silhouette gently morphs like a liquid drop. In the listening state real
microphone level drives the swell, surface wobble, brightness and internal
sound-wave ribbons through :func:`paint_orb`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QConicalGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return lo
    if value != value:  # NaN
        return lo
    return lo if value < lo else hi if value > hi else value


def _c(value: Any, alpha: int | None = None) -> QColor:
    col = QColor(value) if not isinstance(value, QColor) else QColor(value)
    if alpha is not None:
        col.setAlpha(max(0, min(255, int(alpha))))
    return col


def _mix(a: Any, b: Any, t: float) -> QColor:
    ca, cb = QColor(a), QColor(b)
    t = _clamp(float(t))
    return QColor(
        int(round(ca.red() + (cb.red() - ca.red()) * t)),
        int(round(ca.green() + (cb.green() - ca.green()) * t)),
        int(round(ca.blue() + (cb.blue() - ca.blue()) * t)),
        int(round(ca.alpha() + (cb.alpha() - ca.alpha()) * t)),
    )


@dataclass(frozen=True)
class _OrbSpec:
    pal: tuple[str, ...]
    flow: float
    swirl_deg: float
    swirl_alpha: int
    wobble: float
    breath_amp: float
    breath_speed: float
    blob_r: float
    core: str
    core_alpha: int
    phase_boost: float = 1.0
    swell: float = 0.0
    wave: bool = False


def _spec(state: str, level: float) -> _OrbSpec:
    lv = _clamp(level)
    if state == "listening":
        return _OrbSpec(
            pal=("#4fe0ff", "#34e3a4", "#3db8ff", "#7c7cff", "#7ff5e0"),
            flow=1.18,
            swirl_deg=88.0,
            swirl_alpha=int(22 + 16 * lv),
            wobble=0.018 + 0.052 * lv,
            breath_amp=0.010,
            breath_speed=1.9,
            blob_r=0.84 + 0.12 * lv,
            core="#b8f6ff",
            core_alpha=int(64 + 52 * lv),
            swell=0.045 * lv,
            wave=True,
        )
    if state == "processing":
        return _OrbSpec(
            pal=("#4fe0ff", "#7c7cff", "#9b5cff", "#3db8ff", "#ffb86b"),
            flow=1.25,
            swirl_deg=190.0,
            swirl_alpha=30,
            wobble=0.024,
            breath_amp=0.022,
            breath_speed=4.4,
            blob_r=0.82,
            core="#c0c8ff",
            core_alpha=66,
        )
    if state == "thinking":
        return _OrbSpec(
            pal=("#ffad24", "#ff6f3d", "#9b5cff", "#ff4f9a", "#ffd166"),
            flow=0.62,
            swirl_deg=48.0,
            swirl_alpha=26,
            wobble=0.024,
            breath_amp=0.024,
            breath_speed=2.0,
            blob_r=0.86,
            core="#ffd99b",
            core_alpha=66,
        )
    if state == "working":
        return _OrbSpec(
            pal=("#ffad24", "#ff6a3d", "#9b5cff", "#ff4f9a", "#ffd166"),
            flow=1.65,
            swirl_deg=150.0,
            swirl_alpha=30,
            wobble=0.030,
            breath_amp=0.022,
            breath_speed=3.1,
            blob_r=0.90,
            core="#ffc57f",
            core_alpha=72,
        )
    if state == "done":
        return _OrbSpec(
            pal=("#2edb92", "#5ce0ff", "#3db8ff", "#7cf0b8", "#ffb86b"),
            flow=0.32,
            swirl_deg=12.0,
            swirl_alpha=20,
            wobble=0.014,
            breath_amp=0.008,
            breath_speed=1.2,
            blob_r=0.86,
            core="#9cf6d5",
            core_alpha=62,
        )
    if state == "error":
        return _OrbSpec(
            pal=("#ff554d", "#ff6a3d", "#ff3f6a", "#c04bff", "#ff8054"),
            flow=0.90,
            swirl_deg=75.0,
            swirl_alpha=24,
            wobble=0.034,
            breath_amp=0.032,
            breath_speed=6.0,
            blob_r=0.84,
            core="#ffab99",
            core_alpha=64,
            phase_boost=2.4,
        )
    return _OrbSpec(
        pal=("#ff8a3d", "#ff4f6d", "#8b5cff", "#38c9ff", "#ffbf5e"),
        flow=0.42,
        swirl_deg=18.0,
        swirl_alpha=22,
        wobble=0.018,
        breath_amp=0.014,
        breath_speed=1.45,
        blob_r=0.86,
        core="#ffb27a",
        core_alpha=58,
    )


def _liquid_path(cx: float, cy: float, R: float, t: float, spec: _OrbSpec) -> QPainterPath:
    """A softly lobed liquid-droplet silhouette (no rigid circle outline)."""
    speed = spec.flow * spec.phase_boost
    p2 = t * speed * 0.55 + 0.4
    p3 = -t * speed * 0.72 + 1.3
    p4 = t * speed * 0.90 + 2.1
    a2 = spec.wobble * 0.78
    a3 = spec.wobble * 0.95
    a4 = spec.wobble * 0.38
    path = QPainterPath()
    n = 72
    for i in range(n + 1):
        th = 2.0 * math.pi * i / n
        rr = R * (1.0 + a2 * math.sin(2.0 * th + p2) + a3 * math.sin(3.0 * th + p3) + a4 * math.sin(4.0 * th + p4))
        x = cx + math.cos(th) * rr
        y = cy + math.sin(th) * rr
        if i == 0:
            path.moveTo(x, y)
        else:
            path.lineTo(x, y)
    path.closeSubpath()
    return path


def _paint_sound_waves(p: QPainter, cx: float, cy: float, R: float, t: float, level: float) -> None:
    """Soft internal liquid wave ribbons driven by real microphone level."""
    lv = _clamp(level)
    for w in range(3):
        y_mid = cy + R * (-0.46 + 0.46 * w) + R * 0.045 * math.sin(t * 1.4 + w * 1.3)
        amp = R * (0.032 + 0.150 * lv) * (0.78 + 0.22 * math.sin(t * 2.2 + w * 0.9))
        phase = t * 2.1 + w * 1.9
        path = QPainterPath()
        pts = 34
        for j in range(pts):
            u = j / float(pts - 1)
            x = cx + (u * 2.0 - 1.0) * R * 1.16
            y = (
                y_mid
                + math.sin(u * 2.0 * math.pi * 1.35 + phase) * amp
                + math.sin(u * 2.0 * math.pi * 2.2 - phase * 0.55 + w * 0.8) * amp * 0.34
            )
            if j == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        alpha = int((22 + 118 * lv) * (0.82 + 0.18 * math.sin(t * 2.7 + w * 1.1)))
        alpha = max(0, min(210, alpha))
        p.setBrush(Qt.BrushStyle.NoBrush)
        # soft wide halo + crisp thin liquid highlight
        p.setPen(QPen(_c("#d8fbff", int(alpha * 0.25)), R * 0.18, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)
        p.setPen(QPen(_c("#f2feff" if w == 1 else "#a9f5ff", alpha), R * 0.052, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(path)


def paint_orb(
    p: QPainter,
    *,
    state: str,
    t: float,
    age: float,
    level: float,
    cx: float,
    cy: float,
    R: float,
    done_env: float = 0.0,
) -> None:
    """Paint the fluid orb in logical 76px coordinates."""
    lv = _clamp(level)
    sound = lv if state == "listening" else 0.0
    spec = _spec(state, lv)
    sw = 1.0 + spec.breath_amp * math.sin(t * spec.breath_speed) + spec.swell
    if state == "error":
        sw = 1.0 + spec.breath_amp * (0.55 + 0.45 * math.sin(t * spec.breath_speed))

    p.save()
    p.translate(cx, cy)
    p.scale(sw, sw)
    p.translate(-cx, -cy)

    shape = _liquid_path(cx, cy, R, t, spec)

    # deep glassy base
    base = QRadialGradient(QPointF(cx - R * 0.30, cy - R * 0.38), R * 1.72)
    base.setColorAt(0.0, QColor(44, 46, 68))
    base.setColorAt(0.55, QColor(24, 25, 38))
    base.setColorAt(1.0, QColor(24, 22, 40))
    p.fillPath(shape, base)

    p.save()
    p.setClipPath(shape)

    # slow colour wash (soft vortex, never a ring)
    n = len(spec.pal)
    wash = QConicalGradient(QPointF(cx, cy), -t * spec.swirl_deg)
    for i, hexcol in enumerate(spec.pal):
        wash.setColorAt(i / float(n), _c(hexcol, spec.swirl_alpha))
    wash.setColorAt(1.0, _c(spec.pal[0], spec.swirl_alpha))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(wash))
    p.drawEllipse(QPointF(cx, cy), R * 1.06, R * 1.06)

    # overlapping colour currents on non-circular Lissajous paths; large and
    # soft so they blend like ink in water instead of reading as orbiting balls
    for i, hexcol in enumerate(spec.pal):
        fx = cx + R * (
            0.38 * math.sin(t * spec.flow * (0.61 + 0.07 * i) + i * 1.9)
            + 0.20 * math.cos(t * spec.flow * (0.93 + 0.04 * i) + i * 2.7)
        )
        fy = cy + R * (
            0.36 * math.cos(t * spec.flow * (0.53 + 0.09 * i) + i * 2.2)
            + 0.20 * math.sin(t * spec.flow * (0.87 + 0.05 * i) + i * 1.4)
        )
        rr = R * spec.blob_r * (0.95 + 0.12 * math.sin(t * spec.flow * 0.7 + i * 1.8))
        col = QColor(hexcol)
        grad = QRadialGradient(QPointF(fx, fy), rr)
        boost = int(18 * sound)
        grad.setColorAt(0.0, _c(col, min(250, 232 + boost)))
        grad.setColorAt(0.36, _c(col, min(225, 176 + boost)))
        grad.setColorAt(0.72, _c(col, 62))
        grad.setColorAt(1.0, _c(col, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(grad))
        p.drawEllipse(QPointF(fx, fy), rr, rr)

    # drifting liquid sheen inside the sphere
    shx = cx + R * 0.34 * math.cos(t * spec.flow * 0.48 + 0.7)
    shy = cy + R * 0.28 * math.sin(t * spec.flow * 0.56 + 1.1)
    sheen = QRadialGradient(QPointF(shx, shy), R * 0.72)
    sheen.setColorAt(0.0, QColor(255, 255, 255, 22 + int(16 * sound)))
    sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(sheen))
    p.drawEllipse(QPointF(shx, shy), R * 0.72, R * 0.72)

    # luminous core (expands/brightens with real sound while listening)
    core_r = R * ((0.78 + 0.22 * sound) if state == "listening" else 0.86)
    core = QRadialGradient(QPointF(cx, cy + R * 0.08), core_r)
    core_white = min(180, spec.core_alpha + (int(48 * sound) if state == "listening" else 0))
    core.setColorAt(0.0, QColor(255, 255, 255, core_white))
    core.setColorAt(
        0.36,
        _c(_mix(spec.core, QColor("#ffffff"), 0.45), min(140, 40 + (int(36 * sound) if state == "listening" else 0))),
    )
    core.setColorAt(0.72, _c(spec.core, 16))
    core.setColorAt(1.0, _c(spec.core, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(core))
    p.drawEllipse(QPointF(cx, cy + R * 0.08), core_r, core_r)

    if spec.wave:
        _paint_sound_waves(p, cx, cy, R, t, sound)

    # depth toward the glass rim
    shade = QRadialGradient(QPointF(cx - R * 0.20, cy - R * 0.24), R * 1.62)
    shade.setColorAt(0.0, QColor(0, 0, 0, 0))
    shade.setColorAt(0.62, QColor(0, 0, 0, 0))
    shade.setColorAt(0.86, QColor(4, 5, 10, 40))
    shade.setColorAt(1.0, QColor(2, 3, 8, 84))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(shade))
    p.drawEllipse(QPointF(cx, cy), R * 1.04, R * 1.04)

    # glass bead specular; drifts very slightly with the flow
    hx = cx - R * 0.35 + R * 0.05 * math.sin(t * 0.9)
    hy = cy - R * 0.40 + R * 0.04 * math.cos(t * 1.1)
    spec_r = R * 0.44
    highlight = QRadialGradient(QPointF(hx, hy), spec_r)
    highlight.setColorAt(0.0, QColor(255, 255, 255, 116))
    highlight.setColorAt(0.45, QColor(255, 255, 255, 40))
    highlight.setColorAt(1.0, QColor(255, 255, 255, 0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(highlight))
    p.drawEllipse(QPointF(hx, hy), spec_r, spec_r)
    p.setBrush(QColor(255, 255, 255, 148))
    p.drawEllipse(QPointF(hx - R * 0.035, hy - R * 0.055), 1.55, 1.1)

    p.restore()  # end shape clip

    # done: soft inner green bloom + white check (no outer ring)
    if state == "done" and done_env > 0.0:
        env = _clamp(done_env)
        bloom_r = R * (0.62 + 0.30 * env)
        bloom = QRadialGradient(QPointF(cx, cy), bloom_r)
        bloom.setColorAt(0.0, _c("#3ddc97", int(170 * env)))
        bloom.setColorAt(0.52, _c("#63e3ff", int(74 * env)))
        bloom.setColorAt(1.0, _c("#3ddc97", 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(bloom))
        p.drawEllipse(QPointF(cx, cy), bloom_r, bloom_r)
        scale_in = min(1.0, max(0.0, age) / 0.22)
        sc = 0.55 + 0.45 * (1.0 - (1.0 - scale_in) ** 3)
        sc += 0.035 * math.sin(scale_in * math.pi)
        p.save()
        p.translate(cx, cy)
        p.scale(sc, sc)
        chk = QPainterPath()
        chk.moveTo(-8.5, 0.6)
        chk.lineTo(-2.8, 6.2)
        chk.lineTo(9.0, -6.0)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c("#3ddc97", int(125 * env)), 8.0, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(chk)
        p.setPen(QPen(_c("#f8fffc", int(250 * env)), 3.6, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPath(chk)
        p.restore()

    # error: inner red bloom + exclamation, no outer ring
    elif state == "error":
        pulse = 0.82 + 0.18 * math.sin(t * 6.5)
        bloom_r = R * 0.92
        bloom = QRadialGradient(QPointF(cx, cy), bloom_r)
        bloom.setColorAt(0.0, _c("#ff5f57", int(92 * pulse)))
        bloom.setColorAt(0.58, _c("#ff5f57", int(28 * pulse)))
        bloom.setColorAt(1.0, _c("#ff5f57", 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(bloom))
        p.drawEllipse(QPointF(cx, cy), bloom_r, bloom_r)
        p.save()
        p.translate(cx, cy)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c("#ff5f57", int(110 * pulse)), 8.0, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(0.0, -7.6), QPointF(0.0, 1.4))
        p.setPen(QPen(QColor(255, 244, 242, 244), 3.6, Qt.PenStyle.SolidLine,
                      Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(0.0, -7.6), QPointF(0.0, 1.4))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 244, 242, 244))
        p.drawEllipse(QPointF(0.0, 7.2), 2.1, 2.1)
        p.restore()

    p.restore()
