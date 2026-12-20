"""QPainter rendering for the AirDrive drawing overlay.

Pure painting and layout in logical widget pixels: no window handling here.
The overlay owns state, command parsing, timers and hover; this module turns
drawings, ink, cards, the pointer target and the say bubble into pixels in the
dark-glass look shared with the rest of the app.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontInfo,
    QFontMetricsF,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)

try:  # package import
    from . import theme
except ImportError:  # pragma: no cover - direct script execution
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from airdrive import theme

# ---- timings and sizes (logical pixels / seconds) ----
FADE_IN = 0.15
FADE_OUT = 0.80
LIFE = 6.0
DRAW_TIME = 0.45
INK_MIN_DRAW, INK_MAX_DRAW = 0.2, 6.0
SPEED_PRESETS = {"slow": 300.0, "normal": 700.0, "fast": 1600.0}
SPEED_DEFAULT = {"pen": 700.0, "marker": 900.0, "stroke": 1400.0}
SPEED_MIN, SPEED_MAX = 50.0, 4000.0
BADGE_D = 26.0
ANSWER_W = 460.0
CARD_MAX_W = 280.0
CARD_MIN_W = 140.0
# Default body top for the transient AI reply bubble: below the 152px
# top-center orb (which occupies y=18..170 on its startup screen) with a
# 14px gap below the 10px tail tip. The overlay overrides this from the live
# orb geometry when available.
SAY_TOP = 194.0
SAY_GAP = 14.0
SAY_TAIL_H = 10.0
SAY_HOLD = 4.0
SAY_FADE_IN = 0.25
SAY_FADE_OUT = 0.45
POINTER_DURATION = 0.9
CLOSE_SIZE = 24.0

INK_VERBS = ("stroke", "pen", "marker")
SHAPE_VERBS = ("box", "highlight", "circle", "ellipse")
CARD_VERBS = ("card", "answer")


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def ease_out_cubic(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 3


def speed_value(args: dict, verb: str) -> float:
    raw = args.get("speed")
    if isinstance(raw, str):
        s = SPEED_PRESETS.get(raw.strip().lower())
        if s is None:
            try:
                s = float(raw)
            except ValueError:
                s = None
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        s = float(raw)
    else:
        s = None
    if s is None:
        s = SPEED_DEFAULT.get(verb, 700.0)
    return clamp(s, SPEED_MIN, SPEED_MAX)


def polyline_length(pts: list[QPointF]) -> float:
    total = 0.0
    for a, b in zip(pts, pts[1:]):
        total += math.hypot(b.x() - a.x(), b.y() - a.y())
    return total


def ink_draw_time(length: float, speed: float) -> float:
    return clamp(length / max(speed, 1.0), INK_MIN_DRAW, INK_MAX_DRAW)


# ---- colour helpers ----
def color_with_alpha(color: QColor, factor: float) -> QColor:
    out = QColor(color)
    out.setAlpha(int(clamp(round(color.alpha() * factor), 0, 255)))
    return out


def luminance(color: QColor) -> float:
    return (0.2126 * color.redF() + 0.7152 * color.greenF() + 0.0722 * color.blueF())


def readable_tint(color: QColor, factor: float = 0.2) -> QColor:
    """A colour that stays visible on a porcelain/white surface."""
    c = QColor(color)
    if luminance(c) > 0.52:
        c = c.darker(165)
    c.setAlpha(color.alpha())
    return c


# ---- fonts ----
_FONTS: dict[tuple, QFont] = {}


_SEGOE_NAMES = (
    "segoe ui variable text",
    "segoe ui variable display",
    "segoe ui variable small",
    "segoe ui variable",
    "segoe ui",
)


def ui_font(size: int = 10, weight: QFont.Weight = QFont.Weight.Normal, family: str | None = None) -> QFont:
    key = (size, weight, family)
    f = _FONTS.get(key)
    if f is None:
        f = theme.font(size, weight, family)
        if family is None:
            # theme.font checks the requested family name; verify what actually
            # resolved (offscreen/minimal font databases can substitute a serif).
            actual = QFontInfo(f).family().lower()
            if actual not in _SEGOE_NAMES:
                alt = theme.font(size, weight, theme.FONT_FALLBACK)
                if QFontInfo(alt).family().lower() == "segoe ui":
                    f = alt
        _FONTS[key] = f
    return f


def mono_font(size: int = 10) -> QFont:
    key = ("mono", size)
    f = _FONTS.get(key)
    if f is None:
        f = QFont("Consolas", size)
        f.setStyleHint(QFont.StyleHint.Monospace)
        f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
        if "consolas" not in QFontInfo(f).family().lower():
            alt = QFont("Courier New", size)
            alt.setStyleHint(QFont.StyleHint.Monospace)
            if "courier" in QFontInfo(alt).family().lower():
                f = alt
        _FONTS[key] = f
    return f


def _pen(color: QColor, width: float, cap=Qt.PenCapStyle.RoundCap, join=Qt.PenJoinStyle.RoundJoin) -> QPen:
    pen = QPen(QColor(color))
    pen.setWidthF(float(width))
    pen.setCapStyle(cap)
    pen.setJoinStyle(join)
    return pen


# ---- geometry helpers (mirroring the macOS client) ----
def smooth_path(pts: list[QPointF]) -> QPainterPath:
    """Catmull-Rom spline through every point as cubic Beziers."""
    path = QPainterPath()
    if not pts:
        return path
    path.moveTo(pts[0])
    n = len(pts)
    if n == 2:
        path.lineTo(pts[1])
        return path
    for i in range(n - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n - 1, i + 2)]
        c1 = QPointF(p1.x() + (p2.x() - p0.x()) / 6.0, p1.y() + (p2.y() - p0.y()) / 6.0)
        c2 = QPointF(p2.x() - (p3.x() - p1.x()) / 6.0, p2.y() - (p3.y() - p1.y()) / 6.0)
        path.cubicTo(c1, c2, p2)
    return path


def arrow_control(a: QPointF, b: QPointF, straight: bool = False) -> QPointF | None:
    if straight:
        return None
    dx, dy = b.x() - a.x(), b.y() - a.y()
    d = math.hypot(dx, dy)
    if d <= 1.0:
        return None
    nx, ny = -dy / d, dx / d
    if ny > 0 or (ny == 0 and nx > 0):
        nx, ny = -nx, -ny
    bend = min(d * 0.2, 80.0)
    return QPointF((a.x() + b.x()) / 2.0 + nx * bend, (a.y() + b.y()) / 2.0 + ny * bend)


def edge_point(rect: QRectF, toward: QPointF, center: QPointF) -> QPointF:
    dx, dy = toward.x() - center.x(), toward.y() - center.y()
    if dx == 0 and dy == 0:
        return QPointF(center)
    tx = math.inf if dx == 0 else (rect.width() / 2.0) / abs(dx)
    ty = math.inf if dy == 0 else (rect.height() / 2.0) / abs(dy)
    t = min(tx, ty, 1.0)
    return QPointF(center.x() + dx * t, center.y() + dy * t)


def arrow_to_element(rect: QRectF, bounds: QRectF, reach: float = 90.0) -> tuple[QPointF, QPointF]:
    """An arrow that comes in from outside the element and stops just short."""
    c = rect.center()
    dirs = ((-1, -1), (1, -1), (-1, 1), (1, 1))
    start = QPointF(rect.left() - reach, rect.top() - reach * 0.6)
    inset = bounds.adjusted(12, 12, -12, -12)
    for dx, dy in dirs:
        sx = (rect.left() if dx < 0 else rect.right()) + dx * reach
        sy = (rect.top() if dy < 0 else rect.bottom()) + dy * reach * 0.6
        s = QPointF(sx, sy)
        if inset.contains(s):
            start = s
            break
    end = edge_point(rect.adjusted(-6, -6, 6, 6), start, c)
    return start, end


def ellipse_path(rect: QRectF) -> QPainterPath:
    """Ellipse starting at the top, clockwise (the way a hand would draw it)."""
    path = QPainterPath()
    cx, cy = rect.center().x(), rect.center().y()
    rx, ry = rect.width() / 2.0, rect.height() / 2.0
    n = 96
    path.moveTo(cx, cy - ry)
    for i in range(1, n + 1):
        a = -math.pi / 2.0 + 2.0 * math.pi * i / n
        path.lineTo(cx + rx * math.cos(a), cy + ry * math.sin(a))
    path.closeSubpath()
    return path


def trim_path(path: QPainterPath, fraction: float) -> QPainterPath:
    """The first `fraction` of a path by arc length, as a smooth-enough polyline."""
    if fraction >= 0.9995:
        return QPainterPath(path)
    if fraction <= 0.0005:
        return QPainterPath()
    try:
        length = path.length()
    except Exception:
        length = 0.0
    samples = int(clamp(length / 2.5 + 24.0, 48, 360))
    out = QPainterPath()
    for i in range(samples + 1):
        t = fraction * i / samples
        pt = path.pointAtPercent(clamp(t, 0.0, 1.0))
        if i == 0:
            out.moveTo(pt)
        else:
            out.lineTo(pt)
    return out


# ---- the drawing item ----
@dataclass
class DrawItem:
    id: str
    verb: str
    color: QColor
    width: float = 3.0
    text: str = ""
    icon: str | None = None
    keep: bool = False
    straight: bool = False
    speed: float = 700.0
    start: float = 0.0
    draw_time: float = DRAW_TIME
    until: float = math.inf
    # Geometry, all in logical overlay coordinates.
    rect: QRectF | None = None            # box/highlight/ellipse/circle bbox
    a: QPointF | None = None              # line/arrow start
    b: QPointF | None = None              # line/arrow end
    pts: list[QPointF] | None = None      # stroke/pen/marker points
    badge_n: int = 0                      # step number
    anchor: QPointF | None = None         # step centre, label/text origin, card point
    place_mode: str = "default"           # card/answer: default | point | rect
    el_rect: QRectF | None = None         # card/answer anchored to an element
    _path: QPainterPath | None = field(default=None, repr=False, compare=False)
    _layout_key: tuple[int, int] | None = field(default=None, repr=False, compare=False)
    _layout: "ItemLayout | None" = field(default=None, repr=False, compare=False)

    # -- timing --
    @property
    def is_ink(self) -> bool:
        return self.verb in INK_VERBS

    @property
    def is_persistent(self) -> bool:
        return self.keep or self.verb == "answer" or self.until == math.inf

    def opacity(self, now: float) -> float:
        fin = clamp((now - self.start) / FADE_IN, 0.0, 1.0)
        if self.until == math.inf:
            fout = 1.0
        else:
            fout = clamp((self.until + FADE_OUT - now) / FADE_OUT, 0.0, 1.0)
        return fin * fout

    def progress(self, now: float) -> float:
        if self.draw_time <= 0:
            return 1.0
        u = clamp((now - self.start) / self.draw_time, 0.0, 1.0)
        if self.is_ink:
            return u
        return ease_out_cubic(u)

    def gone(self, now: float) -> bool:
        return self.until != math.inf and now > self.until + FADE_OUT

    def drawing(self, now: float) -> bool:
        """True while ink/shapes are still being drawn or fading in.

        A small tail past draw_time guarantees one tick paints progress 1
        (ink would otherwise stay a few pixels short during its hold).
        """
        return now <= self.start + max(self.draw_time, FADE_IN) + 0.06

    def fading(self, now: float) -> bool:
        return self.until != math.inf and self.until <= now <= self.until + FADE_OUT

    def animating(self, now: float) -> bool:
        return self.drawing(now) or self.fading(now)

    # -- path cache --
    def path(self) -> QPainterPath:
        if self._path is not None:
            return self._path
        path = QPainterPath()
        v = self.verb
        if v in ("box", "highlight") and self.rect is not None:
            r = self.rect.normalized()
            radius = min(8.0, min(r.width(), r.height()) / 3.0)
            path.addRoundedRect(r, radius, radius)
        elif v in ("circle", "ellipse") and self.rect is not None:
            path = ellipse_path(self.rect.normalized())
        elif v == "line" and self.a is not None and self.b is not None:
            path.moveTo(self.a)
            path.lineTo(self.b)
        elif v == "arrow" and self.a is not None and self.b is not None:
            path.moveTo(self.a)
            c = arrow_control(self.a, self.b, self.straight)
            if c is None:
                path.lineTo(self.b)
            else:
                path.quadTo(c, self.b)
        elif v == "underline" and self.a is not None and self.b is not None:
            a, b = self.a, self.b
            dx, dy = b.x() - a.x(), b.y() - a.y()
            length = math.hypot(dx, dy)
            path.moveTo(a)
            if length > 0.01:
                # A slight hand-drawn wave along the line: the pen wobbles a
                # little off the straight stroke, never off the endpoints.
                nx, ny = -dy / length, dx / length
                bend = clamp(length * 0.015, 1.0, 4.0)
                c1 = QPointF(a.x() + dx * 0.33 + nx * bend, a.y() + dy * 0.33 + ny * bend)
                c2 = QPointF(a.x() + dx * 0.67 - nx * bend * 0.6, a.y() + dy * 0.67 - ny * bend * 0.6)
                path.cubicTo(c1, c2, b)
            else:
                path.lineTo(b)
        elif v in INK_VERBS and self.pts:
            path = smooth_path(self.pts)
        self._path = path
        return path

    def invalidate(self) -> None:
        self._layout_key = None
        self._layout = None


@dataclass
class ItemLayout:
    hit_rect: QRectF
    visual_rect: QRectF | None = None
    pill_rect: QRectF | None = None
    card_rect: QRectF | None = None
    body_rect: QRectF | None = None
    header_h: float = 0.0
    doc: QTextDocument | None = None
    view_h: float = 0.0
    content_w: float = 0.0
    text_pos: QPointF | None = None


# ---- pills, icons ----
def pill_metrics(text: str, icon: str | None = None) -> tuple[float, float, float]:
    """(width, height, text x offset) of a label pill."""
    fm = QFontMetricsF(ui_font(10, QFont.Weight.DemiBold))
    tw = fm.horizontalAdvance(text) if text else 0.0
    marker_w = 12.0 if icon else 6.0
    text_x = 11.0 + marker_w + 7.0
    w = text_x + tw + 12.0
    h = max(26.0, math.ceil(fm.height()) + 9.0)
    return w, h, text_x


def paint_icon(p: QPainter, name: str, center: QPointF, size: float, color: QColor) -> None:
    """A small vector stand-in for an SF Symbol name (labels, cards, steps)."""
    key = (name or "").lower()
    c = QColor(color)
    if luminance(c) < 0.12:
        c = QColor(theme.INK)
    s = size / 2.0
    cx, cy = center.x(), center.y()
    p.save()
    p.translate(cx, cy)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(c))
    if "star" in key:
        path = QPainterPath()
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            r = s if i % 2 == 0 else s * 0.44
            pt = QPointF(r * math.cos(ang), r * math.sin(ang))
            path.moveTo(pt) if i == 0 else path.lineTo(pt)
        path.closeSubpath()
        p.drawPath(path)
    elif "check" in key:
        pen = _pen(c, max(1.6, size * 0.17))
        p.setPen(pen)
        path = QPainterPath()
        path.moveTo(-s * 0.62, 0.02 * s)
        path.lineTo(-s * 0.16, s * 0.5)
        path.lineTo(s * 0.68, -s * 0.5)
        p.drawPath(path)
    elif "warn" in key or "exclam" in key or "triangle" in key:
        tri = QPainterPath()
        tri.moveTo(0, -s * 0.92)
        tri.lineTo(s * 0.95, s * 0.78)
        tri.lineTo(-s * 0.95, s * 0.78)
        tri.closeSubpath()
        p.drawPath(tri)
        ink = QColor(theme.CARD_BG)
        p.setPen(_pen(ink, max(1.4, size * 0.13)))
        p.drawLine(QPointF(0, -s * 0.36), QPointF(0, s * 0.22))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(ink))
        p.drawEllipse(QPointF(0, s * 0.52), max(0.8, size * 0.08), max(0.8, size * 0.08))
    elif "info" in key:
        pen = _pen(c, max(1.5, size * 0.14))
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(0.0, 0.0), s * 0.86, s * 0.86)
        p.drawLine(QPointF(0, -s * 0.1), QPointF(0, s * 0.45))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(c))
        p.drawEllipse(QPointF(0, -s * 0.48), max(0.8, size * 0.09), max(0.8, size * 0.09))
    elif "heart" in key:
        path = QPainterPath()
        path.moveTo(0, s * 0.86)
        path.cubicTo(-s * 1.3, s * 0.1, -s * 0.82, -s * 0.95, 0, -s * 0.32)
        path.cubicTo(s * 0.82, -s * 0.95, s * 1.3, s * 0.1, 0, s * 0.86)
        p.drawPath(path)
    elif any(k in key for k in ("arrow", "location", "paperplane", "cursor", "pointer", "chevron", "link")):
        path = QPainterPath()
        path.moveTo(-s * 0.72, -s * 0.72)
        path.lineTo(s * 0.82, 0)
        path.lineTo(-s * 0.72, s * 0.72)
        path.lineTo(-s * 0.3, 0)
        path.closeSubpath()
        p.drawPath(path)
    elif any(k in key for k in ("speaker", "sound", "wave", "mic", "bubble", "text", "note")):
        bars = ((-s * 0.62, 0.42), (0.0, 0.9), (s * 0.62, 0.6))
        p.setPen(_pen(c, max(1.6, size * 0.17)))
        for bx, bh in bars:
            p.drawLine(QPointF(bx, -s * bh), QPointF(bx, s * bh))
    else:
        # 4-point sparkle
        path = QPainterPath()
        k = 0.3
        pts = [(0, -s), (s * k, -s * k), (s, 0), (s * k, s * k), (0, s), (-s * k, s * k), (-s, 0), (-s * k, -s * k)]
        for i, (x, y) in enumerate(pts):
            path.moveTo(x, y) if i == 0 else path.lineTo(x, y)
        path.closeSubpath()
        p.drawPath(path)
    p.restore()


def _soft_shadow_round(p: QPainter, rect: QRectF, radius: float, spread: float = 14.0, dy: float = 4.0,
                       strength: float = 1.0) -> None:
    """Layered shadows for a rounded rect (cheap, smooth enough at 30 Hz)."""
    layers = 8
    for i in range(layers):
        t = i / float(layers - 1)          # 0 = far, thin; 1 = near, denser
        grow = spread * (1.0 - t) ** 1.35
        a = (0.024 + 0.034 * t) * strength
        r = rect.adjusted(-grow, -grow + dy, grow, grow + dy)
        path = QPainterPath()
        path.addRoundedRect(r, radius + grow, radius + grow)
        p.fillPath(path, QColor(0, 0, 0, int(clamp(255 * a, 0, 255))))


def _draw_pill(p: QPainter, rect: QRectF, text: str, icon: str | None, color: QColor,
               alpha: float = 1.0) -> None:
    if alpha <= 0.004 or not text:
        return
    base = p.opacity()
    p.save()
    if alpha < 0.999:
        p.setOpacity(base * alpha)
    r = rect
    radius = r.height() / 2.0
    _soft_shadow_round(p, r, radius, spread=6.0, dy=1.8, strength=0.42)
    path = QPainterPath()
    path.addRoundedRect(r, radius, radius)
    p.fillPath(path, QColor("#fffdfa"))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(QColor(27, 28, 32, 28), 1.1))
    p.drawPath(path)

    cy = r.center().y()
    if icon:
        paint_icon(p, icon, QPointF(r.left() + 11.0 + 6.0, cy), 12.0, readable_tint(color, 0.08))
    else:
        # small glowing accent dot
        dot = QPointF(r.left() + 11.0 + 3.0, cy)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(color_with_alpha(color, 0.16)))
        p.drawEllipse(dot, 5.6, 5.6)
        p.setBrush(QBrush(readable_tint(color, 0.1)))
        p.drawEllipse(dot, 3.1, 3.1)

    fm = QFontMetricsF(ui_font(10, QFont.Weight.DemiBold))
    _, _, text_x = pill_metrics(text, icon)
    baseline = cy + (fm.ascent() - fm.descent()) / 2.0
    p.setFont(ui_font(10, QFont.Weight.DemiBold))
    p.setPen(QColor("#1b1c20"))
    p.drawText(QPointF(r.left() + text_x, baseline), text)
    p.restore()


# ---- shape strokes ----
def _paint_stroke(p: QPainter, path: QPainterPath, color: QColor, width: float, halo: bool = True) -> None:
    p.save()
    p.setBrush(Qt.BrushStyle.NoBrush)
    # soft outer glow
    p.setPen(_pen(color_with_alpha(color, 0.08), width + 14.0))
    p.drawPath(path)
    p.setPen(_pen(color_with_alpha(color, 0.14), width + 8.0))
    p.drawPath(path)
    p.setPen(_pen(color_with_alpha(color, 0.24), width + 3.0))
    p.drawPath(path)
    if halo and width <= 10.0:
        p.setPen(_pen(QColor(0, 0, 0, 86), width + 2.5))
        p.drawPath(path)
    p.setPen(_pen(color, width))
    p.drawPath(path)
    p.restore()


def _paint_marker(p: QPainter, path: QPainterPath, color: QColor, width: float) -> None:
    p.save()
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(color_with_alpha(color, 0.10), width + 9.0))
    p.drawPath(path)
    p.setPen(_pen(color_with_alpha(color, 0.16), width + 3.0))
    p.drawPath(path)
    p.setPen(_pen(color_with_alpha(color, 0.34), width))
    p.drawPath(path)
    p.restore()


def _paint_arrow_head(p: QPainter, tip: QPointF, angle: float, width: float, color: QColor) -> None:
    size = 12.0 + width * 1.55
    spread = math.pi / 7.0
    lx = tip.x() - math.cos(angle - spread) * size
    ly = tip.y() - math.sin(angle - spread) * size
    rx = tip.x() - math.cos(angle + spread) * size
    ry = tip.y() - math.sin(angle + spread) * size
    head = QPainterPath()
    head.moveTo(tip)
    head.lineTo(lx, ly)
    head.lineTo(rx, ry)
    head.closeSubpath()
    p.save()
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(color_with_alpha(color, 0.20), 8.0))
    p.drawPath(head)
    p.setPen(_pen(QColor(0, 0, 0, 96), 3.0))
    p.drawPath(head)
    p.setBrush(QBrush(color))
    p.setPen(_pen(color, 1.3))
    p.drawPath(head)
    p.restore()


def _draw_shape_label(p: QPainter, item: DrawItem, lay: ItemLayout, k: float) -> None:
    if lay.pill_rect is None or not item.text:
        return
    sub = clamp((k - 0.58) / 0.42, 0.0, 1.0)
    if sub <= 0.004:
        return
    base = p.opacity()
    p.save()
    p.setOpacity(base * sub)
    c = lay.pill_rect.center()
    s = 0.93 + 0.07 * ease_out_cubic(sub)
    p.translate(c)
    p.scale(s, s)
    p.translate(-c)
    _draw_pill(p, lay.pill_rect, item.text, item.icon, item.color)
    p.restore()


# ---- markdown answer card ----
def build_answer_document(text: str, accent: QColor, width: float) -> QTextDocument:
    doc = QTextDocument()
    doc.setDocumentMargin(0.0)
    doc.setDefaultFont(ui_font(11))
    doc.setMarkdown(text or "")
    doc.setTextWidth(width)

    ink = QColor("#1b1c20")
    ink_soft = QColor("#4e5058")
    cyan = QColor("#b4451f")
    warm = QColor("#a8411c")

    b = doc.begin()
    while b.isValid():
        bf = b.blockFormat()
        heading = bf.headingLevel()
        is_code = bf.nonBreakableLines()
        is_list = b.textList() is not None
        if is_list:
            cursor = QTextCursor(b)
            mark_fmt = QTextCharFormat()
            mark_fmt.setForeground(accent)
            mark_fmt.setFontWeight(QFont.Weight.Bold)
            cursor.setBlockCharFormat(mark_fmt)
        it = b.begin()
        while not it.atEnd():
            fr = it.fragment()
            cf = fr.charFormat()
            fam = cf.font().family().lower()
            fixed = cf.font().fixedPitch() or fam in ("monospace", "courier new", "courier")
            if fixed:
                cf.setFont(mono_font(10))
                cf.setFontFixedPitch(True)
                cf.setFontPointSize(10.0 if is_code else 9.5)
                if is_code:
                    cf.setForeground(ink_soft)
                    cf.setBackground(QColor(0, 0, 0, 0))
                else:
                    cf.setForeground(warm)
                    cf.setBackground(QColor(27, 28, 32, 15))
            else:
                if heading:
                    cf.setFontPointSize(15.0 if heading == 1 else 14.0 if heading == 2 else 12.5)
                    cf.setFontWeight(QFont.Weight.DemiBold)
                    cf.setForeground(ink)
                else:
                    cf.setForeground(ink)
                if cf.isAnchor() or cf.anchorHref():
                    cf.setAnchor(False)
                    cf.setAnchorHref("")
                    cf.setForeground(cyan)
                    cf.setFontUnderline(True)
            cur = QTextCursor(b)
            cur.setPosition(fr.position())
            cur.setPosition(fr.position() + fr.length(), QTextCursor.MoveMode.KeepAnchor)
            cur.setCharFormat(cf)
            it += 1

        nxt = b.next()
        prv = b.previous()
        prev_code = prv.isValid() and prv.blockFormat().nonBreakableLines()
        next_code = nxt.isValid() and nxt.blockFormat().nonBreakableLines()

        def _list_style(blk) -> int | None:
            if blk is None or not blk.isValid():
                return None
            lst = blk.textList()
            return int(lst.format().style().value) if lst is not None else None

        prev_style = _list_style(prv)
        next_style = _list_style(nxt)
        bf2 = QTextBlockFormat(bf)

        def line_height(pct: float) -> None:
            try:
                bf2.setLineHeight(float(pct), QTextBlockFormat.LineHeightTypes.ProportionalHeight)
            except Exception:
                pass

        if is_code:
            bf2.setBackground(QColor(27, 28, 32, 13))
            bf2.setLeftMargin(9.0)
            bf2.setRightMargin(9.0)
            bf2.setTopMargin(0.0 if prev_code else 4.0)
            bf2.setBottomMargin(0.0 if next_code else 4.0)
            line_height(124.0)
        elif heading:
            first = not prv.isValid()
            bf2.setTopMargin(0.0 if first else (10.0 if heading == 1 else 8.0))
            bf2.setBottomMargin(4.0)
            line_height(120.0)
        elif is_list:
            cur_style = int(b.textList().format().style().value) if b.textList() is not None else None
            same_prev = prev_style is not None and prev_style == cur_style
            same_next = next_style is not None and next_style == cur_style
            bf2.setTopMargin(2.0 if same_prev else 6.5)
            bf2.setBottomMargin(2.0 if same_next else 4.5)
            line_height(128.0)
        elif bf.leftMargin() > 0:
            # blockquote
            bf2.setTopMargin(3.0)
            bf2.setBottomMargin(5.0)
            bf2.setLeftMargin(max(bf.leftMargin(), 28.0))
            line_height(130.0)
        else:
            bf2.setTopMargin(1.0)
            bf2.setBottomMargin(7.0)
            line_height(132.0)
        QTextCursor(b).setBlockFormat(bf2)
        b = nxt
    doc.setTextWidth(width)
    return doc


# ---- layout (shared by painting, hover and erase) ----
def _place_card(w: float, h: float, item: DrawItem, sw: float, sh: float) -> QRectF:
    margin = 14.0
    area = QRectF(margin, margin, max(1.0, sw - 2 * margin), max(1.0, sh - 2 * margin))
    rect: QRectF | None = None
    default_x = sw - 24.0 - w
    if item.verb == "answer" and item.place_mode == "default":
        rect = QRectF(default_x, 176.0, w, h)
    elif item.place_mode == "point" and item.anchor is not None:
        ax, ay = item.anchor.x(), item.anchor.y()
        cands = (QRectF(ax + 14.0, ay, w, h), QRectF(ax - 14.0 - w, ay, w, h), QRectF(ax, ay + 14.0, w, h))
        for c in cands:
            if area.contains(c):
                rect = QRectF(c)
                break
        if rect is None:
            rect = QRectF(ax + 14.0, ay, w, h)
    elif item.place_mode == "rect" and item.el_rect is not None:
        el = item.el_rect
        cands = (
            QRectF(el.right() + 12.0, el.top(), w, h),
            QRectF(el.left() - 12.0 - w, el.top(), w, h),
            QRectF(el.left(), el.bottom() + 12.0, w, h),
            QRectF(el.left(), el.top() - 12.0 - h, w, h),
        )
        for c in cands:
            if area.contains(c):
                rect = QRectF(c)
                break
        if rect is None:
            rect = QRectF(el.right() + 12.0, el.top(), w, h)
    else:
        rect = QRectF(default_x, 176.0, w, h)
    x = clamp(rect.x(), area.left(), max(area.left(), area.right() - w))
    y = clamp(rect.y(), area.top(), max(area.top(), area.bottom() - h))
    return QRectF(x, y, w, h)


def _card_body_text(text: str, width: float) -> tuple[float, float]:
    """(natural width, wrapped height) for note-card body text at font 10pt."""
    fm = QFontMetricsF(ui_font(10))
    lines = (text or "").split("\n")
    natural = max((fm.horizontalAdvance(line) for line in lines), default=0.0)
    flags = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextExpandTabs)
    r = fm.boundingRect(QRectF(0.0, 0.0, width, 10000.0), flags, text or "")
    height = max(fm.height(), float(math.ceil(r.height())))
    return natural, height


def build_layout(item: DrawItem, sw: float, sh: float) -> ItemLayout:
    v = item.verb
    pad = 4.0
    pill = None
    if item.text and v in ("box", "highlight", "circle", "ellipse", "arrow", "underline", "step"):
        pw, ph, _ = pill_metrics(item.text, item.icon)

    if v in SHAPE_VERBS:
        r = item.rect.normalized() if item.rect is not None else QRectF()
        if item.text:
            if r.right() + 10.0 + pw <= sw - 8.0:
                x, y = r.right() + 10.0, r.center().y() - ph / 2.0
            else:
                x, y = r.center().x() - pw / 2.0, r.bottom() + 8.0
                if y + ph > sh - 8.0:
                    y = r.top() - 8.0 - ph
            x = clamp(x, 8.0, max(8.0, sw - pw - 8.0))
            y = clamp(y, 8.0, max(8.0, sh - ph - 8.0))
            pill = QRectF(x, y, pw, ph)
        grow = max(item.width / 2.0 + 6.0, 9.0) if v != "highlight" else max(item.width / 2.0 + 7.0, 10.0)
        hit = r.adjusted(-grow, -grow, grow, grow)
        visual = QRectF(r)
        if pill is not None:
            hit = hit.united(pill.adjusted(-3.0, -3.0, 3.0, 3.0))
            visual = visual.united(pill)
        return ItemLayout(hit_rect=hit, visual_rect=visual, pill_rect=pill)

    if v in ("line", "arrow"):
        a, b = item.a, item.b
        pts = [a, b]
        ctrl = arrow_control(a, b, item.straight) if v == "arrow" else None
        if ctrl is not None:
            pts.append(ctrl)
        xs = [q.x() for q in pts if q is not None]
        ys = [q.y() for q in pts if q is not None]
        base = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        grow = max(item.width / 2.0 + 9.0, 12.0) + (item.width * 0.8 if v == "arrow" else 0.0)
        hit = base.adjusted(-grow, -grow, grow, grow)
        visual = QRectF(base)
        if item.text:
            if a.y() <= b.y():
                x, y = a.x() - pw / 2.0, a.y() - 8.0 - ph
                if y < 8.0:
                    y = a.y() + 8.0
            else:
                x, y = a.x() - pw / 2.0, a.y() + 8.0
                if y + ph > sh - 8.0:
                    y = a.y() - 8.0 - ph
            x = clamp(x, 8.0, max(8.0, sw - pw - 8.0))
            y = clamp(y, 8.0, max(8.0, sh - ph - 8.0))
            pill = QRectF(x, y, pw, ph)
            hit = hit.united(pill.adjusted(-3.0, -3.0, 3.0, 3.0))
            visual = visual.united(pill)
        return ItemLayout(hit_rect=hit, visual_rect=visual, pill_rect=pill)

    if v == "underline":
        a, b = item.a, item.b
        if a is None or b is None:
            return ItemLayout(hit_rect=QRectF())
        base = QRectF(min(a.x(), b.x()), min(a.y(), b.y()), abs(b.x() - a.x()), abs(b.y() - a.y()))
        grow = max(item.width / 2.0 + 9.0, 12.0)
        hit = base.adjusted(-grow, -grow, grow, grow)
        visual = QRectF(base)
        if item.text:
            if pill is None:
                pw, ph, _ = pill_metrics(item.text, item.icon)
            x = base.center().x() - pw / 2.0
            y = base.bottom() + 8.0
            if y + ph > sh - 8.0:
                y = base.top() - 8.0 - ph
            x = clamp(x, 8.0, max(8.0, sw - pw - 8.0))
            y = clamp(y, 8.0, max(8.0, sh - ph - 8.0))
            pill = QRectF(x, y, pw, ph)
            hit = hit.united(pill.adjusted(-3.0, -3.0, 3.0, 3.0))
            visual = visual.united(pill)
        return ItemLayout(hit_rect=hit, visual_rect=visual, pill_rect=pill)

    if v in INK_VERBS:
        pts = item.pts or []
        if not pts:
            return ItemLayout(hit_rect=QRectF())
        xs = [q.x() for q in pts]
        ys = [q.y() for q in pts]
        base = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        grow = max(item.width / 2.0 + (8.0 if v != "marker" else 6.0), 10.0)
        return ItemLayout(hit_rect=base.adjusted(-grow, -grow, grow, grow), visual_rect=QRectF(base))

    if v == "step":
        p = item.anchor or QPointF()
        badge = QRectF(p.x() - BADGE_D / 2.0, p.y() - BADGE_D / 2.0, BADGE_D, BADGE_D)
        if item.text:
            if p.x() - BADGE_D / 2.0 - 6.0 - pw >= 8.0:
                x = p.x() - BADGE_D / 2.0 - 6.0 - pw
            else:
                x = p.x() + BADGE_D / 2.0 + 6.0
            x = clamp(x, 8.0, max(8.0, sw - pw - 8.0))
            y = clamp(p.y() - ph / 2.0, 8.0, max(8.0, sh - ph - 8.0))
            pill = QRectF(x, y, pw, ph)
        hit = badge.adjusted(-5.0, -5.0, 5.0, 5.0)
        visual = QRectF(badge)
        if pill is not None:
            hit = hit.united(pill.adjusted(-3.0, -3.0, 3.0, 3.0))
            visual = visual.united(pill)
        return ItemLayout(hit_rect=hit, visual_rect=visual, pill_rect=pill)

    if v == "label":
        p = item.anchor or QPointF()
        pw, ph, _ = pill_metrics(item.text, item.icon)
        x = clamp(p.x() - pw / 2.0, 6.0, max(6.0, sw - pw - 6.0))
        y = clamp(p.y(), 6.0, max(6.0, sh - ph - 6.0))
        pill = QRectF(x, y, pw, ph)
        return ItemLayout(hit_rect=pill.adjusted(-4.0, -4.0, 4.0, 4.0), visual_rect=QRectF(pill), pill_rect=pill)

    if v == "text":
        fm = QFontMetricsF(ui_font(14, QFont.Weight.DemiBold))
        tw = max(1.0, fm.horizontalAdvance(item.text))
        th = fm.height()
        p = item.anchor or QPointF()
        tx = clamp(p.x(), 6.0, max(6.0, sw - tw - 6.0))
        ty = clamp(p.y(), th / 2.0 + 6.0, max(th / 2.0 + 6.0, sh - th / 2.0 - 6.0))
        pos = QPointF(tx, ty)
        hit = QRectF(tx - 4.0, ty - th / 2.0 - 4.0, tw + 8.0, th + 8.0)
        return ItemLayout(hit_rect=hit, visual_rect=QRectF(tx, ty - th / 2.0, tw, th), text_pos=pos)

    if v == "card":
        text = item.text or ""
        pad_l, pad_r = 16.0, 14.0
        header_h = 16.0
        top_pad, gap, bottom_pad = 10.0, 6.0, 12.0
        natural, _ = _card_body_text(text, 1000.0)
        cw = clamp(math.ceil(natural) + pad_l + pad_r, CARD_MIN_W, CARD_MAX_W)
        if sw - 28.0 < cw:
            cw = max(110.0, sw - 28.0)
        content_w = max(40.0, cw - pad_l - pad_r)
        _, body_h = _card_body_text(text, content_w)
        ch = top_pad + header_h + gap + body_h + bottom_pad
        rect = _place_card(cw, ch, item, sw, sh)
        body = QRectF(rect.left() + pad_l, rect.top() + top_pad + header_h + gap, content_w, body_h)
        return ItemLayout(hit_rect=rect.adjusted(-4.0, -4.0, 4.0, 4.0), visual_rect=QRectF(rect),
                          card_rect=rect, body_rect=body, header_h=header_h)

    if v == "answer":
        cw = min(ANSWER_W, max(200.0, sw - 28.0))
        pad_l, pad_r, top_pad, bottom_pad = 18.0, 18.0, 12.0, 16.0
        header_h = 20.0
        gap = 8.0
        content_w = max(80.0, cw - pad_l - pad_r)
        doc = build_answer_document(item.text or "", item.color, content_w)
        doc_h = float(doc.size().height())
        max_h = max(120.0, sh - 28.0)
        view_h = min(doc_h, max(60.0, max_h - top_pad - header_h - gap - bottom_pad))
        ch = top_pad + header_h + gap + view_h + bottom_pad
        rect = _place_card(cw, ch, item, sw, sh)
        body = QRectF(rect.left() + pad_l, rect.top() + top_pad + header_h + gap, content_w, view_h)
        return ItemLayout(hit_rect=rect.adjusted(-4.0, -4.0, 4.0, 4.0), visual_rect=QRectF(rect),
                          card_rect=rect, body_rect=body, header_h=header_h, doc=doc, view_h=view_h,
                          content_w=content_w)

    return ItemLayout(hit_rect=QRectF())


def item_layout(item: DrawItem, sw: float, sh: float) -> ItemLayout:
    key = (int(round(sw)), int(round(sh)))
    if item._layout is not None and item._layout_key == key:
        return item._layout
    lay = build_layout(item, float(key[0]), float(key[1]))
    item._layout_key = key
    item._layout = lay
    return lay


# ---- painting one item ----
def paint_item(p: QPainter, item: DrawItem, now: float, sw: float, sh: float) -> None:
    alpha = item.opacity(now)
    if alpha <= 0.001 or item.gone(now):
        return
    lay = item_layout(item, sw, sh)
    k = item.progress(now)
    color = item.color
    v = item.verb

    p.save()
    p.setOpacity(alpha)
    if v in ("box", "highlight"):
        full = item.path()
        fill_k = clamp((k - 0.5) / 0.5, 0.0, 1.0)
        if fill_k > 0.0 and not full.isEmpty():
            base_fill = 0.22 if v == "highlight" else 0.075
            p.fillPath(full, color_with_alpha(color, base_fill * fill_k))
        drawn = full if k >= 0.999 else trim_path(full, k)
        _paint_stroke(p, drawn, color, item.width)
        _draw_shape_label(p, item, lay, k)

    elif v in ("circle", "ellipse"):
        full = item.path()
        fill_k = clamp((k - 0.5) / 0.5, 0.0, 1.0)
        if fill_k > 0.0 and not full.isEmpty():
            p.fillPath(full, color_with_alpha(color, 0.06 * fill_k))
        drawn = full if k >= 0.999 else trim_path(full, k)
        _paint_stroke(p, drawn, color, item.width)
        _draw_shape_label(p, item, lay, k)

    elif v == "line":
        full = item.path()
        drawn = full if k >= 0.999 else trim_path(full, k)
        _paint_stroke(p, drawn, color, item.width)
        _draw_shape_label(p, item, lay, k)

    elif v == "underline":
        full = item.path()
        if full.isEmpty():
            p.restore()
            return
        drawn = full if k >= 0.999 else trim_path(full, k)
        _paint_stroke(p, drawn, color, item.width)
        _draw_shape_label(p, item, lay, k)

    elif v == "arrow":
        full = item.path()
        drawn = full if k >= 0.999 else trim_path(full, k)
        _paint_stroke(p, drawn, color, item.width)
        if k > 0.8 and item.a is not None and item.b is not None:
            base = p.opacity()
            head_a = clamp((k - 0.8) / 0.2, 0.0, 1.0)
            ctrl = arrow_control(item.a, item.b, item.straight)
            ref = ctrl if ctrl is not None else item.a
            angle = math.atan2(item.b.y() - ref.y(), item.b.x() - ref.x())
            p.save()
            p.setOpacity(base * head_a)
            _paint_arrow_head(p, item.b, angle, item.width, color)
            p.restore()
        _draw_shape_label(p, item, lay, k)

    elif v in INK_VERBS:
        full = item.path()
        if full.isEmpty():
            p.restore()
            return
        drawn = full if k >= 0.999 else trim_path(full, k)
        if v == "marker":
            _paint_marker(p, drawn, color, item.width)
        else:
            _paint_stroke(p, drawn, color, item.width)

    elif v == "step":
        _paint_step(p, item, lay, k, color)

    elif v == "label":
        if lay.pill_rect is not None:
            c = lay.pill_rect.center()
            s = 0.92 + 0.08 * ease_out_cubic(k)
            p.save()
            p.translate(c)
            p.scale(s, s)
            p.translate(-c)
            _draw_pill(p, lay.pill_rect, item.text, item.icon, color)
            p.restore()

    elif v == "text":
        if lay.text_pos is not None:
            _paint_text(p, item, lay, k)

    elif v == "card":
        _paint_card(p, item, lay, k)

    elif v == "answer":
        _paint_answer(p, item, lay, k, sw, sh)

    p.restore()


def _paint_step(p: QPainter, item: DrawItem, lay: ItemLayout, k: float, color: QColor) -> None:
    if item.anchor is None:
        return
    cx, cy = item.anchor.x(), item.anchor.y()
    if k < 0.7:
        s = 0.6 + 0.48 * (k / 0.7)
    else:
        s = 1.08 - 0.08 * ((k - 0.7) / 0.3)
    d = BADGE_D * s
    r = d / 2.0

    # soft coloured halo
    glow = QRadialGradient(cx, cy, d * 1.45)
    glow.setColorAt(0.0, color_with_alpha(color, 0.34))
    glow.setColorAt(0.55, color_with_alpha(color, 0.16))
    glow.setColorAt(1.0, color_with_alpha(color, 0.0))
    p.save()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(glow))
    p.drawEllipse(QPointF(cx, cy), d * 1.45, d * 1.45)
    # drop shadow
    for grow, a in ((4.0, 26), (2.0, 42), (0.0, 56)):
        p.setBrush(QColor(0, 0, 0, a))
        p.drawEllipse(QPointF(cx, cy + 2.0), r + grow, r + grow)
    # dark rim, gradient disc, white ring
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(QColor(0, 0, 0, 80), 2.2))
    p.drawEllipse(QPointF(cx, cy), r + 0.4, r + 0.4)
    disc = QLinearGradient(0.0, cy - r, 0.0, cy + r)
    top = QColor(color)
    top = top.lighter(116)
    top.setAlpha(color.alpha())
    bot = QColor(color)
    bot = bot.darker(112)
    bot.setAlpha(color.alpha())
    disc.setColorAt(0.0, top)
    disc.setColorAt(0.55, color)
    disc.setColorAt(1.0, bot)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(disc))
    p.drawEllipse(QPointF(cx, cy), r, r)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(QColor(255, 255, 255, 235), max(1.4, 2.0 * s)))
    p.drawEllipse(QPointF(cx, cy), max(1.0, r - 1.0), max(1.0, r - 1.0))
    # number
    num = str(item.badge_n)
    font = ui_font(11, QFont.Weight.Bold)
    fm = QFontMetricsF(font)
    nx = cx - fm.horizontalAdvance(num) / 2.0
    ny = cy + (fm.ascent() - fm.descent()) / 2.0
    p.setFont(font)
    p.setPen(QColor(0, 0, 0, 120))
    p.drawText(QPointF(nx, ny + 0.8), num)
    p.setPen(QColor(255, 255, 255, 250))
    p.drawText(QPointF(nx, ny), num)
    p.restore()

    # label beside the badge
    if lay.pill_rect is not None and item.text:
        sub = clamp((k - 0.5) / 0.5, 0.0, 1.0)
        if sub > 0.004:
            base = p.opacity()
            p.save()
            p.setOpacity(base * sub)
            c = lay.pill_rect.center()
            ps = 0.93 + 0.07 * ease_out_cubic(sub)
            p.translate(c)
            p.scale(ps, ps)
            p.translate(-c)
            _draw_pill(p, lay.pill_rect, item.text, item.icon, color)
            p.restore()


def _paint_text(p: QPainter, item: DrawItem, lay: ItemLayout, k: float) -> None:
    pos = lay.text_pos
    if pos is None:
        return
    font = ui_font(14, QFont.Weight.DemiBold)
    fm = QFontMetricsF(font)
    baseline = pos.y() + (fm.ascent() - fm.descent()) / 2.0 + (1.0 - ease_out_cubic(k)) * 3.0
    path = QPainterPath()
    path.addText(QPointF(pos.x(), baseline), font, item.text)
    p.save()
    # soft shadow, then a dark halo, then the ink
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 110))
    p.translate(0.0, 2.0)
    p.drawPath(path)
    p.translate(0.0, -2.0)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(QColor(5, 6, 19, 105), 9.0))
    p.drawPath(path)
    p.setPen(_pen(QColor(7, 8, 14, 225), 4.6))
    p.drawPath(path)
    fill = QColor(item.color)
    if luminance(fill) < 0.36:
        fill = fill.lighter(122)
    fill.setAlpha(item.color.alpha())
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(fill))
    p.drawPath(path)
    p.restore()


def _paint_card(p: QPainter, item: DrawItem, lay: ItemLayout, k: float) -> None:
    rect = lay.card_rect
    body = lay.body_rect
    if rect is None or body is None:
        return
    color = item.color
    radius = 14.0
    scale = 0.97 + 0.03 * ease_out_cubic(k)
    if scale < 0.999:
        p.save()
        p.translate(rect.left(), rect.top())
        p.scale(scale, scale)
        p.translate(-rect.left(), -rect.top())
    _soft_shadow_round(p, rect, radius, spread=16.0, dy=6.0, strength=0.5)
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    p.fillPath(path, QColor("#fbfaf8"))
    p.save()
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(QColor(27, 28, 32, 26), 1.0))
    p.drawPath(path)
    p.restore()

    # accent bar on the left edge
    bar = QRectF(rect.left() + 8.0, rect.top() + 11.0, 3.0, max(4.0, rect.height() - 22.0))
    bar_path = QPainterPath()
    bar_path.addRoundedRect(bar, 1.5, 1.5)
    p.fillPath(bar_path, QBrush(readable_tint(color, 0.15)))

    # header: tinted icon square + "AirDrive"
    hx, hy = rect.left() + 20.0, rect.top() + 10.0 + lay.header_h / 2.0
    chip = QRectF(hx - 7.0, hy - 7.0, 14.0, 14.0)
    chip_path = QPainterPath()
    chip_path.addRoundedRect(chip, 4.0, 4.0)
    p.fillPath(chip_path, QBrush(color_with_alpha(color, 0.20)))
    p.save()
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(color_with_alpha(color, 0.62), 1.0))
    p.drawPath(chip_path)
    p.restore()
    if item.icon:
        paint_icon(p, item.icon, chip.center(), 9.0, readable_tint(color, 0.1))
    else:
        paint_icon(p, "note", chip.center(), 9.0, readable_tint(color, 0.1))
    hfont = ui_font(9, QFont.Weight.DemiBold)
    p.setFont(hfont)
    fm_h = QFontMetricsF(hfont)
    hbase = hy + (fm_h.ascent() - fm_h.descent()) / 2.0
    p.setPen(QColor("#6c6e76"))
    p.drawText(QPointF(hx + 14.0, hbase), "AirDrive")

    # body
    p.setFont(ui_font(10))
    p.setPen(QColor("#1b1c20"))
    flags = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextExpandTabs)
    p.drawText(body, flags, item.text or "")
    if scale < 0.999:
        p.restore()


def _paint_answer(p: QPainter, item: DrawItem, lay: ItemLayout, k: float, sw: float, sh: float) -> None:
    rect = lay.card_rect
    body = lay.body_rect
    doc = lay.doc
    if rect is None or body is None or doc is None:
        return
    color = item.color
    radius = 16.0
    scale = 0.975 + 0.025 * ease_out_cubic(k)
    if scale < 0.999:
        p.save()
        p.translate(rect.left(), rect.top())
        p.scale(scale, scale)
        p.translate(-rect.left(), -rect.top())
    _soft_shadow_round(p, rect, radius, spread=22.0, dy=8.0, strength=0.52)
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    p.fillPath(path, QColor("#fffdfa"))
    p.save()
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(QColor(27, 28, 32, 28), 1.1))
    p.drawPath(path)
    p.restore()

    # header
    hx, hy = rect.left() + 18.0, rect.top() + 12.0 + 10.0
    chip = QRectF(hx, hy - 8.0, 16.0, 16.0)
    chip_path = QPainterPath()
    chip_path.addRoundedRect(chip, 5.0, 5.0)
    p.fillPath(chip_path, QBrush(color_with_alpha(color, 0.16)))
    p.save()
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(color_with_alpha(color, 0.46), 1.1))
    p.drawPath(chip_path)
    p.restore()
    paint_icon(p, item.icon or "sparkle", chip.center(), 10.0, readable_tint(color, 0.1))
    hfont = ui_font(9, QFont.Weight.DemiBold)
    p.setFont(hfont)
    fm_h = QFontMetricsF(hfont)
    hbase = hy + (fm_h.ascent() - fm_h.descent()) / 2.0
    tx = hx + 16.0 + 8.0
    p.setPen(QColor("#4e5058"))
    p.drawText(QPointF(tx, hbase), "AirDrive")
    tx += fm_h.horizontalAdvance("AirDrive") + 8.0
    p.setPen(QColor("#a4a6ad"))
    p.drawText(QPointF(tx, hbase), "·")
    tx += fm_h.horizontalAdvance("·") + 8.0
    p.setPen(QColor("#787a82"))
    p.drawText(QPointF(tx, hbase), "Answer")
    # separator
    sep_y = rect.top() + 38.0
    p.setPen(_pen(QColor(27, 28, 32, 20), 1.0, cap=Qt.PenCapStyle.FlatCap))
    p.drawLine(QPointF(rect.left() + 16.0, sep_y), QPointF(rect.right() - 16.0, sep_y))

    # markdown body
    p.save()
    p.setClipRect(body)
    p.translate(body.left(), body.top())
    doc.drawContents(p, QRectF(0.0, 0.0, body.width(), body.height()))
    p.restore()
    # fade when the document is taller than the card
    doc_h = float(doc.size().height())
    if doc_h > lay.view_h + 0.5:
        fade_h = min(28.0, lay.view_h * 0.4)
        fg = QLinearGradient(0.0, body.bottom() - fade_h, 0.0, body.bottom())
        bottom = QColor("#fffdfa")
        fg.setColorAt(0.0, QColor(bottom.red(), bottom.green(), bottom.blue(), 0))
        fg.setColorAt(1.0, bottom)
        p.fillRect(QRectF(body.left(), body.bottom() - fade_h, body.width(), fade_h), QBrush(fg))
    if scale < 0.999:
        p.restore()


# ---- pointer target ----
def paint_pointer(p: QPainter, now: float, state: dict, sw: float, sh: float) -> None:
    start = state.get("start", 0.0)
    dur = state.get("dur", POINTER_DURATION)
    t = now - start
    if t < 0.0 or t >= dur:
        return
    k = clamp(t / dur, 0.0, 1.0)
    x, y = state["x"], state["y"]
    accent = QColor(theme.DRAW_DEFAULT)
    white = QColor("#ffffff")
    appear = ease_out_cubic(clamp(t / 0.08, 0.0, 1.0))
    env = appear * (1.0 - k ** 2.4)
    if env <= 0.004:
        return

    p.save()
    p.setOpacity(p.opacity() * env)
    # soft radial glow
    glow_r = 24.0
    glow = QRadialGradient(x, y, glow_r)
    glow.setColorAt(0.0, color_with_alpha(accent, 0.34))
    glow.setColorAt(0.45, color_with_alpha(accent, 0.13))
    glow.setColorAt(1.0, color_with_alpha(accent, 0.0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(glow))
    p.drawEllipse(QPointF(x, y), glow_r, glow_r)

    # expanding pulse ring
    pulse_r = 6.5 + 9.5 * ease_out_cubic(k)
    pulse_a = clamp((1.0 - k) * 0.95, 0.0, 1.0)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(color_with_alpha(accent, pulse_a * 0.26), 4.4))
    p.drawEllipse(QPointF(x, y), pulse_r, pulse_r)
    p.setPen(_pen(color_with_alpha(accent, pulse_a), 1.9))
    p.drawEllipse(QPointF(x, y), pulse_r, pulse_r)

    # four reticle arcs (steady target brackets)
    ret_r = 9.8 + 1.2 * ease_out_cubic(k)
    ret_a = appear * clamp(1.0 - (k - 0.55) / 0.45, 0.0, 1.0)
    if ret_a > 0.01:
        p.setPen(_pen(color_with_alpha(QColor("#1b1c20"), ret_a * 0.82), 1.6, cap=Qt.PenCapStyle.RoundCap))
        arc_rect = QRectF(x - ret_r, y - ret_r, 2.0 * ret_r, 2.0 * ret_r)
        for center in (45.0, 135.0, 225.0, 315.0):
            p.drawArc(arc_rect, int((center - 19.0) * 16), int(38.0 * 16))

    # core dot with dark rim and accent ring
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 64))
    p.drawEllipse(QPointF(x, y + 0.4), 5.4, 5.4)
    p.setBrush(QBrush(color_with_alpha(accent, 0.24)))
    p.drawEllipse(QPointF(x, y), 7.4, 7.4)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(accent, 1.9))
    p.drawEllipse(QPointF(x, y), 4.6, 4.6)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(white))
    p.drawEllipse(QPointF(x, y), 2.7, 2.7)
    p.restore()

    label = state.get("label")
    if label:
        pw, ph, _ = pill_metrics(label, None)
        lx = clamp(x - pw / 2.0, 8.0, max(8.0, sw - pw - 8.0))
        ly = y + 22.0
        if ly + ph > sh - 8.0:
            ly = y - 22.0 - ph
        p.save()
        p.setOpacity(p.opacity() * env)
        _draw_pill(p, QRectF(lx, ly, pw, ph), label, None, accent)
        p.restore()


# ---- say bubble ----
def _speech_path(rect: QRectF, radius: float, tail_cx: float, tail_w: float = 20.0,
                 tail_h: float = 10.0, tail_side: str = "top") -> QPainterPath:
    r = min(radius, rect.height() / 2.0, rect.width() / 2.0)
    x, y, w, h = rect.left(), rect.top(), rect.width(), rect.height()
    tl = clamp(tail_cx - tail_w / 2.0, x + r + 2.0, x + w - r - 2.0 - tail_w)
    tr = tl + tail_w
    path = QPainterPath()
    if tail_side == "bottom":
        path.moveTo(x + r, y)
        path.lineTo(x + w - r, y)
        path.arcTo(QRectF(x + w - 2 * r, y, 2 * r, 2 * r), 90.0, -90.0)
        path.lineTo(x + w, y + h - r)
        path.arcTo(QRectF(x + w - 2 * r, y + h - 2 * r, 2 * r, 2 * r), 0.0, -90.0)
        path.lineTo(tr, y + h)
        path.lineTo(tail_cx, y + h + tail_h)
        path.lineTo(tl, y + h)
        path.lineTo(x + r, y + h)
        path.arcTo(QRectF(x, y + h - 2 * r, 2 * r, 2 * r), 270.0, -90.0)
        path.lineTo(x, y + r)
        path.arcTo(QRectF(x, y, 2 * r, 2 * r), 180.0, -90.0)
        path.closeSubpath()
        return path
    path.moveTo(x + r, y)
    path.lineTo(tl, y)
    path.lineTo(tail_cx, y - tail_h)
    path.lineTo(tr, y)
    path.lineTo(x + w - r, y)
    path.arcTo(QRectF(x + w - 2 * r, y, 2 * r, 2 * r), 90.0, -90.0)
    path.lineTo(x + w, y + h - r)
    path.arcTo(QRectF(x + w - 2 * r, y + h - 2 * r, 2 * r, 2 * r), 0.0, -90.0)
    path.lineTo(x + r, y + h)
    path.arcTo(QRectF(x, y + h - 2 * r, 2 * r, 2 * r), 270.0, -90.0)
    path.lineTo(x, y + r)
    path.arcTo(QRectF(x, y, 2 * r, 2 * r), 180.0, -90.0)
    path.closeSubpath()
    return path


def say_geometry(
    text: str,
    sw: float,
    sh: float,
    anchor_rect: QRectF | None = None,
) -> tuple[QRectF, QRectF, float, bool]:
    """(bubble body rect, text rect, tail tip y, tail points down).

    ``anchor_rect`` is the occupied screen rectangle above the bubble (the orb,
    plus a live caption pill under it while one is visible). The bubble is
    centered beneath it and flips above it with a downward tail when there is
    no room below. Without an anchor, ``SAY_TOP`` already clears the default
    top-center orb.
    """
    font = ui_font(11, QFont.Weight.Medium)
    fm = QFontMetricsF(font)
    pad_l, bar_w, gap, pad_r, pad_y = 16.0, 14.0, 11.0, 18.0, 11.0
    icon_span = bar_w + gap
    max_text_w = 500.0 - pad_l - icon_span - pad_r
    natural = max((fm.horizontalAdvance(line) for line in (text or "").split("\n")), default=0.0)
    tw = clamp(math.ceil(natural), 10.0, max_text_w)
    flags = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextExpandTabs)
    br = fm.boundingRect(QRectF(0.0, 0.0, tw + 1.0, 1000.0), flags, text or "")
    th = max(fm.height(), float(math.ceil(br.height())))
    bubble_w = pad_l + icon_span + tw + pad_r
    bubble_h = max(42.0, th + 2.0 * pad_y)
    center_x = anchor_rect.center().x() if anchor_rect is not None else sw / 2.0
    x = clamp(center_x - bubble_w / 2.0, 12.0, max(12.0, sw - bubble_w - 12.0))
    tail_down = False
    if anchor_rect is not None:
        below = anchor_rect.bottom() + SAY_GAP + SAY_TAIL_H
        above = anchor_rect.top() - SAY_GAP - SAY_TAIL_H - bubble_h
        if below + bubble_h <= sh - 12.0:
            body_top = max(12.0, below)
        elif above >= 12.0:
            body_top = above
            tail_down = True
        else:
            body_top = clamp(SAY_TOP, 12.0, max(12.0, sh - bubble_h - 12.0))
    else:
        body_top = min(SAY_TOP, max(12.0, sh - bubble_h - 12.0))
    body = QRectF(x, body_top, bubble_w, bubble_h)
    text_rect = QRectF(x + pad_l + icon_span, body_top + pad_y, tw, th)
    tip_y = body.bottom() + SAY_TAIL_H if tail_down else body.top() - SAY_TAIL_H
    return body, text_rect, tip_y, tail_down


def paint_say(
    p: QPainter,
    now: float,
    state: dict,
    sw: float,
    sh: float,
    anchor_rect: QRectF | None = None,
) -> None:
    text = state.get("text") or ""
    if not text:
        return
    start = state.get("start", 0.0)
    t = now - start
    total = SAY_HOLD + SAY_FADE_OUT
    if t < 0.0 or t > total:
        return
    fin = ease_out_cubic(clamp(t / SAY_FADE_IN, 0.0, 1.0))
    fout = clamp((total - t) / SAY_FADE_OUT, 0.0, 1.0)
    alpha = clamp(t / SAY_FADE_IN, 0.0, 1.0) * fout
    if alpha <= 0.004:
        return
    body, text_rect, tip_y, tail_down = say_geometry(text, sw, sh, anchor_rect=anchor_rect)
    body.translate(0.0, (1.0 - fin) * 6.0)
    text_rect.translate(0.0, (1.0 - fin) * 6.0)
    if anchor_rect is not None:
        tail_cx = clamp(
            anchor_rect.center().x(),
            body.left() + 24.0,
            max(body.left() + 24.0, body.right() - 24.0),
        )
    else:
        tail_cx = body.center().x()
    path = _speech_path(
        body,
        18.0,
        tail_cx,
        20.0,
        SAY_TAIL_H,
        "bottom" if tail_down else "top",
    )
    accent = QColor(theme.DRAW_DEFAULT)

    p.save()
    p.setOpacity(p.opacity() * alpha)
    # soft shadow
    for i in range(6):
        tt = i / 5.0
        grow = 10.0 * (1.0 - tt) ** 1.25
        a = int(255 * (0.018 + 0.028 * tt))
        p.save()
        p.translate(0.0, 3.5 + grow * 0.2)
        p.fillPath(path, QColor(0, 0, 0, a))
        if grow > 0.4:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(_pen(QColor(0, 0, 0, a), grow * 2.0))
            p.drawPath(path)
        p.restore()
    # porcelain bubble fill + hairline border
    p.fillPath(path, QColor("#fffdfa"))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(_pen(QColor(27, 28, 32, 28), 1.1))
    p.drawPath(path)

    # little speaking-bars glyph
    cy = body.center().y()
    bx, by = body.left() + 16.0, cy
    for i, hgt in enumerate((7.0, 14.0, 9.5)):
        p.setPen(_pen(accent, 3.0))
        cx = bx + 1.5 + i * 5.5
        p.drawLine(QPointF(cx, by - hgt / 2.0), QPointF(cx, by + hgt / 2.0))
    # text
    font = ui_font(11, QFont.Weight.Medium)
    p.setFont(font)
    flags = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextExpandTabs)
    p.setPen(QColor("#1b1c20"))
    p.drawText(text_rect, flags, text)
    p.restore()


# ---- hover close button ----
def close_button_top_left(bounds: QRectF, sw: float, sh: float) -> QPointF:
    """Top-left of the 24x24 close badge at the drawing's upper-left corner."""
    bx = bounds.left() - CLOSE_SIZE / 2.0
    by = bounds.top() - CLOSE_SIZE / 2.0
    bx = clamp(bx, 2.0, max(2.0, sw - CLOSE_SIZE - 2.0))
    by = clamp(by, 2.0, max(2.0, sh - CLOSE_SIZE - 2.0))
    return QPointF(round(bx), round(by))


def paint_close_button(p: QPainter, rect: QRectF, hover: bool = False) -> None:
    """A small circular glass close badge with a crisp x."""
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    cx, cy = rect.center().x(), rect.center().y()
    r = min(rect.width(), rect.height()) / 2.0 - 1.0
    # shadow
    for grow, a in ((2.2, 10), (1.1, 16), (0.0, 24)):
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(58, 38, 26, a))
        p.drawEllipse(QPointF(cx, cy + 0.9), r + grow, r + grow)
    # disc
    if hover:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#ff6a3d"))
    else:
        p.setPen(_pen(QColor(27, 28, 32, 26), 1.0))
        p.setBrush(QColor("#fffdfa"))
    p.drawEllipse(QPointF(cx, cy), r, r)
    # x glyph
    d = r * 0.36
    pen = _pen(QColor("#ffffff") if hover else QColor("#1b1c20"), 1.9)
    p.setPen(pen)
    p.drawLine(QPointF(cx - d, cy - d), QPointF(cx + d, cy + d))
    p.drawLine(QPointF(cx + d, cy - d), QPointF(cx - d, cy + d))
    p.restore()


# ---- AirDrive virtual mouse cursor ----
def agent_cursor_pos(state: dict, now: float) -> tuple[float, float]:
    """Glide position of the AirDrive cursor at time `now` (ease-out)."""
    fx, fy = state.get("fx", 0.0), state.get("fy", 0.0)
    tx, ty = state.get("tx", fx), state.get("ty", fy)
    start = state.get("start", 0.0)
    glide = max(0.03, float(state.get("glide", 0.17)))
    k = ease_out_cubic(clamp((now - start) / glide, 0.0, 1.0))
    return fx + (tx - fx) * k, fy + (ty - fy) * k


def paint_numbers(p: QPainter, points: list[dict], sw: float, sh: float) -> None:
    """Numbered-control badges shown by 'show numbers' (overlay screen coords)."""
    if not points:
        return
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    font = ui_font(9, QFont.Weight.Bold)
    p.setFont(font)
    for pt in points:
        try:
            x = clamp(float(pt.get("x", 0.0)), 18.0, max(18.0, sw - 18.0))
            y = clamp(float(pt.get("y", 0.0)), 18.0, max(18.0, sh - 18.0))
            number = int(pt.get("number", 0))
        except (TypeError, ValueError):
            continue
        if number <= 0:
            continue
        r = 14.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(58, 38, 26, 26))
        p.drawEllipse(QPointF(x, y + 1.6), r + 1.8, r + 1.8)
        p.setPen(_pen(QColor("#fffdfa"), 2.0))
        p.setBrush(QColor("#ff6a3d"))
        p.drawEllipse(QPointF(x, y), r - 0.8, r - 0.8)
        p.setPen(QColor("#ffffff"))
        p.drawText(QRectF(x - r, y - r, 2.0 * r, 2.0 * r),
                   int(Qt.AlignmentFlag.AlignCenter), str(number))
    p.restore()


def paint_agent_cursor(p: QPainter, now: float, state: dict, sw: float, sh: float) -> None:
    """AirDrive's cursor: the coral teardrop mark (pointed top-left, round bulb
    lower-right, peach oval highlight) with a coral AirDrive tag.

    The tip sits on the exact target pixel. A soft warm halo, short motion
    trail, and click ripple rings show it working; no OS-style white arrow.
    Painted on the capture-excluded overlay, so AirDrive's planner never sees
    it.
    """
    born = float(state.get("born", now))
    until = float(state.get("until", now))
    alpha = min(clamp((now - born) / 0.14, 0.0, 1.0), clamp((until - now) / 0.30, 0.0, 1.0))
    if alpha <= 0.01:
        return
    x, y = agent_cursor_pos(state, now)
    x = clamp(x, 0.0, sw)
    y = clamp(y, 0.0, sh)
    coral = QColor("#ff6a45")
    coral_hi = QColor("#ff8a63")
    coral_deep = QColor("#f25436")
    peach = QColor("#ffc3a6")
    start = float(state.get("start", now))
    fx, fy = float(state.get("fx", x)), float(state.get("fy", y))

    p.save()
    p.setOpacity(p.opacity() * alpha)

    # short coral motion trail while gliding
    dxm, dym = x - fx, y - fy
    dist = math.hypot(dxm, dym)
    if dist > 4.0 and (now - start) < 0.75:
        fade = clamp(1.0 - (now - start) / 0.65, 0.0, 1.0)
        ux, uy = dxm / dist, dym / dist
        p.setPen(Qt.PenStyle.NoPen)
        for i, rad in ((1, 5.0), (2, 3.8), (3, 2.6), (4, 1.6)):
            px = x + 11.0 - ux * i * 7.0
            py = y + 12.0 - uy * i * 7.0
            p.setBrush(color_with_alpha(coral, fade * (0.28 - 0.055 * i)))
            p.drawEllipse(QPointF(px, py), rad, rad)

    # warm breathing halo (not a ring: keeps the mark clean like the logo)
    pulse = 0.30 + 0.05 * math.sin(now * 3.2)
    halo = QRadialGradient(x + 12.5, y + 13.5, 35.0)
    halo.setColorAt(0.0, color_with_alpha(coral, pulse))
    halo.setColorAt(0.55, color_with_alpha(coral, pulse * 0.34))
    halo.setColorAt(1.0, color_with_alpha(coral, 0.0))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(halo))
    p.drawEllipse(QPointF(x + 12.5, y + 13.5), 35.0, 35.0)

    # click/action ripple rings at the tip (coral)
    dt = now - float(state.get("click_at", -10.0))
    if 0.0 <= dt < 0.6:
        for delay, width in ((0.0, 2.2), (0.12, 1.5)):
            if dt < delay:
                continue
            kk = clamp((dt - delay) / (0.6 - delay), 0.0, 1.0)
            ring_r = 6.0 + 24.0 * ease_out_cubic(kk)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(_pen(color_with_alpha(coral, (1.0 - kk) * 0.72), width))
            p.drawEllipse(QPointF(x, y), ring_r, ring_r)

    # the AirDrive mark: coral teardrop, tip at (x, y), round bulb lower-right
    path = QPainterPath()
    path.moveTo(x, y)
    path.cubicTo(x + 1.8, y + 5.2, x + 1.2, y + 12.2, x + 4.8, y + 17.9)
    path.cubicTo(x + 8.8, y + 24.8, x + 18.6, y + 25.2, x + 22.8, y + 19.4)
    path.cubicTo(x + 27.6, y + 13.0, x + 23.2, y + 4.4, x + 15.6, y + 3.6)
    path.cubicTo(x + 10.0, y + 3.0, x + 4.4, y + 2.8, x, y)
    path.closeSubpath()

    # soft dark drop shadow for contrast on bright apps
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.setPen(QPen(QColor(0, 0, 0, 105), 5.4, Qt.PenStyle.SolidLine,
                  Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.drawPath(path)

    # coral body: light tip -> coral -> slightly deeper bulb
    fill = QLinearGradient(x, y, x + 18.0, y + 22.0)
    fill.setColorAt(0.0, coral_hi)
    fill.setColorAt(0.35, coral)
    fill.setColorAt(1.0, coral_deep)
    p.setBrush(QBrush(fill))
    p.setPen(_pen(QColor(150, 48, 24, 150), 1.15, join=Qt.PenJoinStyle.RoundJoin))
    p.drawPath(path)

    # peach oval highlight inside the bulb (tilted like the mark)
    p.save()
    p.translate(x + 15.1, y + 12.9)
    p.rotate(-27.0)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(peach.red(), peach.green(), peach.blue(), 214))
    p.drawEllipse(QRectF(-4.9, -2.7, 9.8, 5.4))
    p.restore()

    # tiny bright pinpoint at the exact target
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(255, 255, 255, 220))
    p.drawEllipse(QPointF(x + 1.9, y + 1.9), 1.45, 1.45)

    # solid coral AirDrive tag (white bold text, like the mark)
    label = str(state.get("label") or "AirDrive").strip()[:22] or "AirDrive"
    font = theme.font(9, QFont.Weight.DemiBold)
    fm = QFontMetricsF(font)
    tw = fm.horizontalAdvance(label)
    ph_pill = 23.0
    pw = max(44.0, tw + 22.0)
    lx = x + 20.0
    ly = y + 22.0
    if lx + pw > sw - 8.0:
        lx = x - 8.0 - pw
    if ly + ph_pill > sh - 8.0:
        ly = y - ph_pill - 10.0
    lx = clamp(lx, 6.0, max(6.0, sw - pw - 6.0))
    ly = clamp(ly, 6.0, max(6.0, sh - ph_pill - 6.0))
    rect = QRectF(lx, ly, pw, ph_pill)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(0, 0, 0, 100))
    p.drawRoundedRect(rect.translated(0.0, 1.7), ph_pill / 2.0, ph_pill / 2.0)
    pgrad = QLinearGradient(lx, ly, lx, ly + ph_pill)
    pgrad.setColorAt(0.0, QColor("#ff7f58"))
    pgrad.setColorAt(1.0, QColor("#f35a3b"))
    p.setBrush(QBrush(pgrad))
    p.setPen(_pen(QColor(255, 255, 255, 105), 1.05))
    p.drawRoundedRect(rect, ph_pill / 2.0, ph_pill / 2.0)
    p.setPen(QColor(255, 255, 255, 252))
    p.setFont(font)
    p.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), label)
    p.restore()
