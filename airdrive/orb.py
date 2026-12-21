"""AirDrive's floating UI: the aurora orb, ask panel, settings and confirm UI.

Everything is custom painted with QPainter (vector shapes, no emoji glyphs) so
it stays crisp on Windows at any DPI and matches the dark-glass + warm-aurora
look defined in ``airdrive/theme.py``.

Public API:
  OrbWindow(QWidget)      152x152 always-on-top draggable orb
  AskPanel(QWidget)       560px dark-glass ask / task / confirm panel
  SettingsDialog(QDialog) dark-glass settings dialog
  AirDriveUi(QObject)      facade owning the above and exposing all signals
"""
from __future__ import annotations

import copy
import math
import os
import time
from typing import Any

from PySide6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QConicalGradient,
    QCursor,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QFontMetricsF,
    QGuiApplication,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .orb_fluid import paint_orb as _paint_fluid_orb
from .llm import (
    DEFAULT_EFFORT,
    DEFAULT_PLANNER_MODEL,
    effort_choices,
    normalize_effort,
    normalize_planner_model,
    planner_model_choices,
)

# ---------------------------------------------------------------------------
# Palette helpers
# ---------------------------------------------------------------------------
INK = QColor(theme.INK)
INK_SOFT = QColor(theme.INK_SOFT)
MUTED = QColor(theme.MUTED)
DIM = QColor(theme.DIM)
ACCENT = QColor(theme.ACCENT)
ACCENT_HI = QColor(theme.ACCENT_HI)
AMBER = QColor(theme.AMBER)
GREEN = QColor(theme.GREEN)
RED = QColor(theme.RED)
CYAN = QColor(theme.CYAN)
VIOLET = QColor(theme.VIOLET)
PINK = QColor(theme.PINK)

PANEL_CARD_W = 560
PANEL_SHADOW = 12
PANEL_RADIUS = 22
DIALOG_CARD_W = 500
DIALOG_SHADOW = 14
DIALOG_RADIUS = 22


def _c(value: Any, alpha: int | None = None) -> QColor:
    """QColor from a QColor/hex string, with an optional 0-255 alpha."""
    col = QColor(value) if not isinstance(value, QColor) else QColor(value)
    if alpha is not None:
        col.setAlpha(max(0, min(255, int(alpha))))
    return col


def _mix(a: Any, b: Any, t: float) -> QColor:
    ca, cb = QColor(a), QColor(b)
    t = max(0.0, min(1.0, float(t)))
    return QColor(
        int(round(ca.red() + (cb.red() - ca.red()) * t)),
        int(round(ca.green() + (cb.green() - ca.green()) * t)),
        int(round(ca.blue() + (cb.blue() - ca.blue()) * t)),
        int(round(ca.alpha() + (cb.alpha() - ca.alpha()) * t)),
    )


_UI_FAMILY: str | None = None
_MONO_FAMILY: str | None = None


def _ui_family() -> str:
    global _UI_FAMILY
    if _UI_FAMILY is None:
        try:
            fams = set(QFontDatabase.families())
        except Exception:
            fams = set()
        for name in ("Segoe UI Variable", "Segoe UI Variable Text", "Segoe UI",
                     "Inter", "Noto Sans", "Ubuntu", "Cantarell", "DejaVu Sans", "Liberation Sans"):
            if name in fams:
                _UI_FAMILY = name
                break
        else:
            _UI_FAMILY = "Sans Serif"
    return _UI_FAMILY


def _mono_family() -> str:
    global _MONO_FAMILY
    if _MONO_FAMILY is None:
        try:
            fams = set(QFontDatabase.families())
        except Exception:
            fams = set()
        for name in ("Cascadia Mono", "Consolas", "JetBrains Mono", "Noto Sans Mono",
                     "DejaVu Sans Mono", "Liberation Mono", "Courier New"):
            if name in fams:
                _MONO_FAMILY = name
                break
        else:
            _MONO_FAMILY = "Monospace"
    return _MONO_FAMILY


def _ui_font(size: int = 10, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    return theme.font(size, weight, family=_ui_family())


def _mono_font(size: int = 9, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    return theme.font(size, weight, family=_mono_family())


def _style_label(
    label: QLabel,
    color: Any,
    size: int = 10,
    weight: QFont.Weight = QFont.Weight.Normal,
    *,
    wrap: bool = False,
    font: QFont | None = None,
) -> QLabel:
    label.setFont(font or _ui_font(size, weight))
    label.setStyleSheet(f"color: {QColor(color).name()}; background: transparent; border: none;")
    if wrap:
        label.setWordWrap(True)
        label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        label.setMinimumWidth(0)
    else:
        label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
    return label


def _norm_mode(mode: Any) -> str | None:
    m = str(mode or "").strip().lower().replace("_", "-").replace(" ", "-")
    if m in ("drive",):
        return "drive"
    if m in ("dry-run", "dryrun", "dr"):
        return "dry-run"
    if m in ("guide",):
        return "guide"
    return None


def _norm_voice_mode(mode: Any) -> str:
    m = str(mode or "").strip().lower()
    if m in ("typing", "type", "text", "typing only", "typing_only"):
        return "typing"
    return "voice"


def _norm_talk_mode(mode: Any) -> str:
    m = str(mode or "").strip().lower().replace("_", "-").replace(" ", "-")
    if m in ("ptt", "push", "push-talk", "push-to-talk", "hold"):
        return "ptt"
    return "auto"


def _norm_speed(value: Any) -> str:
    v = str(value or "").strip().lower()
    if v in ("deliberate", "slow"):
        return "deliberate"
    if v in ("fast", "quick"):
        return "fast"
    return "balanced"


def _norm_stt_model(value: Any) -> str:
    v = str(value or "").strip().lower()
    if v in ("parakeet", "nvidia parakeet", "parakeet-tdt-0.6b-v2-int8"):
        return "parakeet"
    if v in ("gigaam", "gigaam-v4", "gigaam v4", "gigaam-v4-rnnt-int8",
             "gigaam-transcribe", "gigaam v4 rnnt e2e"):
        return "gigaam"
    if v in ("mimo", "mimo-v2.6-pro", "mimo v2.6 pro", "mimo-v2.6-flash",
             "mimo v2.6 flash", "mimo v2.6"):
        return "mimo"
    return "cohere"


# ---------------------------------------------------------------------------
# Vector icons (drawn, never glyphs)
# ---------------------------------------------------------------------------
def draw_icon(painter: QPainter, kind: str, rect: QRectF, color: Any, stroke: float = 1.6) -> None:
    """Draw one of our small UI icons inside ``rect`` with ``color``."""
    col = QColor(color)
    x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()
    s = max(1.0, min(w, h))
    ox = x + (w - s) / 2.0
    oy = y + (h - s) / 2.0

    def P(ux: float, uy: float) -> QPointF:
        return QPointF(ox + ux * s, oy + uy * s)

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(
        QPen(
            col,
            max(1.0, stroke),
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
    )

    if kind in ("mic", "mic_off"):
        cap = QRectF(ox + 0.34 * s, oy + 0.08 * s, 0.32 * s, 0.47 * s)
        cap_path = QPainterPath()
        cap_path.addRoundedRect(cap, 0.16 * s, 0.16 * s)
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(col)
        painter.drawPath(cap_path)
        painter.restore()
        cradle = QPainterPath()
        cradle.moveTo(P(0.22, 0.44))
        cradle.cubicTo(P(0.22, 0.81), P(0.78, 0.81), P(0.78, 0.44))
        painter.drawPath(cradle)
        painter.drawLine(P(0.5, 0.77), P(0.5, 0.91))
        painter.drawLine(P(0.33, 0.91), P(0.67, 0.91))
        if kind == "mic_off":
            painter.setPen(
                QPen(col, max(1.7, stroke * 1.2), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
            )
            painter.drawLine(P(0.15, 0.14), P(0.85, 0.86))
    elif kind == "gear":
        poly = QPolygonF()
        teeth = 8
        for k in range(teeth * 2):
            ang = k * math.pi / teeth
            rr = 0.44 if k % 2 == 0 else 0.335
            poly.append(P(0.5 + math.cos(ang) * rr, 0.5 + math.sin(ang) * rr))
        gear = QPainterPath()
        gear.addPolygon(poly)
        gear.closeSubpath()
        painter.drawPath(gear)
        painter.drawEllipse(P(0.5, 0.5), 0.145 * s, 0.145 * s)
    elif kind == "close":
        painter.drawLine(P(0.24, 0.24), P(0.76, 0.76))
        painter.drawLine(P(0.76, 0.24), P(0.24, 0.76))
    elif kind == "power":
        box = QRectF(ox + 0.17 * s, oy + 0.22 * s, 0.66 * s, 0.66 * s)
        arc = QPainterPath()
        arc.arcMoveTo(box, 120)
        arc.arcTo(box, 120, 300)
        painter.drawPath(arc)
        painter.drawLine(P(0.5, 0.08), P(0.5, 0.46))
    elif kind in ("send", "send_up", "arrow_up"):
        painter.drawLine(P(0.5, 0.82), P(0.5, 0.22))
        path = QPainterPath()
        path.moveTo(P(0.22, 0.47))
        path.lineTo(P(0.5, 0.19))
        path.lineTo(P(0.78, 0.47))
        painter.drawPath(path)
    elif kind == "stop":
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(col)
        painter.drawRoundedRect(
            QRectF(ox + 0.27 * s, oy + 0.27 * s, 0.46 * s, 0.46 * s), 0.10 * s, 0.10 * s
        )
        painter.restore()
    elif kind == "pause":
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(col)
        for ux in (0.365, 0.635):
            painter.drawRoundedRect(
                QRectF(ox + (ux - 0.065) * s, oy + 0.22 * s, 0.13 * s, 0.56 * s),
                0.055 * s,
                0.055 * s,
            )
        painter.restore()
    elif kind == "play":
        path = QPainterPath()
        path.moveTo(P(0.35, 0.20))
        path.lineTo(P(0.80, 0.50))
        path.lineTo(P(0.35, 0.80))
        path.closeSubpath()
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(col)
        painter.drawPath(path)
        painter.restore()
    elif kind == "history":
        box = QRectF(ox + 0.17 * s, oy + 0.17 * s, 0.66 * s, 0.66 * s)
        arc = QPainterPath()
        arc.arcMoveTo(box, 135)
        arc.arcTo(box, 135, -290)
        painter.drawPath(arc)
        head = QPainterPath()
        head.moveTo(P(0.19, 0.36))
        head.lineTo(P(0.27, 0.22))
        head.lineTo(P(0.41, 0.28))
        painter.drawPath(head)
        painter.drawLine(P(0.5, 0.5), P(0.5, 0.33))
        painter.drawLine(P(0.5, 0.5), P(0.62, 0.57))
    elif kind == "undo":
        path = QPainterPath()
        path.moveTo(P(0.78, 0.72))
        path.cubicTo(P(0.78, 0.48), P(0.62, 0.34), P(0.34, 0.34))
        painter.drawPath(path)
        head = QPainterPath()
        head.moveTo(P(0.48, 0.20))
        head.lineTo(P(0.32, 0.34))
        head.lineTo(P(0.48, 0.48))
        painter.drawPath(head)
    elif kind in ("chevron_down", "chevron"):
        path = QPainterPath()
        path.moveTo(P(0.24, 0.38))
        path.lineTo(P(0.5, 0.64))
        path.lineTo(P(0.76, 0.38))
        painter.drawPath(path)
    elif kind == "chevron_up":
        path = QPainterPath()
        path.moveTo(P(0.24, 0.62))
        path.lineTo(P(0.5, 0.36))
        path.lineTo(P(0.76, 0.62))
        painter.drawPath(path)
    elif kind == "clear":
        # Eraser block above a baseline (clear drawings).
        painter.save()
        painter.translate(ox + 0.5 * s, oy + 0.5 * s)
        painter.rotate(-32)
        painter.drawRoundedRect(
            QRectF(-0.30 * s, -0.15 * s, 0.60 * s, 0.30 * s), 0.07 * s, 0.07 * s
        )
        painter.drawLine(QPointF(-0.02 * s, -0.15 * s), QPointF(-0.02 * s, 0.15 * s))
        painter.restore()
        painter.drawLine(P(0.18, 0.86), P(0.84, 0.86))
    elif kind == "check":
        path = QPainterPath()
        path.moveTo(P(0.20, 0.53))
        path.lineTo(P(0.42, 0.74))
        path.lineTo(P(0.81, 0.28))
        painter.drawPath(path)
    elif kind == "wave":
        bars = ((0.17, 0.30), (0.335, 0.54), (0.5, 0.82), (0.665, 0.52), (0.83, 0.32))
        painter.setPen(
            QPen(col, max(1.2, 0.105 * s), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        )
        for ux, frac in bars:
            painter.drawLine(P(ux, 0.5 - frac / 2.0), P(ux, 0.5 + frac / 2.0))
    elif kind == "keyboard":
        painter.drawRoundedRect(
            QRectF(ox + 0.10 * s, oy + 0.26 * s, 0.80 * s, 0.48 * s), 0.10 * s, 0.10 * s
        )
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(col)
        for ux in (0.26, 0.41, 0.57, 0.73):
            painter.drawEllipse(P(ux, 0.42), 0.048 * s, 0.048 * s)
        painter.restore()
        painter.drawLine(P(0.34, 0.60), P(0.66, 0.60))
    elif kind == "warning":
        path = QPainterPath()
        path.moveTo(P(0.5, 0.15))
        path.lineTo(P(0.9, 0.82))
        path.lineTo(P(0.1, 0.82))
        path.closeSubpath()
        painter.drawPath(path)
        painter.drawLine(P(0.5, 0.39), P(0.5, 0.60))
        painter.save()
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(col)
        painter.drawEllipse(P(0.5, 0.715), 0.052 * s, 0.052 * s)
        painter.restore()
    painter.restore()


def _paint_shadow(painter: QPainter, card: QRectF, radius: float, layers: int = 8,
                  offset_y: float = 2.5) -> None:
    """Soft layered drop shadow around a rounded card."""
    painter.save()
    painter.setPen(Qt.PenStyle.NoPen)
    for i in range(layers, 0, -1):
        r = card.adjusted(-i, -i + offset_y, i, i + offset_y)
        alpha = int(round(3.0 + (layers - i) * 2.1))
        path = QPainterPath()
        path.addRoundedRect(r, radius + i * 0.4, radius + i * 0.4)
        painter.fillPath(path, QColor(0, 0, 0, alpha))
    painter.restore()


def _paint_glass_rect(
    painter: QPainter,
    card: QRectF,
    radius: float,
    *,
    top: QColor,
    bottom: QColor,
    border: QColor = QColor(255, 255, 255, 38),
    warm_glow: int = 16,
    violet_glow: int = 14,
) -> None:
    """Dark-glass card fill: gradient, soft corner aurora glow, top highlight."""
    path = QPainterPath()
    path.addRoundedRect(card, radius, radius)
    grad = QLinearGradient(card.topLeft(), card.bottomLeft())
    grad.setColorAt(0.0, top)
    grad.setColorAt(0.45, _mix(top, bottom, 0.62))
    grad.setColorAt(1.0, bottom)
    painter.fillPath(path, grad)

    painter.save()
    painter.setClipPath(path)
    for frac, color, rad_frac in (
        (0.10, _c(QColor("#ff8a3d"), warm_glow), 0.55),
        (0.92, _c(QColor("#8b7cff"), violet_glow), 0.52),
        (0.55, _c(QColor("#63e3ff"), 7), 0.45),
    ):
        g = QRadialGradient(
            QPointF(card.left() + card.width() * frac, card.top()), card.width() * rad_frac
        )
        g.setColorAt(0.0, color)
        g.setColorAt(1.0, _c(color, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(g))
        painter.drawRect(card)

    # subtle top sheen
    sheen = QLinearGradient(card.left(), 0.0, card.right(), 0.0)
    sheen.setColorAt(0.0, QColor(255, 255, 255, 0))
    sheen.setColorAt(0.18, QColor(255, 255, 255, 50))
    sheen.setColorAt(0.82, QColor(255, 255, 255, 50))
    sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
    painter.fillRect(QRectF(card.left(), card.top() + 0.6, card.width(), 1.3), sheen)

    # soft bottom inner shade
    shade = QLinearGradient(0.0, card.bottom() - 34.0, 0.0, card.bottom())
    shade.setColorAt(0.0, QColor(0, 0, 0, 0))
    shade.setColorAt(1.0, QColor(0, 0, 0, 46))
    painter.fillRect(QRectF(card.left(), card.bottom() - 34.0, card.width(), 34.0), shade)
    painter.restore()

    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(border, 1.0))
    painter.drawPath(path)


# ---------------------------------------------------------------------------
# Buttons and compact controls
# ---------------------------------------------------------------------------
class StatusDot(QWidget):
    """Glowing status dot with a gentle pulse while active."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(14, 14)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._color = QColor(ACCENT)
        self._pulse = False
        self._phase = 0.0

    def set_color(self, color: Any, pulse: bool = False) -> None:
        self._color = QColor(color)
        self._pulse = bool(pulse)
        self.update()

    def advance(self, dt: float) -> None:
        if self._pulse:
            self._phase = (self._phase + dt * 1.6) % 1.0
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx, cy = self.width() / 2.0, self.height() / 2.0
        if self._pulse:
            wave = 0.5 + 0.5 * math.sin(self._phase * 2.0 * math.pi)
            glow = QRadialGradient(QPointF(cx, cy), 7.0)
            glow.setColorAt(0.0, _c(self._color, int(56 + 66 * wave)))
            glow.setColorAt(0.55, _c(self._color, int(22 + 32 * wave)))
            glow.setColorAt(1.0, _c(self._color, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(glow))
            p.drawEllipse(QPointF(cx, cy), 7.0, 7.0)
        p.setPen(QPen(_c(self._color, 52), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), 5.2, 5.2)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._color)
        p.drawEllipse(QPointF(cx, cy), 3.6, 3.6)
        p.setBrush(QColor(255, 255, 255, 115))
        p.drawEllipse(QPointF(cx - 1.1, cy - 1.2), 0.95, 0.95)
        p.end()


class VectorButton(QAbstractButton):
    """Compact icon button with vector-drawn icons and hover/pressed states."""

    def __init__(
        self,
        kind: str,
        size: int = 28,
        parent: QWidget | None = None,
        *,
        icon_color: Any | None = None,
        filled: bool = False,
        active: bool = False,
        tooltip: str = "",
        icon_size: float | None = None,
    ) -> None:
        super().__init__(parent)
        self._kind = kind
        self._box = int(size)
        self._filled = bool(filled)
        self._active = bool(active)
        self._icon_color = QColor(icon_color) if icon_color is not None else QColor(INK_SOFT)
        self._icon_size = icon_size
        self.setFixedSize(self._box, self._box)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        if tooltip:
            self.setToolTip(tooltip)

    def set_kind(self, kind: str) -> None:
        self._kind = kind
        self.update()

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        self.update()

    def set_icon_color(self, color: Any) -> None:
        self._icon_color = QColor(color)
        self.update()

    def set_filled(self, filled: bool) -> None:
        self._filled = bool(filled)
        self.update()

    def enterEvent(self, event) -> None:  # noqa: N802
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        super().leaveEvent(event)
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        super().mousePressEvent(event)
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        super().mouseReleaseEvent(event)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        hover = self.underMouse() and self.isEnabled()
        down = self.isDown() and self.isEnabled()
        rect = QRectF(1.0, 1.0, w - 2.0, h - 2.0)
        path = QPainterPath()
        path.addRoundedRect(rect, rect.width() / 2.0, rect.height() / 2.0)

        if self._filled:
            if not self.isEnabled():
                p.fillPath(path, QColor(255, 255, 255, 11))
                p.setPen(QPen(QColor(255, 255, 255, 16), 1.0))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)
                icon_col = QColor(DIM)
            else:
                top = QColor("#ffd08f") if hover else QColor("#ffc27d")
                bot = QColor("#ff8a52") if hover else QColor("#ff7a45")
                if down:
                    top, bot = QColor("#f6a467"), QColor("#e26636")
                grad = QLinearGradient(0.0, rect.top(), 0.0, rect.bottom())
                grad.setColorAt(0.0, top)
                grad.setColorAt(1.0, bot)
                p.fillPath(path, grad)
                p.save()
                p.setClipPath(path)
                sheen = QLinearGradient(0.0, rect.top(), 0.0, rect.top() + rect.height() * 0.55)
                sheen.setColorAt(0.0, QColor(255, 255, 255, 78))
                sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
                p.fillRect(rect, sheen)
                p.restore()
                p.setPen(QPen(QColor(255, 255, 255, 64), 1.0))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)
                icon_col = QColor("#24130a")
        else:
            if not self.isEnabled():
                icon_col = QColor(DIM)
            elif self._active:
                p.fillPath(path, QColor(255, 122, 69, 58 if (hover or down) else 42))
                p.setPen(QPen(QColor(255, 122, 69, 138), 1.0))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)
                icon_col = QColor(ACCENT_HI)
            else:
                if down:
                    p.fillPath(path, QColor(255, 255, 255, 26))
                elif hover:
                    p.fillPath(path, QColor(255, 255, 255, 16))
                icon_col = QColor(INK) if hover else QColor(self._icon_color)

        icon_sz = self._icon_size or (w * (0.54 if self._filled else 0.50))
        icon_rect = QRectF((w - icon_sz) / 2.0, (h - icon_sz) / 2.0, icon_sz, icon_sz)
        stroke = max(1.35, w * (0.075 if self._filled else 0.062))
        draw_icon(p, self._kind, icon_rect, icon_col, stroke)
        p.end()


class PillButton(QAbstractButton):
    """Small rounded text button (ghost / accent / danger / quit variants)."""

    def __init__(
        self,
        text: str = "",
        variant: str = "ghost",
        icon: str = "",
        *,
        height: int = 32,
        font_size: int = 9,
        min_width: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._variant = variant
        self._icon = icon or ""
        self._height = int(height)
        self._font_size = int(font_size)
        self._min_width = int(min_width)
        self._active = False
        self.setFont(_ui_font(self._font_size, QFont.Weight.DemiBold))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        super().setText(str(text or ""))
        self._sync_size()

    def _sync_size(self) -> None:
        fm = QFontMetrics(self.font())
        tw = fm.horizontalAdvance(self.text()) if self.text() else 0
        iw = 21 if self._icon else 0
        pad = 28 if self.text() else 16
        w = max(self._min_width, int(math.ceil(tw + iw + pad)))
        self.setFixedSize(w, self._height)

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(str(text or ""))
        self._sync_size()
        self.update()

    def setIcon(self, kind: str) -> None:  # noqa: N802
        kind = kind or ""
        if kind != self._icon:
            self._icon = kind
            self._sync_size()
            self.update()

    def setActive(self, active: bool) -> None:  # noqa: N802
        self._active = bool(active)
        self.update()

    def enterEvent(self, event) -> None:  # noqa: N802
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        super().leaveEvent(event)
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        super().mousePressEvent(event)
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        super().mouseReleaseEvent(event)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        radius = rect.height() / 2.0
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)

        enabled = self.isEnabled()
        hover = self.underMouse() and enabled
        down = self.isDown() and enabled
        variant = self._variant
        border = QColor(255, 255, 255, 20)
        fill: QBrush | QColor = QColor(255, 255, 255, 9)
        fill_grad: QLinearGradient | None = None

        if variant in ("accent", "danger"):
            if not enabled:
                fill = QColor(255, 255, 255, 9)
                border = QColor(255, 255, 255, 15)
                text_col = QColor(DIM)
                icon_col = QColor(DIM)
            else:
                if variant == "accent":
                    top = QColor("#ffd08f") if hover else QColor("#ffc27d")
                    bot = QColor("#ff8a52") if hover else QColor("#ff7a45")
                    if down:
                        top, bot = QColor("#f6a467"), QColor("#e26636")
                    text_col = QColor("#1d1109")
                    icon_col = text_col
                    border = QColor(255, 255, 255, 62)
                else:
                    top = QColor("#ff837b") if hover else QColor("#ff6f66")
                    bot = QColor("#e5484d")
                    if down:
                        top, bot = QColor("#f05d55"), QColor("#cf3b41")
                    text_col = QColor(255, 246, 245)
                    icon_col = text_col
                    border = QColor(255, 255, 255, 48)
                fill_grad = QLinearGradient(0.0, rect.top(), 0.0, rect.bottom())
                fill_grad.setColorAt(0.0, top)
                fill_grad.setColorAt(1.0, bot)
        elif variant == "quit":
            if not enabled:
                text_col = QColor(DIM)
                icon_col = text_col
            else:
                fill = QColor(255, 95, 87, 34 if hover else 14)
                border = QColor(255, 95, 87, 125 if hover else 72)
                text_col = QColor("#ffa39c")
                icon_col = text_col
        else:  # ghost
            if not enabled:
                fill = QColor(255, 255, 255, 8)
                border = QColor(255, 255, 255, 14)
                text_col = QColor(DIM)
                icon_col = QColor(DIM)
            elif self._active:
                fill = QColor(255, 122, 69, 54 if (hover or down) else 36)
                border = QColor(255, 122, 69, 145)
                text_col = QColor("#ffd5bd")
                icon_col = text_col
            else:
                if down:
                    fill = QColor(255, 255, 255, 24)
                    border = QColor(255, 255, 255, 40)
                elif hover:
                    fill = QColor(255, 255, 255, 17)
                    border = QColor(255, 255, 255, 36)
                else:
                    fill = QColor(255, 255, 255, 9)
                    border = QColor(255, 255, 255, 23)
                text_col = QColor(INK) if (hover or down) else QColor(INK_SOFT)
                icon_col = text_col

        if fill_grad is not None:
            p.fillPath(path, fill_grad)
            p.save()
            p.setClipPath(path)
            sheen = QLinearGradient(0.0, rect.top(), 0.0, rect.top() + rect.height() * 0.55)
            sheen.setColorAt(0.0, QColor(255, 255, 255, 66))
            sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
            p.fillRect(rect, sheen)
            p.restore()
        else:
            p.fillPath(path, fill)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(border, 1.0))
        p.drawPath(path)

        text = self.text()
        fm = QFontMetrics(self.font())
        tw = fm.horizontalAdvance(text) if text else 0
        iw = 15 if self._icon else 0
        gap = 6 if (self._icon and text) else 0
        total = iw + gap + tw
        x = (w - total) / 2.0
        if self._icon:
            icon_rect = QRectF(x, (h - 15.0) / 2.0, 15.0, 15.0)
            draw_icon(p, self._icon, icon_rect, icon_col, max(1.3, 15.0 * 0.085))
            x += iw + gap
        if text:
            p.setPen(text_col)
            p.setFont(self.font())
            p.drawText(
                QRectF(x, 0.0, tw + 3.0, h),
                int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                text,
            )
        p.end()


class SegmentedControl(QWidget):
    """Compact segmented pills: Drive / Dry-run / Guide."""

    mode_changed = Signal(str)
    OPTIONS = (("drive", "Drive"), ("dry-run", "Dry-run"), ("guide", "Guide"))

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = "drive"
        self._hover = -1
        self._seg_rects: list[QRectF] = []
        self._font = _ui_font(9, QFont.Weight.DemiBold)
        self.setFixedHeight(28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self._recalc()

    def _recalc(self) -> None:
        fm = QFontMetrics(self._font)
        widths = [max(46, fm.horizontalAdvance(label) + 22) for _, label in self.OPTIONS]
        total = sum(widths) + 6
        self._widths = widths
        self.setFixedWidth(int(total))

    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: Any) -> None:
        norm = _norm_mode(mode)
        if norm is not None and norm != self._mode:
            self._mode = norm
            self.update()

    def _index_at(self, x: float) -> int:
        local = x - 3.0
        for i, w in enumerate(getattr(self, "_widths", ())):
            if 0 <= local < w:
                return i
            local -= w
        return -1

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        idx = self._index_at(event.position().x())
        if idx != self._hover:
            self._hover = idx
            self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover != -1:
            self._hover = -1
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._index_at(event.position().x())
            if 0 <= idx < len(self.OPTIONS):
                key = self.OPTIONS[idx][0]
                if key != self._mode:
                    self._mode = key
                    self.update()
                    self.mode_changed.emit(key)
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        outer = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        path = QPainterPath()
        path.addRoundedRect(outer, outer.height() / 2.0, outer.height() / 2.0)
        p.fillPath(path, QColor(255, 255, 255, 10))
        p.setPen(QPen(QColor(255, 255, 255, 22), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

        fm = QFontMetricsF(self._font)
        p.setFont(self._font)
        x = 3.0
        y = 3.0
        hh = h - 6.0
        self._seg_rects = []
        for i, (key, label) in enumerate(self.OPTIONS):
            sw = float(self._widths[i])
            seg = QRectF(x, y, sw, hh)
            self._seg_rects.append(seg)
            seg_path = QPainterPath()
            seg_path.addRoundedRect(seg, hh / 2.0, hh / 2.0)
            if key == self._mode:
                grad = QLinearGradient(0.0, seg.top(), 0.0, seg.bottom())
                grad.setColorAt(0.0, QColor("#ffbe7c"))
                grad.setColorAt(1.0, QColor("#ff7a45"))
                p.fillPath(seg_path, grad)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QPen(QColor(255, 255, 255, 64), 0.8))
                p.drawPath(seg_path)
                text_col = QColor("#1e1209")
            else:
                if i == self._hover:
                    p.fillPath(seg_path, QColor(255, 255, 255, 12))
                text_col = QColor(INK) if i == self._hover else QColor(MUTED)
            p.setPen(text_col)
            p.setFont(self._font)
            p.drawText(seg, int(Qt.AlignmentFlag.AlignCenter), label)
            x += sw
        p.end()


class GlassCombo(QComboBox):
    """Combo box with a custom dark-glass closed state and dark popup list."""

    def __init__(self, items: list[tuple[str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(38)
        self.setFont(_ui_font(10, QFont.Weight.Normal))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for label, value in items:
            self.addItem(label, value)
        self.setStyleSheet("QComboBox { background: transparent; border: none; color: #f3f5fa; }")
        self._style_popup()

    def _style_popup(self) -> None:
        qss = """
        QAbstractItemView {
            background-color: #1b1d28;
            color: #f3f5fa;
            border: 1px solid rgba(255,255,255,42);
            border-radius: 10px;
            outline: 0;
            padding: 6px;
            selection-background-color: #ff7a45;
            selection-color: #1b1008;
        }
        QAbstractItemView::item {
            min-height: 30px;
            padding: 3px 10px;
            border-radius: 6px;
        }
        """
        try:
            self.view().setStyleSheet(qss)
            self.view().window().setStyleSheet(qss)
        except Exception:
            pass

    def showPopup(self) -> None:  # noqa: N802
        self._style_popup()
        super().showPopup()

    def value(self) -> str:
        data = self.currentData()
        return str(data) if data is not None else ""

    def set_value(self, value: Any) -> None:
        idx = self.findData(value)
        if idx >= 0:
            self.setCurrentIndex(idx)

    def enterEvent(self, event) -> None:  # noqa: N802
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        super().leaveEvent(event)
        self.update()

    def focusInEvent(self, event) -> None:  # noqa: N802
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event) -> None:  # noqa: N802
        super().focusOutEvent(event)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 10.0, 10.0)
        hover = self.underMouse()
        focused = self.hasFocus()
        p.fillPath(path, QColor(255, 255, 255, 13 if (hover or focused) else 9))
        border = _c(ACCENT, 160) if focused else QColor(255, 255, 255, 42 if hover else 28)
        p.setPen(QPen(border, 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

        p.setFont(self.font())
        fm = QFontMetrics(self.font())
        text = fm.elidedText(self.currentText(), Qt.TextElideMode.ElideRight, int(w - 44))
        p.setPen(QColor(INK))
        p.drawText(
            QRectF(14.0, 0.0, w - 44.0, h),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            text,
        )
        chev = QRectF(w - 28.0, (h - 13.0) / 2.0, 13.0, 13.0)
        draw_icon(p, "chevron_down", chev, QColor(MUTED), 1.45)
        p.end()


class WarningBadge(QWidget):
    """Small round amber warning icon used by the confirm card."""

    def __init__(self, size: int = 22, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        p.setPen(QPen(_c(AMBER, 120), 1.0))
        p.setBrush(QColor(255, 176, 46, 42))
        p.drawEllipse(QRectF(0.5, 0.5, w - 1.0, w - 1.0))
        draw_icon(p, "warning", QRectF(3.5, 3.5, w - 7.0, w - 7.0), QColor("#ffcf73"), 1.35)
        p.end()


class MiniMark(QWidget):
    """Small aurora mark shown next to the Settings title."""

    def __init__(self, size: int = 24, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        cx = cy = w / 2.0
        r = w * 0.42
        clip = QPainterPath()
        clip.addEllipse(QPointF(cx, cy), r, r)
        base = QRadialGradient(QPointF(cx - r * 0.3, cy - r * 0.35), r * 1.6)
        base.setColorAt(0.0, QColor(46, 48, 72))
        base.setColorAt(1.0, QColor(12, 13, 20))
        p.fillPath(clip, base)
        p.save()
        p.setClipPath(clip)
        for dx, dy, col in (
            (-0.35, 0.25, "#ff8a3d"),
            (0.30, 0.30, "#ff5f6d"),
            (0.36, -0.28, "#9b5cff"),
            (-0.30, -0.32, "#4cc9ff"),
        ):
            bx = cx + dx * r
            by = cy + dy * r
            g = QRadialGradient(QPointF(bx, by), r * 0.95)
            c = QColor(col)
            g.setColorAt(0.0, _c(c, 230))
            g.setColorAt(0.55, _c(c, 130))
            g.setColorAt(1.0, _c(c, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(g))
            p.drawEllipse(QPointF(bx, by), r * 0.95, r * 0.95)
        core = QRadialGradient(QPointF(cx, cy), r * 0.7)
        core.setColorAt(0.0, QColor(255, 255, 255, 85))
        core.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setBrush(QBrush(core))
        p.drawEllipse(QPointF(cx, cy), r * 0.7, r * 0.7)
        p.restore()
        rim = QLinearGradient(0.0, cy - r, 0.0, cy + r)
        rim.setColorAt(0.0, QColor(255, 255, 255, 120))
        rim.setColorAt(1.0, QColor(255, 255, 255, 20))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QBrush(rim), 1.0))
        p.drawEllipse(QPointF(cx, cy), r - 0.4, r - 0.4)
        p.end()


class TranscriptLine(QWidget):
    """One subtle line: ``You: ...``, elided with a full-text tooltip."""

    PREFIX = {
        "intent": "You",
        "say": "You",
        "steer": "Steer",
        "final": "AirDrive",
        "answer": "AirDrive",
    }

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._prefix = ""
        self._text = ""
        self._prefix_font = _ui_font(10, QFont.Weight.DemiBold)
        self._body_font = _ui_font(10, QFont.Weight.Normal)
        self.setFixedHeight(19)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(0)

    def set_content(self, kind: str, text: str) -> None:
        kind = str(kind or "").strip().lower()
        self._prefix = self.PREFIX.get(kind, "You")
        self._text = str(text or "")
        self.setToolTip(f"{self._prefix}: {self._text}" if self._text else "")
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        if not self._text:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pf = QFontMetricsF(self._prefix_font)
        bf = QFontMetricsF(self._body_font)
        h = float(self.height())
        prefix = f"{self._prefix}: "
        p.setFont(self._prefix_font)
        p.setPen(QColor("#c3c8d8"))
        p.drawText(
            QRectF(1.0, 0.0, pf.horizontalAdvance(prefix) + 2.0, h),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            prefix,
        )
        x = 1.0 + pf.horizontalAdvance(prefix)
        avail = max(0.0, self.width() - x - 2.0)
        body = bf.elidedText(self._text, Qt.TextElideMode.ElideRight, avail)
        p.setFont(self._body_font)
        p.setPen(QColor("#969db2"))
        p.drawText(
            QRectF(x, 0.0, avail, h),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            body,
        )
        p.end()


class StepRow(QWidget):
    """A single task step with a painted status icon, label and duration."""

    def __init__(
        self,
        icon: str = "",
        label: str = "",
        done: bool = False,
        dur: float | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icon = str(icon or "")
        self._label = str(label or "")
        self._done_flag = bool(done)
        self._dur = dur
        self._state = self._compute_state()
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedHeight(24)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(0)
        self._font_done = _ui_font(10, QFont.Weight.Normal)
        self._font_current = _ui_font(10, QFont.Weight.DemiBold)
        self._font_todo = _ui_font(10, QFont.Weight.Normal)
        self._font_dur = _mono_font(8, QFont.Weight.Normal)
        self.setToolTip(self._label)

    def _compute_state(self) -> str:
        icon = self._icon.strip()
        if self._done_flag or icon in ("✓", "✔", "done", "check", "complete", "completed"):
            return "done"
        if icon in ("◉", "●", "current", "active", "in_progress", "running"):
            return "current"
        return "todo"

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        h = float(self.height())
        cy = h / 2.0
        cx = 10.0
        state = self._state

        if state == "done":
            glow = QRadialGradient(QPointF(cx, cy), 9.5)
            glow.setColorAt(0.0, QColor(255, 138, 61, 56))
            glow.setColorAt(1.0, QColor(255, 138, 61, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(glow))
            p.drawEllipse(QPointF(cx, cy), 9.5, 9.5)
            grad = QLinearGradient(cx - 6.2, cy - 6.2, cx + 6.2, cy + 6.2)
            grad.setColorAt(0.0, QColor("#ffb86b"))
            grad.setColorAt(1.0, QColor("#ff7a45"))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(grad))
            p.drawEllipse(QPointF(cx, cy), 6.2, 6.2)
            draw_icon(
                p,
                "check",
                QRectF(cx - 6.2, cy - 6.2, 12.4, 12.4),
                QColor(255, 252, 247),
                1.75,
            )
        elif state == "current":
            glow = QRadialGradient(QPointF(cx, cy), 9.8)
            glow.setColorAt(0.0, QColor(255, 176, 46, 60))
            glow.setColorAt(1.0, QColor(255, 176, 46, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(glow))
            p.drawEllipse(QPointF(cx, cy), 9.8, 9.8)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(AMBER, 1.8))
            p.drawEllipse(QPointF(cx, cy), 5.6, 5.6)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(AMBER)
            p.drawEllipse(QPointF(cx, cy), 2.3, 2.3)
        else:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(255, 255, 255, 68), 1.5))
            p.drawEllipse(QPointF(cx, cy), 5.4, 5.4)

        # duration on the right
        dur_text = ""
        if self._dur is not None:
            dur = float(self._dur)
            if dur >= 60.0:
                dur_text = f"{int(dur // 60)}m {int(round(dur % 60))}s"
            else:
                dur_text = f"{dur:.1f}s"
        dur_w = 0.0
        dfm = QFontMetricsF(self._font_dur)
        if dur_text:
            dur_w = dfm.horizontalAdvance(dur_text)
            p.setFont(self._font_dur)
            p.setPen(QColor("#7d8398") if state != "todo" else QColor(DIM))
            p.drawText(
                QRectF(self.width() - dur_w - 2.0, 0.0, dur_w + 2.0, h),
                int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
                dur_text,
            )

        font = (
            self._font_done
            if state == "done"
            else self._font_current
            if state == "current"
            else self._font_todo
        )
        color = (
            QColor("#a9afc2")
            if state == "done"
            else QColor(INK)
            if state == "current"
            else QColor(MUTED)
        )
        fm = QFontMetricsF(font)
        x = 24.0
        avail = max(10.0, self.width() - x - (dur_w + 10.0 if dur_text else 2.0))
        text = fm.elidedText(self._label, Qt.TextElideMode.ElideRight, avail)
        p.setFont(font)
        p.setPen(color)
        p.drawText(
            QRectF(x, 0.0, avail, h),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            text,
        )
        p.end()


class TaskCard(QWidget):
    """Subtle card showing the current task title and up to six steps."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._title = ""
        self._steps: list[dict[str, Any]] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(8)
        self.title = QLabel("", self)
        _style_label(self.title, INK, 11, QFont.Weight.DemiBold, wrap=True)
        self.title.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.steps_host = QWidget(self)
        self.steps_host.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.steps_layout = QVBoxLayout(self.steps_host)
        self.steps_layout.setContentsMargins(0, 0, 0, 0)
        self.steps_layout.setSpacing(4)
        lay.addWidget(self.title)
        lay.addWidget(self.steps_host)
        self.title.setVisible(False)
        self.steps_host.setVisible(False)

    def _recalc_height(self, card_width: int | None = None) -> int:
        """Exact content height: wrapped title (heightForWidth at the real
        card width) + fixed 24px step rows + margins. Needed because the
        panel layout's heightForWidth path under-reports wrapped titles."""
        w = int(card_width or self.width() or (PANEL_CARD_W - 44))
        inner_w = max(80, w - 32)  # TaskCard horizontal margins 16 + 16
        title_h = 0
        if self._title:
            try:
                title_h = int(self.title.heightForWidth(inner_w))
            except Exception:
                title_h = -1
            if title_h <= 0:
                fm = self.title.fontMetrics()
                title_h = fm.boundingRect(
                    QRect(0, 0, inner_w, 10000),
                    Qt.TextFlag.TextWordWrap,
                    self._title,
                ).height()
            title_h = max(title_h, self.title.fontMetrics().height())
            self.title.setFixedHeight(title_h)
        n = len(self._steps)
        steps_h = (n * 24 + max(0, n - 1) * 4) if n else 0
        self.steps_host.setFixedHeight(steps_h) if steps_h else None
        spacing = 8 if (title_h and steps_h) else 0
        total = 12 + title_h + spacing + steps_h + 12
        self.setFixedHeight(total)
        self.layout().invalidate()
        self.layout().activate()
        self.updateGeometry()
        return total

    def set_title(self, text: str) -> None:
        self._title = str(text or "").strip()
        self.title.setText(self._title)
        self.title.setVisible(bool(self._title))
        self._recalc_height(PANEL_CARD_W - 44)

    def set_steps(self, steps: list[dict[str, Any]]) -> None:
        self._steps = list(steps)
        while self.steps_layout.count():
            item = self.steps_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        for st in self._steps:
            row = StepRow(
                st.get("icon", ""),
                st.get("label", ""),
                bool(st.get("done", False)),
                st.get("dur"),
                self.steps_host,
            )
            self.steps_layout.addWidget(row)
        self.steps_host.setVisible(bool(self._steps))
        # Rows were just recreated; lay them out now so sizeHint()/_relayout
        # see the new height in this same call (otherwise it stayed at the
        # previous row count and clipped the card).
        self.steps_host.layout().invalidate()
        self.steps_host.layout().activate()
        self._recalc_height(PANEL_CARD_W - 44)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 16.0, 16.0)
        grad = QLinearGradient(0.0, rect.top(), 0.0, rect.bottom())
        grad.setColorAt(0.0, QColor(255, 255, 255, 11))
        grad.setColorAt(1.0, QColor(255, 255, 255, 6))
        p.fillPath(path, grad)
        p.setPen(QPen(QColor(255, 255, 255, 21), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.save()
        p.setClipPath(path)
        sheen = QLinearGradient(rect.left(), 0.0, rect.right(), 0.0)
        sheen.setColorAt(0.0, QColor(255, 255, 255, 0))
        sheen.setColorAt(0.2, QColor(255, 255, 255, 34))
        sheen.setColorAt(0.8, QColor(255, 255, 255, 34))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.fillRect(QRectF(rect.left(), rect.top() + 0.5, rect.width(), 1.1), sheen)
        p.restore()
        p.end()


class AskBox(QWidget):
    """Rounded input container with entry, mic toggle, voice/typing and send."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedHeight(50)
        self._focused = False
        lay = QHBoxLayout(self)
        lay.setContentsMargins(17, 7, 8, 7)
        lay.setSpacing(4)

        self.entry = QLineEdit(self)
        self.entry.setFont(_ui_font(11, QFont.Weight.Normal))
        self.entry.setPlaceholderText("Ask AirDrive to do anything…")
        self.entry.setFrame(False)
        self.entry.setStyleSheet(
            "QLineEdit { background: transparent; border: none; color: #f3f5fa; "
            "selection-background-color: rgba(255,122,69,110); selection-color: #ffffff; }"
        )
        pal = self.entry.palette()
        pal.setColor(QPalette.ColorRole.PlaceholderText, QColor("#70758b"))
        pal.setColor(QPalette.ColorRole.Text, INK)
        self.entry.setPalette(pal)
        self.entry.setMinimumWidth(80)
        self.entry.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.entry.setFixedHeight(34)

        self.mic_btn = VectorButton(
            "mic",
            34,
            self,
            icon_color=ACCENT_HI,
            active=True,
            tooltip="Microphone on — click to mute",
        )
        self.mic_btn.setAccessibleName("Microphone")

        self.voice_btn = PillButton(
            "Voice",
            "ghost",
            "wave",
            height=30,
            font_size=9,
            min_width=78,
            parent=self,
        )
        self.voice_btn.setActive(True)
        self.voice_btn.setToolTip("Voice mode: speak anytime — click for typing only")

        self.send_btn = VectorButton(
            "send_up",
            34,
            self,
            filled=True,
            tooltip="Send (Enter)",
            icon_size=17.0,
        )
        self.send_btn.setEnabled(False)
        self.send_btn.setAccessibleName("Send")

        lay.addWidget(self.entry, 1)
        lay.addWidget(self.mic_btn)
        lay.addWidget(self.voice_btn)
        lay.addWidget(self.send_btn)

    def set_focused(self, focused: bool) -> None:
        focused = bool(focused)
        if focused != self._focused:
            self._focused = focused
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        rect = QRectF(0.75, 0.75, w - 1.5, h - 1.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 16.0, 16.0)
        grad = QLinearGradient(0.0, rect.top(), 0.0, rect.bottom())
        grad.setColorAt(0.0, QColor(255, 255, 255, 15))
        grad.setColorAt(1.0, QColor(255, 255, 255, 7))
        p.fillPath(path, grad)
        if self._focused:
            p.setPen(QPen(_c(ACCENT, 46), 3.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            p.setPen(QPen(_c(ACCENT, 190), 1.2))
            p.drawPath(path)
        else:
            p.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        p.save()
        p.setClipPath(path)
        sheen = QLinearGradient(rect.left(), 0.0, rect.right(), 0.0)
        sheen.setColorAt(0.0, QColor(255, 255, 255, 0))
        sheen.setColorAt(0.2, QColor(255, 255, 255, 34))
        sheen.setColorAt(0.8, QColor(255, 255, 255, 34))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.fillRect(QRectF(rect.left(), rect.top() + 0.5, rect.width(), 1.1), sheen)
        p.restore()
        p.end()


class ConfirmCard(QWidget):
    """Amber glass confirmation prompt with countdown and Cancel / Allow.

    Allow is armed only after a short delay so a stray click or key press
    from the action that triggered the prompt can never approve it. Cancel
    stays available immediately.
    """

    cancel_clicked = Signal()
    allow_clicked = Signal()
    ARM_DELAY_MS = 400

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        arm_delay_ms: int | None = None,
    ) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        delay = self.ARM_DELAY_MS if arm_delay_ms is None else arm_delay_ms
        try:
            self._arm_delay_ms = max(0, int(delay))
        except (TypeError, ValueError):
            self._arm_delay_ms = int(self.ARM_DELAY_MS)
        self._armed = False
        self._arm_deadline = 0.0
        self.high_risk = False
        self._arm_timer = QTimer(self)
        self._arm_timer.setInterval(25)
        self._arm_timer.timeout.connect(self._check_armed)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(8)
        self.badge = WarningBadge(22, self)
        self.title = QLabel("Allow this action?", self)
        _style_label(self.title, QColor("#ffe2bd"), 12, QFont.Weight.Bold)
        self.countdown = QLabel("Auto-decline in 12s", self)
        _style_label(self.countdown, AMBER, 9, QFont.Weight.DemiBold)
        self.countdown.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(self.badge, 0, Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(self.title, 0, Qt.AlignmentFlag.AlignVCenter)
        head.addStretch(1)
        head.addWidget(self.countdown, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(head)

        self.cmd = QLabel("", self)
        self.cmd.setFont(_mono_font(9, QFont.Weight.Normal))
        self.cmd.setWordWrap(True)
        self.cmd.setMinimumWidth(0)
        self.cmd.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.cmd.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        self.cmd.setStyleSheet(
            "QLabel { background-color: rgba(7,8,12,160); "
            "border: 1px solid rgba(255,176,46,52); border-radius: 10px; "
            "padding: 10px 12px; color: #ffe9c9; }"
        )
        lay.addWidget(self.cmd)

        self.reason = QLabel("", self)
        _style_label(self.reason, QColor("#d6c7b6"), 10, QFont.Weight.Normal, wrap=True)
        self.reason.setVisible(False)
        lay.addWidget(self.reason)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        btns.addStretch(1)
        self.cancel_btn = PillButton("Cancel", "ghost", height=34, font_size=10,
                                     min_width=92, parent=self)
        self.allow_btn = PillButton("Allow", "accent", height=34, font_size=10,
                                    min_width=104, parent=self)
        self.cancel_btn.clicked.connect(lambda: self.cancel_clicked.emit())
        self.allow_btn.clicked.connect(self._on_allow_clicked)
        self.allow_btn.installEventFilter(self)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.allow_btn)
        lay.addLayout(btns)
        self._apply_armed_state(False)

    # -- arming guard -----------------------------------------------------
    def set_arm_delay(self, delay_ms: int | None) -> None:
        try:
            self._arm_delay_ms = max(0, int(self.ARM_DELAY_MS if delay_ms is None else delay_ms))
        except (TypeError, ValueError):
            self._arm_delay_ms = int(self.ARM_DELAY_MS)

    def arm_delay_ms(self) -> int:
        return int(self._arm_delay_ms)

    def begin_arming(self, delay_ms: int | None = None) -> None:
        """(Re)start the guard window for a newly shown confirmation."""
        try:
            delay = self._arm_delay_ms if delay_ms is None else max(0, int(delay_ms))
        except (TypeError, ValueError):
            delay = int(self._arm_delay_ms)
        self._arm_timer.stop()
        self._arm_deadline = time.monotonic() + (delay / 1000.0)
        if delay <= 0:
            self._apply_armed_state(True)
        else:
            self._apply_armed_state(False)
            self._arm_timer.start()

    def disarm(self) -> None:
        """Stop arming and leave Allow unarmed (hidden/closed prompt)."""
        self._arm_timer.stop()
        self._arm_deadline = 0.0
        self._apply_armed_state(False)

    def _apply_armed_state(self, armed: bool) -> None:
        self._armed = bool(armed)
        if self.allow_btn is None:
            return
        self.allow_btn.setEnabled(self._armed)
        if self._armed:
            self._arm_timer.stop()
            tip = (
                "High-risk action: click Allow explicitly"
                if self.high_risk
                else "Approve and run this action"
            )
            self.allow_btn.setToolTip(tip)
            self.allow_btn.setAccessibleName("Allow")
        else:
            self.allow_btn.setToolTip(
                "Review the action — Allow unlocks in a moment"
            )
            self.allow_btn.setAccessibleName("Allow (arming)")

    def _check_armed(self) -> None:
        if self._armed:
            self._arm_timer.stop()
            return
        if time.monotonic() >= self._arm_deadline:
            self._apply_armed_state(True)

    def is_armed(self) -> bool:
        if not self._armed:
            self._check_armed()
        return bool(self._armed)

    def arm_remaining_ms(self) -> int:
        if self._armed:
            return 0
        remaining = self._arm_deadline - time.monotonic()
        return max(0, int(math.ceil(remaining * 1000.0)))

    def _on_allow_clicked(self) -> None:
        if not self.is_armed():
            return
        self.allow_clicked.emit()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.allow_btn:
            etype = event.type()
            if etype in (
                QEvent.Type.MouseButtonPress,
                QEvent.Type.MouseButtonRelease,
                QEvent.Type.MouseButtonDblClick,
            ):
                if not self.is_armed():
                    return True
            elif etype == QEvent.Type.KeyPress:
                # Ignore stray keys (Space/Return/typing) until armed.
                if not self.is_armed():
                    return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.cancel_clicked.emit()
            event.accept()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            if self.is_armed():
                self.allow_clicked.emit()
            event.accept()
            return
        # Typing during arming (and on the card itself) never activates Allow.
        event.accept()

    def set_content(self, cmd_text: str, reason: str, *, high_risk: bool = False) -> None:
        cmd = str(cmd_text or "").strip()
        self.cmd.setText(cmd if cmd else "(no command)")
        self.cmd.setVisible(True)
        reason = str(reason or "").strip()
        self.reason.setText(reason)
        self.reason.setVisible(bool(reason))
        self.high_risk = bool(high_risk)
        self.begin_arming()

    def set_remaining(self, seconds: int) -> None:
        self.countdown.setText(f"Auto-decline in {max(0, int(seconds))}s")

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        rect = QRectF(0.75, 0.75, w - 1.5, h - 1.5)
        path = QPainterPath()
        path.addRoundedRect(rect, 16.0, 16.0)
        # soft amber glow around the card
        for i in (2, 1):
            gp = QPainterPath()
            gp.addRoundedRect(rect.adjusted(-i * 0.8, -i * 0.8, i * 0.8, i * 0.8), 16.0 + i, 16.0 + i)
            p.fillPath(gp, QColor(255, 176, 46, 12 if i == 1 else 7))
        grad = QLinearGradient(0.0, rect.top(), 0.0, rect.bottom())
        grad.setColorAt(0.0, QColor(76, 51, 19, 238))
        grad.setColorAt(0.45, QColor(55, 39, 20, 240))
        grad.setColorAt(1.0, QColor(36, 28, 18, 242))
        p.fillPath(path, grad)
        p.save()
        p.setClipPath(path)
        glow = QRadialGradient(QPointF(rect.left() + 28.0, rect.top()), rect.width() * 0.5)
        glow.setColorAt(0.0, QColor(255, 176, 46, 34))
        glow.setColorAt(1.0, QColor(255, 176, 46, 0))
        p.fillRect(rect, QBrush(glow))
        sheen = QLinearGradient(rect.left(), 0.0, rect.right(), 0.0)
        sheen.setColorAt(0.0, QColor(255, 220, 160, 0))
        sheen.setColorAt(0.2, QColor(255, 220, 160, 64))
        sheen.setColorAt(0.8, QColor(255, 220, 160, 64))
        sheen.setColorAt(1.0, QColor(255, 220, 160, 0))
        p.fillRect(QRectF(rect.left(), rect.top() + 0.6, rect.width(), 1.2), sheen)
        p.restore()
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(_c(AMBER, 138), 1.2))
        p.drawPath(path)
        p.end()


class InfoCard(QWidget):
    """Read-only key/value rows inside a subtle rounded card."""

    def __init__(self, rows: list[tuple[str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(8)
        for left, right in rows:
            row = QHBoxLayout()
            row.setSpacing(12)
            l = QLabel(left, self)
            _style_label(l, MUTED, 10, QFont.Weight.Normal)
            r = QLabel(right, self)
            _style_label(r, QColor("#d5d9e6"), 10, QFont.Weight.DemiBold)
            r.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            l.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            row.addWidget(l)
            row.addWidget(r)
            lay.addLayout(row)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 13.0, 13.0)
        p.fillPath(path, QColor(255, 255, 255, 7))
        p.setPen(QPen(QColor(255, 255, 255, 18), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.end()


# ---------------------------------------------------------------------------
# Settings dialog
# ---------------------------------------------------------------------------
class SettingsDialog(QDialog):
    """Dark-glass settings: custom instructions, speed, voice mode, info."""

    settings_changed = Signal(dict)
    quit_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AirDrive Settings")
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setModal(False)
        self.setFixedWidth(DIALOG_CARD_W + 2 * DIALOG_SHADOW)
        self._drag_offset: QPoint | None = None
        self._capture_hidden = False
        self._capture_timer = QTimer(self)
        self._capture_timer.setInterval(5000)
        self._capture_timer.timeout.connect(self._apply_capture_exclusion)

        m = DIALOG_SHADOW
        root = QVBoxLayout(self)
        root.setContentsMargins(m + 26, m + 22, m + 26, m + 22)
        root.setSpacing(14)

        # header
        header = QHBoxLayout()
        header.setSpacing(10)
        header.addWidget(MiniMark(24, self), 0, Qt.AlignmentFlag.AlignVCenter)
        title = QLabel("Settings", self)
        _style_label(title, INK, 15, QFont.Weight.Bold)
        header.addWidget(title, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addStretch(1)
        self.close_btn = VectorButton("close", 28, self, tooltip="Close")
        self.close_btn.clicked.connect(lambda: self.reject())
        header.addWidget(self.close_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(header)

        subtitle = QLabel(
            "Tune how AirDrive listens, plans and acts on this PC.", self
        )
        _style_label(subtitle, MUTED, 10, QFont.Weight.Normal, wrap=True)
        root.addWidget(subtitle)

        # custom instructions
        cap1 = self._caption("CUSTOM INSTRUCTIONS")
        root.addWidget(cap1)
        self.instructions = QPlainTextEdit(self)
        self.instructions.setFont(_ui_font(10, QFont.Weight.Normal))
        self.instructions.setPlaceholderText(
            "e.g. Prefer Chrome. Ask before sending email or making payments. "
            "Keep answers short and concrete."
        )
        self.instructions.setFixedHeight(106)
        self.instructions.setTabChangesFocus(True)
        pal = self.instructions.palette()
        pal.setColor(QPalette.ColorRole.PlaceholderText, QColor("#6e7388"))
        pal.setColor(QPalette.ColorRole.Text, INK)
        self.instructions.setPalette(pal)
        self.instructions.setStyleSheet(
            "QPlainTextEdit { background-color: rgba(255,255,255,10); "
            "border: 1px solid rgba(255,255,255,26); border-radius: 12px; "
            "padding: 9px 11px; color: #f3f5fa; "
            "selection-background-color: rgba(255,122,69,120); selection-color: #ffffff; }"
            "QPlainTextEdit:focus { border: 1px solid rgba(255,122,69,160); "
            "background-color: rgba(255,255,255,13); }"
        )
        root.addWidget(self.instructions)

        # two columns: action speed + voice mode
        cols = QHBoxLayout()
        cols.setSpacing(14)
        col1 = QVBoxLayout()
        col1.setSpacing(6)
        col1.addWidget(self._caption("ACTION SPEED"))
        self.speed_combo = GlassCombo(
            [("Deliberate", "deliberate"), ("Balanced", "balanced"), ("Fast", "fast")], self
        )
        col1.addWidget(self.speed_combo)
        col2 = QVBoxLayout()
        col2.setSpacing(6)
        col2.addWidget(self._caption("VOICE MODE"))
        self.voice_combo = GlassCombo(
            [("Voice + typing", "voice"), ("Typing only", "typing")], self
        )
        col2.addWidget(self.voice_combo)
        cols.addLayout(col1, 1)
        cols.addLayout(col2, 1)
        root.addLayout(cols)

        # talk mode: auto-talk (continuous hands-free) vs push-to-talk
        root.addWidget(self._caption("TALK MODE"))
        self.talk_combo = GlassCombo(
            [
                ("Auto-talk — always listening (hands-free)", "auto"),
                ("Push-to-talk — hold Ctrl + Alt + Space", "ptt"),
            ],
            self,
        )
        root.addWidget(self.talk_combo)

        # speech-to-text model (fully local; switching reloads the local server)
        root.addWidget(self._caption("SPEECH-TO-TEXT MODEL (LOCAL)"))
        self.stt_combo = GlassCombo(
            [
                ("Cohere Transcribe 2.0 · full 2B, most accurate", "cohere"),
                ("NVIDIA Parakeet TDT 0.6B v2 · fastest, lightest", "parakeet"),
                ("GigaAM-v4 RNN-T · RU + EN, light int8", "gigaam"),
                ("MiMo v2.6 Pro · cloud via OpenCode Go, auto RU/EN", "mimo"),
            ],
            self,
        )
        root.addWidget(self.stt_combo)

        # LLM planner (OpenCode Go): model + reasoning effort, side by side
        # (keeps the dialog shorter than the 864px logical screen height).
        llm_cols = QHBoxLayout()
        llm_cols.setSpacing(14)
        llm_model_col = QVBoxLayout()
        llm_model_col.setSpacing(6)
        llm_model_col.addWidget(self._caption("LLM MODEL (PLANNER)"))
        self.model_combo = GlassCombo(planner_model_choices(), self)
        llm_model_col.addWidget(self.model_combo)
        llm_effort_col = QVBoxLayout()
        llm_effort_col.setSpacing(6)
        llm_effort_col.addWidget(self._caption("REASONING EFFORT"))
        self.effort_combo = GlassCombo(effort_choices(DEFAULT_PLANNER_MODEL), self)
        llm_effort_col.addWidget(self.effort_combo)
        llm_cols.addLayout(llm_model_col, 3)
        llm_cols.addLayout(llm_effort_col, 2)
        root.addLayout(llm_cols)
        self.model_combo.currentIndexChanged.connect(self._sync_effort_choices)

        # read-only info
        root.addWidget(
            InfoCard(
                [
                    ("Hotkey (panel)", "Ctrl + Space"),
                    ("Push-to-talk", "Hold Ctrl + Alt + Space"),
                    ("Toggle voice", "Ctrl + D"),
                    ("Speech recognition", "On-device — audio stays on this PC"),
                ],
                self,
            )
        )

        # buttons
        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.quit_btn = PillButton("Quit AirDrive", "quit", height=36, font_size=10,
                                   min_width=118, parent=self)
        self.cancel_btn = PillButton("Cancel", "ghost", height=36, font_size=10,
                                     min_width=88, parent=self)
        self.save_btn = PillButton("Save", "accent", height=36, font_size=10,
                                   min_width=98, parent=self)
        self.quit_btn.clicked.connect(lambda: self.quit_requested.emit())
        self.cancel_btn.clicked.connect(lambda: self.reject())
        self.save_btn.clicked.connect(self._on_save)
        btns.addWidget(self.quit_btn)
        btns.addStretch(1)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.save_btn)
        root.addLayout(btns)

        self._fit()

    def _sync_effort_choices(self) -> None:
        """Refill the effort combo for the selected planner model.

        Keeps the current effort when the new model supports it ("" = model
        default is always allowed); otherwise falls back to the model default.
        """
        if not hasattr(self, "effort_combo"):
            return
        model = self.model_combo.value() or DEFAULT_PLANNER_MODEL
        prev = self.effort_combo.value()
        opts = effort_choices(model)
        allowed = {v for _, v in opts}
        want = prev if prev in allowed else normalize_effort(model, prev)
        self.effort_combo.blockSignals(True)
        self.effort_combo.clear()
        for label, val in opts:
            self.effort_combo.addItem(label, val)
        self.effort_combo.set_value(want)
        self.effort_combo.blockSignals(False)

    def _caption(self, text: str) -> QLabel:
        label = QLabel(text, self)
        label.setFont(_ui_font(8, QFont.Weight.Bold))
        f = label.font()
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.9)
        label.setFont(f)
        label.setStyleSheet("color: #8c92a7; background: transparent; border: none;")
        return label

    def _fit(self) -> None:
        self.ensurePolished()
        lay = self.layout()
        if lay is not None:
            lay.invalidate()
            lay.activate()
            h = 0
            if lay.hasHeightForWidth():
                h = lay.totalHeightForWidth(self.width())
            if h <= 0:
                h = lay.sizeHint().height()
            if h > 0:
                self.setFixedHeight(int(math.ceil(h)))

    # -- data -------------------------------------------------------------
    def settings(self) -> dict[str, str]:
        return {
            "custom_instructions": self.instructions.toPlainText().strip(),
            "action_speed": self.speed_combo.value() or "balanced",
            "voice_mode": self.voice_combo.value() or "voice",
            "talk_mode": self.talk_combo.value() or "auto",
            "stt_model": self.stt_combo.value() or "cohere",
            "planner_model": self.model_combo.value() or DEFAULT_PLANNER_MODEL,
            "reasoning_effort": self.effort_combo.value(),
        }

    def set_settings(self, settings: dict[str, Any] | None) -> None:
        s = dict(settings or {})
        if "custom_instructions" in s:
            self.instructions.setPlainText(str(s.get("custom_instructions") or ""))
        if "action_speed" in s:
            self.speed_combo.set_value(_norm_speed(s.get("action_speed")))
        if "voice_mode" in s:
            self.voice_combo.set_value(_norm_voice_mode(s.get("voice_mode")))
        if "talk_mode" in s:
            self.talk_combo.set_value(_norm_talk_mode(s.get("talk_mode")))
        if "stt_model" in s:
            self.stt_combo.set_value(_norm_stt_model(s.get("stt_model")))
        if "planner_model" in s:
            self.model_combo.blockSignals(True)
            self.model_combo.set_value(normalize_planner_model(s.get("planner_model")))
            self.model_combo.blockSignals(False)
            self._sync_effort_choices()
        if "reasoning_effort" in s:
            model = self.model_combo.value() or DEFAULT_PLANNER_MODEL
            self.effort_combo.set_value(normalize_effort(model, s.get("reasoning_effort")))

    def _on_save(self) -> None:
        data = self.settings()
        self.settings_changed.emit(data)
        self.accept()

    # -- window behaviour -------------------------------------------------
    def showEvent(self, event) -> None:  # noqa: N802
        self._fit()
        super().showEvent(event)
        self._apply_capture_exclusion()
        QTimer.singleShot(0, self._apply_capture_exclusion)
        self._capture_timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._capture_timer.stop()
        super().hideEvent(event)

    def set_capture_hidden(self, hidden: bool) -> None:
        """Force capture exclusion on/off (bypasses the env gate when on)."""
        self._capture_hidden = bool(hidden)
        self._apply_capture_exclusion()

    def _apply_capture_exclusion(self) -> None:
        try:
            theme.sync_widget_capture_exclusion(self, forced=self._capture_hidden)
        except Exception:
            pass

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        m = DIALOG_SHADOW
        card = QRectF(self.rect()).adjusted(m, m, -m, -m)
        _paint_shadow(p, card, DIALOG_RADIUS, layers=9, offset_y=2.5)
        _paint_glass_rect(
            p,
            card,
            DIALOG_RADIUS,
            top=QColor(28, 30, 43, 248),
            bottom=QColor(13, 14, 21, 250),
            border=QColor(255, 255, 255, 40),
            warm_glow=18,
            violet_glow=16,
        )
        p.end()


# ---------------------------------------------------------------------------
# Orb
# ---------------------------------------------------------------------------
_ORB_STATE_ALIASES = {
    "ready": "idle",
    "idle": "idle",
    "listen": "listening",
    "listening": "listening",
    "think": "thinking",
    "thinking": "thinking",
    "plan": "thinking",
    "planning": "thinking",
    "processing": "processing",
    "process": "processing",
    "transcribing": "processing",
    "stt": "processing",
    "working": "working",
    "work": "working",
    "acting": "working",
    "done": "done",
    "success": "done",
    "complete": "done",
    "error": "error",
    "failed": "error",
    "stopped": "idle",
    "stop": "idle",
}


class OrbWindow(QWidget):
    """152x152 frameless, translucent, always-on-top aurora orb (2x design)."""

    toggle_panel = Signal()
    open_panel = Signal()
    open_settings = Signal()
    hide_orb = Signal()
    quit_requested = Signal()
    moved = Signal(int, int)

    SIZE = 152
    BASE = 76.0
    RADIUS = 24.5
    TRANSITION_S = 0.45

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AirDrive")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._state = "idle"
        self._prev_state: str | None = None
        self._prev_age = 0.0
        self._prev_done_env = 0.0
        self._transition = 1.0
        self._t = 0.0
        self._state_age = 0.0
        self._last_tick = time.monotonic()
        self._preview_time: float | None = None
        self._preview_level: float | None = None
        self._flash_gen = 0
        self._reduced_motion = False
        # Smoothed real microphone level for the listening fluid reaction.
        self._level = 0.0
        self._level_target = 0.0
        self._level_at = -1e9

        self._press_global: QPoint | None = None
        self._press_win: QPoint | None = None
        self._dragging = False
        self._menu_guard_until = 0.0

        self._anim = QTimer(self)
        self._anim.setInterval(33)
        self._anim.timeout.connect(self._tick)
        self._level_decay = QTimer(self)
        self._level_decay.setSingleShot(True)
        self._level_decay.timeout.connect(self._decay_stale_level)
        self._capture_hidden = False
        self._capture_timer = QTimer(self)
        self._capture_timer.setInterval(5000)
        self._capture_timer.timeout.connect(self._apply_capture_exclusion)

        self._place_initial()

    # -- state / animation ------------------------------------------------
    def state(self) -> str:
        return self._state

    @property
    def reduced_motion(self) -> bool:
        return self._reduced_motion

    def set_reduced_motion(self, enabled: bool) -> None:
        """Freeze ambient motion and stop the 30fps repaint timer when enabled."""
        value = bool(enabled)
        self._reduced_motion = value
        if value:
            self._anim.stop()
            if self._prev_state is not None:
                self._prev_state = None
                self._prev_done_env = 0.0
                self._transition = 1.0
            if (time.monotonic() - self._level_at) > 0.16:
                self._level = 0.0
            else:
                self._level = self._level_target
            if self._level > 0.0:
                self._level_decay.start(170)
        else:
            self._level_decay.stop()
            self._last_tick = time.monotonic()
            if self.isVisible() and not self._anim.isActive():
                self._anim.start()
        self.update()

    def set_state(self, state: str) -> None:
        key = _ORB_STATE_ALIASES.get(str(state or "").strip().lower(), "idle")
        if key != self._state:
            if self._reduced_motion:
                # Reduced motion skips the dissolve transition; show the new
                # state's static frame immediately.
                self._prev_state = None
                self._prev_done_env = 0.0
                self._transition = 1.0
            else:
                self._prev_state = self._state
                self._prev_age = self._state_age
                self._prev_done_env = (
                    self._done_envelope(self._state_age)
                    if self._state == "done"
                    else 0.0
                )
                self._transition = 0.0
        self._state = key
        self._state_age = 0.0
        self._flash_gen += 1
        if key == "done":
            gen = self._flash_gen
            QTimer.singleShot(1900, lambda: self._finish_done_flash(gen))
        self.update()

    def _finish_done_flash(self, gen: int) -> None:
        if gen == self._flash_gen and self._state == "done":
            self.set_state("idle")

    def set_preview_time(
        self, t: float, state_age: float | None = None, level: float | None = None
    ) -> None:
        """Freeze the animation clock for deterministic preview renders."""
        self._preview_time = float(t)
        self._prev_state = None
        self._prev_age = 0.0
        self._prev_done_env = 0.0
        self._transition = 1.0
        if state_age is not None:
            self._state_age = float(state_age)
        if level is not None:
            try:
                lv = float(level)
                if lv != lv:
                    lv = 0.0
            except (TypeError, ValueError):
                lv = 0.0
            self._preview_level = max(0.0, min(1.0, lv))
        else:
            self._preview_level = None
        self.update()

    def set_level(self, level: float) -> None:
        """Feed a real microphone level (0..1) for the listening fluid motion."""
        try:
            value = float(level)
            if value != value:
                value = 0.0
        except (TypeError, ValueError):
            value = 0.0
        self._level_target = max(0.0, min(1.0, value))
        self._level_at = time.monotonic()
        if self._reduced_motion:
            # No animation timer: apply the real level directly and decay it
            # with a single shot once the microphone level goes stale.
            self._level = self._level_target
            self._level_decay.start(170)
            self.update()

    def _decay_stale_level(self) -> None:
        if not self._reduced_motion:
            return
        if (time.monotonic() - self._level_at) >= 0.16 and self._level != 0.0:
            self._level = 0.0
            self.update()

    def clear_level(self) -> None:
        self._level_target = 0.0
        self._level = 0.0
        self._level_at = -1e9
        self._preview_level = None
        self._level_decay.stop()
        self.update()

    def _place_initial(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        g = screen.availableGeometry()
        x = g.left() + (g.width() - self.SIZE) // 2
        y = g.top() + 18
        x = max(g.left(), min(x, g.right() - self.SIZE + 1))
        y = max(g.top(), min(y, g.bottom() - self.SIZE + 1))
        self.move(int(x), int(y))

    def _step_level(self, now: float) -> None:
        fresh = (now - self._level_at) <= 0.16
        target = self._level_target if fresh else 0.0
        coeff = 0.46 if target > self._level else 0.16
        self._level += (target - self._level) * coeff
        if self._level < 0.003 and target == 0.0:
            self._level = 0.0

    def _tick(self) -> None:
        now = time.monotonic()
        dt = max(0.0, min(0.1, now - self._last_tick))
        self._last_tick = now
        self._t += dt
        self._state_age += dt
        if self._prev_state is not None:
            self._transition = min(1.0, self._transition + dt / self.TRANSITION_S)
            if self._transition >= 1.0:
                self._prev_state = None
                self._prev_done_env = 0.0
        self._step_level(now)
        self.update()

    # -- capture exclusion ------------------------------------------------
    def set_capture_hidden(self, hidden: bool) -> None:
        """Force capture exclusion on/off (bypasses the env gate when on)."""
        self._capture_hidden = bool(hidden)
        self._apply_capture_exclusion()

    def _apply_capture_exclusion(self) -> None:
        try:
            theme.sync_widget_capture_exclusion(self, forced=self._capture_hidden)
        except Exception:
            pass

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        now = time.monotonic()
        if (now - self._level_at) > 0.16:
            self._level_target = 0.0
            self._level = 0.0
            self._level_at = -1e9
        self._last_tick = now
        if not self._reduced_motion and not self._anim.isActive():
            self._anim.start()
        if not self._capture_timer.isActive():
            self._capture_timer.start()
        self._apply_capture_exclusion()
        QTimer.singleShot(0, self._apply_capture_exclusion)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._anim.stop()
        self._level_decay.stop()
        self._capture_timer.stop()
        super().hideEvent(event)

    # -- input ------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_global = event.globalPosition().toPoint()
            self._press_win = self.pos()
            self._dragging = False
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            if time.monotonic() >= self._menu_guard_until:
                self._show_context_menu(event.globalPosition().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if (
            self._press_global is not None
            and event.buttons() & Qt.MouseButton.LeftButton
        ):
            delta = event.globalPosition().toPoint() - self._press_global
            if not self._dragging and delta.manhattanLength() >= 4:
                self._dragging = True
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            if self._dragging:
                target = self._press_win + delta
                screen = QGuiApplication.screenAt(target + QPoint(self.SIZE // 2, self.SIZE // 2))
                if screen is None:
                    screen = QGuiApplication.primaryScreen()
                if screen is not None:
                    g = screen.availableGeometry()
                    target.setX(max(g.left(), min(target.x(), g.right() - self.SIZE + 1)))
                    target.setY(max(g.top(), min(target.y(), g.bottom() - self.SIZE + 1)))
                self.move(target)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._press_global is not None:
            was_drag = self._dragging
            self._press_global = None
            self._press_win = None
            self._dragging = False
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            if was_drag:
                self.moved.emit(int(self.x()), int(self.y()))
            else:
                self.toggle_panel.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802
        # Right-clicks can arrive through mousePressEvent or contextMenuEvent
        # depending on platform; the guard keeps the menu from opening twice.
        if time.monotonic() >= self._menu_guard_until:
            self._show_context_menu(event.globalPos())
        event.accept()

    def _show_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #fbfaf8; color: #1b1c20; "
            "border: 1px solid rgba(27,28,32,32); border-radius: 10px; padding: 6px; }"
            "QMenu::item { padding: 7px 20px 7px 14px; border-radius: 6px; }"
            "QMenu::item:selected { background-color: rgba(255,106,61,30); color: #1b1c20; }"
            "QMenu::separator { height: 1px; background: rgba(27,28,32,20); "
            "margin: 5px 8px; }"
        )
        act_open = QAction("Open panel", menu)
        act_open.triggered.connect(lambda *_: self.open_panel.emit())
        menu.addAction(act_open)
        act_settings = QAction("Settings…", menu)
        act_settings.triggered.connect(lambda *_: self.open_settings.emit())
        menu.addAction(act_settings)
        menu.addSeparator()
        act_hide = QAction("Hide orb", menu)
        act_hide.triggered.connect(lambda *_: self.hide_orb.emit())
        menu.addAction(act_hide)
        act_quit = QAction("Quit AirDrive", menu)
        act_quit.triggered.connect(lambda *_: self.quit_requested.emit())
        menu.addAction(act_quit)
        self._menu_guard_until = time.monotonic() + 0.25
        menu.exec(global_pos)
        self._menu_guard_until = time.monotonic() + 0.25

    # -- painting ---------------------------------------------------------
    def _done_envelope(self, age: float) -> float:
        if age <= 0.0:
            return 0.0
        if age < 0.18:
            t = age / 0.18
            return t * t * (3.0 - 2.0 * t)
        if age < 1.32:
            return 1.0
        if age < 1.86:
            t = (age - 1.32) / 0.54
            return max(0.0, 1.0 - t * t * (3.0 - 2.0 * t))
        return 0.0

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        # All orb art is authored in a 76px logical square; scale the whole
        # painter so the 152px window is exactly 2x sharper at every state.
        p.scale(self.SIZE / self.BASE, self.SIZE / self.BASE)
        cx = cy = self.BASE / 2.0
        R = self.RADIUS
        state = self._state
        t = self._preview_time if self._preview_time is not None else self._t
        age = self._state_age
        if self._reduced_motion and state == "done" and age <= 0.0:
            age = 0.6
        if self._preview_time is not None and self._preview_level is not None:
            level = self._preview_level
        else:
            level = self._level
        done_env = self._done_envelope(age) if state == "done" else 0.0
        prev = self._prev_state
        if prev is not None and self._transition < 1.0:
            # Fluid state change: paint the previous liquid fully, then dissolve
            # the new state over it with smoothstep opacity.
            _paint_fluid_orb(
                p,
                state=prev,
                t=t,
                age=self._prev_age,
                level=level,
                cx=cx,
                cy=cy,
                R=R,
                done_env=self._prev_done_env,
                reduced_motion=self._reduced_motion,
            )
            k = max(0.0, min(1.0, self._transition))
            blend = k * k * (3.0 - 2.0 * k)
            if blend > 0.0:
                p.save()
                p.setOpacity(blend)
                _paint_fluid_orb(
                    p,
                    state=state,
                    t=t,
                    age=age,
                    level=level,
                    cx=cx,
                    cy=cy,
                    R=R,
                    done_env=done_env,
                    reduced_motion=self._reduced_motion,
                )
                p.restore()
        else:
            _paint_fluid_orb(
                p,
                state=state,
                t=t,
                age=age,
                level=level,
                cx=cx,
                cy=cy,
                R=R,
                done_env=done_env,
                reduced_motion=self._reduced_motion,
            )
        p.end()


# ---------------------------------------------------------------------------
# Ask panel
# ---------------------------------------------------------------------------
_PANEL_STATE_ALIASES = {
    "ready": "idle",
    "idle": "idle",
    "listen": "listening",
    "listening": "listening",
    "think": "thinking",
    "thinking": "thinking",
    "plan": "thinking",
    "planning": "thinking",
    "processing": "processing",
    "process": "processing",
    "transcribing": "processing",
    "stt": "processing",
    "working": "working",
    "work": "working",
    "acting": "working",
    "done": "done",
    "success": "done",
    "complete": "done",
    "stopped": "stopped",
    "stop": "stopped",
    "cancelled": "stopped",
    "canceled": "stopped",
    "error": "error",
    "failed": "error",
}

_PANEL_STATE_INFO = {
    "idle": ("Ready", ACCENT, False),
    "listening": ("Listening…", CYAN, True),
    "thinking": ("Thinking…", AMBER, True),
    "processing": ("Processing…", CYAN, True),
    "working": ("Working…", ACCENT_HI, True),
    "done": ("Done", GREEN, False),
    "stopped": ("Stopped", MUTED, False),
    "error": ("Error", RED, True),
}


class AskPanel(QWidget):
    """560px dark-glass panel: header, transcript, ask row, task, confirm."""

    submitted = Signal(str)
    stop_clicked = Signal()
    mute_toggled = Signal(bool)          # True = muted
    voice_mode_changed = Signal(str)     # 'voice' | 'typing'
    mode_changed = Signal(str)           # 'drive' | 'dry-run' | 'guide'
    confirm_reply = Signal(bool)         # True = Allow, False = Cancel
    settings_requested = Signal()
    quit_requested = Signal()
    hidden = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AirDrive")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFixedWidth(PANEL_CARD_W + 2 * PANEL_SHADOW)

        self._state = "idle"
        self._detail = ""
        self._elapsed = 0
        self._task = ""
        self._steps: list[dict[str, Any]] = []
        self._transcript_kind = ""
        self._transcript_text = ""
        self._muted = False
        self._voice_mode = "voice"
        self._talk_mode = "auto"
        self._mode = "drive"
        self._settings: dict[str, Any] = {}
        self._orb_rect: QRect | None = None

        self._confirm_active = False
        self._confirm_end = 0.0
        self._confirm_last_int: int | None = None
        self._return_focus_hwnd = 0

        self._error_notice_active = False

        self._capture_hidden = False
        self._capture_timer = QTimer(self)
        self._capture_timer.setInterval(5000)
        self._capture_timer.timeout.connect(self._apply_capture_exclusion)

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(50)
        self._pulse_timer.timeout.connect(self._on_pulse_tick)

        self._confirm_timer = QTimer(self)
        self._confirm_timer.setInterval(100)
        self._confirm_timer.timeout.connect(self._tick_confirm)

        self._error_timer = QTimer(self)
        self._error_timer.setSingleShot(True)
        self._error_timer.setInterval(4500)
        self._error_timer.timeout.connect(self._on_error_timeout)

        self._build_ui()
        self._apply_header()
        self._sync_task_visibility()
        self._update_send_enabled()
        self._relayout()

    # -- construction -----------------------------------------------------
    def _build_ui(self) -> None:
        m = PANEL_SHADOW
        root = QVBoxLayout(self)
        root.setContentsMargins(m + 22, m + 17, m + 22, m + 19)
        root.setSpacing(12)

        # 1. header
        header = QHBoxLayout()
        header.setSpacing(7)
        self.status_dot = StatusDot(self)
        self.status_label = QLabel("Ready", self)
        _style_label(self.status_label, INK, 11, QFont.Weight.DemiBold)
        self.status_label.setMinimumWidth(88)
        self.elapsed_label = QLabel("00:00", self)
        _style_label(self.elapsed_label, MUTED, 9, QFont.Weight.DemiBold,
                     font=_mono_font(9, QFont.Weight.Normal))
        self.elapsed_label.setMinimumWidth(34)

        self.segmented = SegmentedControl(self)
        self.stop_btn = PillButton("Stop", "danger", "stop", height=26, font_size=9,
                                   min_width=62, parent=self)
        self.stop_btn.setToolTip("Stop the current task")
        self.stop_btn.setEnabled(False)
        self.settings_btn = VectorButton("gear", 28, self, tooltip="Settings")
        self.quit_btn = VectorButton("power", 28, self, tooltip="Quit AirDrive")
        self.quit_btn.setAccessibleName("Quit AirDrive")
        self.close_btn = VectorButton("close", 28, self, tooltip="Hide panel (Ctrl+Space)")
        self.close_btn.setAccessibleName("Hide panel")

        header.addWidget(self.status_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.status_label, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.elapsed_label, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addStretch(1)
        header.addWidget(self.segmented, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addSpacing(2)
        header.addWidget(self.stop_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.settings_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.quit_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.close_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(header)

        # 2. transcript
        self.transcript_line = TranscriptLine(self)
        self.transcript_line.setVisible(False)
        root.addWidget(self.transcript_line)

        # transient error notice
        self.notice = QLabel("", self)
        _style_label(self.notice, QColor("#ffc2bc"), 10, QFont.Weight.Normal, wrap=True)
        self.notice.setStyleSheet(
            "QLabel { background-color: rgba(255,95,87,28); "
            "border: 1px solid rgba(255,95,87,70); border-radius: 10px; "
            "padding: 8px 12px; color: #ffc2bc; }"
        )
        self.notice.setVisible(False)
        root.addWidget(self.notice)

        # 3. ask row
        self.ask_box = AskBox(self)
        self.entry = self.ask_box.entry
        self.entry.installEventFilter(self)
        self.entry.textChanged.connect(self._update_send_enabled)
        self.entry.returnPressed.connect(self._submit)
        self.ask_box.send_btn.clicked.connect(self._submit)
        self.ask_box.mic_btn.clicked.connect(self._on_mic_clicked)
        self.ask_box.voice_btn.clicked.connect(self._on_voice_clicked)
        root.addWidget(self.ask_box)

        # 4. hint (shown when there is no task or steps)
        self.hint = QLabel(
            "Speak anytime or type a request. Mid-task speech steers it.", self
        )
        _style_label(self.hint, MUTED, 10, QFont.Weight.Normal, wrap=True)
        self.hint.setContentsMargins(2, 2, 2, 2)
        root.addWidget(self.hint)

        self.task_card = TaskCard(self)
        self.task_card.setVisible(False)
        root.addWidget(self.task_card)

        # 5. confirm card
        self.confirm_card = ConfirmCard(self)
        self.confirm_card.cancel_clicked.connect(lambda: self._reply_confirm(False))
        self.confirm_card.allow_clicked.connect(lambda: self._reply_confirm(True))
        self.confirm_card.setVisible(False)
        root.addWidget(self.confirm_card)

        # header actions
        self.stop_btn.clicked.connect(lambda: self.stop_clicked.emit())
        self.settings_btn.clicked.connect(lambda: self.settings_requested.emit())
        self.quit_btn.clicked.connect(lambda: self.quit_requested.emit())
        self.close_btn.clicked.connect(lambda: self.hide_panel())
        self.segmented.mode_changed.connect(self._on_mode_changed)

        self.set_muted(False)
        self.set_voice_mode("voice")

    # -- layout -----------------------------------------------------------
    def _relayout(self) -> None:
        self.ensurePolished()
        lay = self.layout()
        h = 0
        if lay is not None:
            # The TaskCard's wrapped title makes the panel layout use
            # heightForWidth, which allocated the card 20-56px less than its
            # own content and clipped the last step rows. Pin the card to its
            # content height first, then size the panel from the layout.
            if self.task_card.isVisible():
                # Exact height from wrapped-title heightForWidth + step rows.
                content_w = max(120, self.width() - 2 * (PANEL_SHADOW + 22))
                self.task_card._recalc_height(content_w)
            lay.invalidate()
            lay.activate()
            h_hfw = int(lay.totalHeightForWidth(self.width())) if lay.hasHeightForWidth() else 0
            h_hint = int(lay.sizeHint().height())
            h = max(h_hfw, h_hint)
        if h <= 0:
            h = int(self.sizeHint().height())
        h = max(h, 120)
        self.setFixedHeight(h)
        if self._orb_rect is not None:
            self.reposition_under(self._orb_rect)

    def set_capture_hidden(self, hidden: bool) -> None:
        """Force capture exclusion on/off (bypasses the env gate when on)."""
        self._capture_hidden = bool(hidden)
        self._apply_capture_exclusion()

    def _apply_capture_exclusion(self) -> None:
        try:
            theme.sync_widget_capture_exclusion(self, forced=self._capture_hidden)
        except Exception:
            pass

    def _handle_confirm_key(self, event) -> bool:
        """Route keys while a confirmation is open; never let them leak."""
        if not self._confirm_active:
            return False
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self._reply_confirm(False)
            event.accept()
            return True
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            if self.confirm_card.is_armed():
                self._reply_confirm(True)
            event.accept()
            return True
        # Typing/other keys during the confirm window are ignored (and never
        # reach the ask entry or a submit).
        event.accept()
        return True

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if self._handle_confirm_key(event):
            return
        super().keyPressEvent(event)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.entry:
            if self._confirm_active and event.type() == QEvent.Type.KeyPress:
                self._handle_confirm_key(event)
                return True
            if event.type() == QEvent.Type.FocusIn:
                self.ask_box.set_focused(True)
            elif event.type() == QEvent.Type.FocusOut:
                self.ask_box.set_focused(False)
        return super().eventFilter(obj, event)

    # -- public state API -------------------------------------------------
    def set_state(self, state: str, detail: str = "") -> None:
        was_notice = self._error_notice_active or self.notice.isVisible()
        self._error_timer.stop()
        self._error_notice_active = False
        self.notice.setVisible(False)
        norm = _PANEL_STATE_ALIASES.get(str(state or "").strip().lower(), "idle")
        self._state = norm
        self._detail = str(detail or "")
        self._apply_header()
        if was_notice:
            self._relayout()

    def set_task(self, text: str) -> None:
        self._task = str(text or "").strip()
        self.task_card.set_title(self._task)
        self._sync_task_visibility()
        self._relayout()
        # Newly shown/wrapped widgets settle one event-loop tick later.
        QTimer.singleShot(0, self._relayout)

    def set_steps(self, steps: list[dict[str, Any]] | None) -> None:
        clean: list[dict[str, Any]] = []
        for s in steps or []:
            if not isinstance(s, dict):
                continue
            dur = s.get("dur", None)
            if dur is not None:
                try:
                    dur = float(dur)
                except (TypeError, ValueError):
                    dur = None
            clean.append(
                {
                    "icon": str(s.get("icon", "") or ""),
                    "label": str(s.get("label", "") or ""),
                    "done": bool(s.get("done", False)),
                    "dur": dur,
                }
            )
            if len(clean) >= 6:
                break
        self._steps = clean
        self.task_card.set_steps(clean)
        self._sync_task_visibility()
        self._relayout()
        QTimer.singleShot(0, self._relayout)

    def set_elapsed(self, seconds: float) -> None:
        try:
            total = int(max(0.0, float(seconds)))
        except (TypeError, ValueError):
            total = 0
        self._elapsed = total
        self.elapsed_label.setText(f"{total // 60:02d}:{total % 60:02d}")

    def set_transcript(self, kind: str, text: str) -> None:
        text = " ".join(str(text or "").split())
        if not text:
            self._transcript_kind = ""
            self._transcript_text = ""
            self.transcript_line.set_content("", "")
            self.transcript_line.setVisible(False)
        else:
            self._transcript_kind = str(kind or "intent").strip().lower()
            self._transcript_text = text
            self.transcript_line.set_content(self._transcript_kind, text)
            self.transcript_line.setVisible(True)
        self._relayout()

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        btn = self.ask_box.mic_btn
        if self._muted:
            btn.set_kind("mic_off")
            btn.set_active(False)
            btn.set_icon_color(MUTED)
            btn.setToolTip("Microphone muted — click to unmute")
        else:
            btn.set_kind("mic")
            btn.set_active(True)
            btn.set_icon_color(ACCENT_HI)
            if self._talk_mode == "ptt":
                btn.setToolTip("Microphone ready — hold Ctrl + Alt + Space to talk (click to disable)")
            else:
                btn.setToolTip("Microphone on — click to mute")

    def muted(self) -> bool:
        return self._muted

    def set_voice_mode(self, mode: str) -> None:
        mode = _norm_voice_mode(mode)
        self._voice_mode = mode
        btn = self.ask_box.voice_btn
        if mode == "voice":
            btn.setText("Voice")
            btn.setIcon("wave")
            btn.setActive(True)
            if self._talk_mode == "ptt":
                btn.setToolTip("Voice mode: push-to-talk (hold Ctrl + Alt + Space) — click for typing only")
            else:
                btn.setToolTip("Voice mode: speak anytime — click for typing only")
        else:
            btn.setText("Typing")
            btn.setIcon("keyboard")
            btn.setActive(False)
            btn.setToolTip("Typing only — click to enable voice")
        self._relayout()

    def voice_mode(self) -> str:
        return self._voice_mode

    def set_talk_mode(self, mode: str) -> None:
        self._talk_mode = _norm_talk_mode(mode)
        if self._talk_mode == "ptt":
            self.hint.setText(
                "Hold Ctrl + Alt + Space to talk, or type a request. Mid-task speech steers it."
            )
        else:
            self.hint.setText(
                "Speak anytime or type a request. Mid-task speech steers it."
            )
        if self.isVisible():
            self._relayout()
        # Refresh the mic + voice button tooltips for the new talk mode.
        self.set_muted(self._muted)
        self.set_voice_mode(self._voice_mode)

    def talk_mode(self) -> str:
        return self._talk_mode

    def set_mode(self, mode: str) -> None:
        norm = _norm_mode(mode)
        if norm is None:
            return
        self._mode = norm
        self.segmented.set_mode(norm)

    def mode(self) -> str:
        return self._mode

    def set_settings(self, settings: dict[str, Any] | None) -> None:
        data = copy.deepcopy(dict(settings or {}))
        self._settings.update(data)
        if "voice_mode" in data:
            self.set_voice_mode(_norm_voice_mode(data.get("voice_mode")))
        if "talk_mode" in data:
            self.set_talk_mode(_norm_talk_mode(data.get("talk_mode")))

    def settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._settings)

    # -- confirm API ------------------------------------------------------
    def show_confirm(self, cmd_text: str, reason: str, timeout_s: float) -> None:
        self._confirm_active = True
        self.confirm_card.set_content(cmd_text, reason)
        self.confirm_card.setVisible(True)
        try:
            timeout = max(0.0, float(timeout_s))
        except (TypeError, ValueError):
            timeout = 0.0
        self._confirm_last_int = None
        self._confirm_end = time.monotonic() + timeout
        self._set_confirm_remaining(timeout)
        if not self._confirm_timer.isActive():
            self._confirm_timer.start()
        self._relayout()
        self.show_panel()
        if self.isVisible():
            # Focus the card itself, not Allow: Cancel is always usable while
            # the card's Allow stays armed only after its guard delay.
            self.confirm_card.setFocus(Qt.FocusReason.OtherFocusReason)

    def close_confirm(self) -> None:
        was_visible = self.confirm_card.isVisible()
        self._confirm_timer.stop()
        self._confirm_active = False
        self.confirm_card.disarm()
        self.confirm_card.setVisible(False)
        if was_visible:
            self._relayout()
        # The confirm window was only shown so the user could answer it; once
        # it closes, hide the panel so the agent's next keystrokes go to the
        # target app, not to our prompt line.
        if self.isVisible():
            self.hide_panel()

    def confirm_active(self) -> bool:
        return self._confirm_active

    def _set_confirm_remaining(self, remaining: float) -> None:
        secs = max(0, int(math.ceil(remaining - 1e-9)))
        if secs != self._confirm_last_int:
            self._confirm_last_int = secs
            self.confirm_card.set_remaining(secs)

    def _tick_confirm(self) -> None:
        remaining = self._confirm_end - time.monotonic()
        if remaining <= 0.0:
            self._confirm_timer.stop()
            self._confirm_active = False
            self.confirm_card.disarm()
            self.confirm_card.setVisible(False)
            self._relayout()
            # Timeout: the agent continues, so never leave the panel focused
            # on top of the app it is about to type into.
            if self.isVisible():
                self.hide_panel()
            return
        self._set_confirm_remaining(remaining)

    def _reply_confirm(self, allow: bool) -> None:
        if not self._confirm_active:
            return
        if allow and not self.confirm_card.is_armed():
            return
        self._confirm_timer.stop()
        self._confirm_active = False
        self.confirm_card.disarm()
        self.confirm_card.setVisible(False)
        self._relayout()
        # Return focus to the user's app before the agent resumes typing.
        self.confirm_card.clearFocus()
        self.confirm_card.cancel_btn.clearFocus()
        self.hide_panel()
        self.confirm_reply.emit(bool(allow))

    # -- errors -----------------------------------------------------------
    def show_error(self, msg: str) -> None:
        msg = str(msg or "").strip()
        if not msg:
            return
        self._error_notice_active = True
        self.notice.setText(msg)
        self.notice.setVisible(True)
        self._error_timer.start()
        self._apply_header()
        self._relayout()
        self.show_panel(activate=False)

    def _on_error_timeout(self) -> None:
        if not self._error_notice_active:
            return
        self._error_notice_active = False
        self.notice.setVisible(False)
        self._apply_header()
        self._relayout()

    def _clear_error_notice(self) -> None:
        self._error_timer.stop()
        self._error_notice_active = False
        self.notice.setVisible(False)

    # -- panel visibility -------------------------------------------------
    def show_panel(self, *, activate: bool = True) -> None:
        self._relayout()
        if activate:
            # Remember the window that was focused before the panel took
            # focus, so hiding hands the keyboard back to the user's app.
            try:
                fg = theme.foreground_hwnd()
                if fg and theme.hwnd_pid(fg) != os.getpid():
                    self._return_focus_hwnd = fg
            except Exception:
                pass
            self.show()
            self.raise_()
            self.activateWindow()
        else:
            # Passive (error) notice: visible without stealing keyboard focus
            # from the app the agent is working in.
            prev = self.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            self.show()
            self.raise_()
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, prev)
        self._apply_capture_exclusion()
        QTimer.singleShot(0, self._apply_capture_exclusion)
        if not self._capture_timer.isActive():
            self._capture_timer.start()
        self._update_pulse_timer()
        if activate:
            QTimer.singleShot(0, self._focus_initial)

    def hide_panel(self) -> None:
        was_visible = self.isVisible()
        self.hide()
        self._capture_timer.stop()
        self._pulse_timer.stop()
        if was_visible:
            if self._return_focus_hwnd:
                try:
                    theme.restore_foreground(self._return_focus_hwnd)
                except Exception:
                    pass
                self._return_focus_hwnd = 0
            self.hidden.emit()

    def toggle_panel(self) -> None:
        if self.isVisible():
            self.hide_panel()
        else:
            self.recall()

    def recall(self) -> None:
        self.show_panel()
        self.raise_()
        self.activateWindow()
        if self._confirm_active:
            self.confirm_card.setFocus(Qt.FocusReason.ShortcutFocusReason)
        else:
            self.entry.setFocus(Qt.FocusReason.ShortcutFocusReason)
            self.entry.selectAll()

    def _focus_initial(self) -> None:
        if not self.isVisible():
            return
        if self._confirm_active:
            self.confirm_card.setFocus(Qt.FocusReason.OtherFocusReason)
        else:
            self.entry.setFocus(Qt.FocusReason.OtherFocusReason)

    def reposition_under(self, orb_geometry: Any) -> None:
        if orb_geometry is None:
            return
        if isinstance(orb_geometry, QWidget):
            rect = orb_geometry.frameGeometry()
        elif isinstance(orb_geometry, QRectF):
            rect = orb_geometry.toRect()
        elif isinstance(orb_geometry, QRect):
            rect = QRect(orb_geometry)
        else:
            rect = QRect(orb_geometry)
        self._orb_rect = QRect(rect)
        w, h = self.width(), self.height()
        x = rect.center().x() - w // 2
        # 12px gap between the orb's bottom and the visible card top.
        card_top = rect.bottom() + 1 + 12
        y = card_top - PANEL_SHADOW
        screen = QGuiApplication.screenAt(rect.center()) or QGuiApplication.primaryScreen()
        if screen is not None:
            g = screen.availableGeometry()
            x = max(g.left(), min(x, g.right() - w + 1))
            y = max(g.top(), min(y, g.bottom() - h + 1))
        self.move(int(x), int(y))

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._apply_capture_exclusion()
        QTimer.singleShot(0, self._apply_capture_exclusion)
        self._update_pulse_timer()
        if not self._capture_timer.isActive():
            self._capture_timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._capture_timer.stop()
        self._pulse_timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        event.ignore()
        self.hide_panel()

    # -- internal slots ---------------------------------------------------
    def _submit(self) -> None:
        if self._confirm_active:
            return
        text = self.entry.text().strip()
        if not text:
            return
        self.entry.clear()
        self._update_send_enabled()
        # Hide the prompt and hand keyboard focus back BEFORE the task
        # starts: the agent's keystrokes must go to the user's app, never to
        # AirDrive's own prompt line.
        self.entry.clearFocus()
        self.hide_panel()
        self.submitted.emit(text)

    def _update_send_enabled(self) -> None:
        self.ask_box.send_btn.setEnabled(bool(self.entry.text().strip()))

    def _on_mic_clicked(self) -> None:
        new_muted = not self._muted
        self.set_muted(new_muted)
        self.mute_toggled.emit(new_muted)

    def _on_voice_clicked(self) -> None:
        new_mode = "typing" if self._voice_mode == "voice" else "voice"
        self.set_voice_mode(new_mode)
        self.voice_mode_changed.emit(new_mode)

    def _on_mode_changed(self, mode: str) -> None:
        norm = _norm_mode(mode)
        if norm is None:
            return
        self._mode = norm
        self.mode_changed.emit(norm)

    def _on_pulse_tick(self) -> None:
        self.status_dot.advance(0.05)

    def _update_pulse_timer(self) -> None:
        active = (
            self._error_notice_active
            or self._state in ("listening", "thinking", "processing", "working")
        )
        if active and self.isVisible():
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        else:
            self._pulse_timer.stop()

    def _sync_task_visibility(self) -> None:
        has_task = bool(self._task)
        has_steps = bool(self._steps)
        self.hint.setVisible(not has_task and not has_steps)
        self.task_card.setVisible(has_task or has_steps)

    def _apply_header(self) -> None:
        if self._error_notice_active:
            text, color, pulse = ("Error", RED, True)
            stop_enabled = False
            tooltip = self.notice.text()
        else:
            text, color, pulse = _PANEL_STATE_INFO.get(self._state, _PANEL_STATE_INFO["idle"])
            stop_enabled = self._state in ("thinking", "working")
            tooltip = self._detail
        self.status_label.setText(text)
        self.status_label.setToolTip(tooltip or "")
        self.status_dot.set_color(color, pulse=pulse)
        self.stop_btn.setEnabled(stop_enabled)
        self._update_pulse_timer()

    # -- painting ---------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        m = PANEL_SHADOW
        card = QRectF(self.rect()).adjusted(m, m, -m, -m)
        _paint_shadow(p, card, PANEL_RADIUS, layers=8, offset_y=2.5)
        _paint_glass_rect(
            p,
            card,
            PANEL_RADIUS,
            top=QColor(27, 29, 41, 247),
            bottom=QColor(13, 14, 21, 249),
            border=QColor(255, 255, 255, 38),
            warm_glow=16,
            violet_glow=14,
        )
        p.end()


# ---------------------------------------------------------------------------
# Live speech subtitles (under the orb)
# ---------------------------------------------------------------------------
class SubtitleWindow(QWidget):
    """Glass caption pill under the orb showing live speech transcript.

    Fed with on-device partial transcripts while the user speaks (and the
    final transcript after). Visible when the ask panel is closed; the panel
    itself shows the same transcript line when open. Capture-excluded so the
    planner never sees subtitles. Auto-fades after speech stops.
    """

    def __init__(self) -> None:
        super().__init__()
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWindowTitle("AirDrive subtitles")
        self._text = ""
        self._final = False
        self._orb_rect: QRect | None = None
        self._shown_at = 0.0
        self._hide_at = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        self._capture_hidden = False
        self._capture_timer = QTimer(self)
        self._capture_timer.setInterval(5000)
        self._capture_timer.timeout.connect(self._apply_capture_exclusion)
        self.hide()

    def set_capture_hidden(self, hidden: bool) -> None:
        """Force capture exclusion on/off (bypasses the env gate when on)."""
        self._capture_hidden = bool(hidden)
        self._apply_capture_exclusion()

    def _apply_capture_exclusion(self) -> None:
        try:
            theme.sync_widget_capture_exclusion(self, forced=self._capture_hidden)
        except Exception:
            pass

    def show_caption(self, text: str, final: bool = False, orb_rect: QRect | None = None) -> None:
        clean = " ".join(str(text or "").split())
        if not clean:
            self.hide_caption()
            return
        if len(clean) > 220:
            clean = clean[:219].rstrip() + "…"
        if orb_rect is not None:
            self._orb_rect = QRect(orb_rect)
        now = time.monotonic()
        self._text = clean
        self._final = bool(final)
        self._shown_at = now
        self._hide_at = now + (3.6 if final else 4.0)
        self._layout_caption()
        self.show()
        self.raise_()
        self.update()
        self._apply_capture_exclusion()
        QTimer.singleShot(0, self._apply_capture_exclusion)
        self._timer.start()
        if not self._capture_timer.isActive():
            self._capture_timer.start()

    def hide_caption(self) -> None:
        self._text = ""
        self._timer.stop()
        self._capture_timer.stop()
        self.hide()

    def reposition_under(self, orb_rect: QRect | None) -> None:
        if orb_rect is None:
            return
        self._orb_rect = QRect(orb_rect)
        if self._text:
            self._layout_caption()

    def _layout_caption(self) -> None:
        font = _ui_font(11, QFont.Weight.Medium)
        fm = QFontMetricsF(font)
        screen = QGuiApplication.screenAt(self._orb_rect.center()) if self._orb_rect is not None else None
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        g = screen.availableGeometry() if screen is not None else QRect(0, 0, 1280, 800)
        max_w = min(720.0, max(240.0, float(g.width() - 64)))
        adv = fm.horizontalAdvance(self._text)
        if adv + 58.0 <= max_w:
            w = max(120.0, adv + 58.0)
            h = 44.0
        else:
            w = max_w
            br = fm.boundingRect(
                QRectF(0, 0, w - 56.0, 1000),
                int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
                self._text,
            )
            h = max(44.0, float(br.height()) + 22.0)
        self.setFixedSize(int(math.ceil(w)), int(math.ceil(h)))
        if self._orb_rect is not None:
            x = int(round(self._orb_rect.center().x() - w / 2.0))
            y = int(self._orb_rect.bottom() + 1 + 8)
            x = max(g.left() + 8, min(x, g.right() - int(math.ceil(w)) - 8 + 1))
            y = max(g.top() + 4, min(y, g.bottom() - int(math.ceil(h)) - 6 + 1))
            self.move(x, y)

    def _tick(self) -> None:
        now = time.monotonic()
        if not self._text or now >= self._hide_at:
            self.hide_caption()
            return
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        if not self._text:
            return
        now = time.monotonic()
        fade_in = max(0.0, min(1.0, (now - self._shown_at) / 0.12))
        fade_out = max(0.0, min(1.0, (self._hide_at - now) / 0.35))
        alpha = min(fade_in, fade_out)
        if alpha <= 0.01:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        p.setOpacity(alpha)
        w, h = float(self.width()), float(self.height())
        card = QRectF(1.0, 1.0, w - 2.0, h - 2.0)
        r = h / 2.0
        # soft shadow layers
        p.setPen(Qt.PenStyle.NoPen)
        for grow, dy, a in ((2.2, 2.6, 80), (1.2, 1.6, 105)):
            p.setBrush(QColor(0, 0, 0, a))
            p.drawRoundedRect(card.translated(0.0, dy).adjusted(-grow, -grow, grow, grow), r + grow, r + grow)
        # dark glass body with accent border (cyan while live, coral when final)
        accent = ACCENT if self._final else CYAN
        grad = QLinearGradient(card.left(), card.top(), card.left(), card.bottom())
        grad.setColorAt(0.0, QColor(31, 33, 46, 246))
        grad.setColorAt(1.0, QColor(14, 15, 23, 248))
        p.setBrush(QBrush(grad))
        edge = QColor(accent)
        edge.setAlpha(110 if self._final else 135)
        p.setPen(QPen(edge, 1.1))
        p.drawRoundedRect(card, r, r)
        # top glass highlight
        sheen = QLinearGradient(card.left(), 0.0, card.right(), 0.0)
        sheen.setColorAt(0.0, QColor(255, 255, 255, 0))
        sheen.setColorAt(0.5, QColor(255, 255, 255, 26))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(sheen))
        p.drawRect(QRectF(card.left() + r, card.top() + 1.0, max(0.0, card.width() - 2 * r), 1.0))
        # speaking pulse dot at left
        cy = card.center().y()
        dx = card.left() + 17.0
        if not self._final:
            ph = ((now - self._shown_at) * 1.6) % 1.0
            ring = QColor(CYAN)
            ring.setAlpha(int((1.0 - ph) * 120))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(ring, 1.3))
            rr = 4.0 + 5.0 * ph
            p.drawEllipse(QPointF(dx, cy), rr, rr)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(accent)
        p.drawEllipse(QPointF(dx, cy), 3.5, 3.5)
        # caption text
        font = _ui_font(11, QFont.Weight.Medium)
        p.setFont(font)
        p.setPen(INK)
        tr = QRectF(card.left() + 29.0, card.top() + 6.0, card.width() - 29.0 - 14.0, card.height() - 12.0)
        p.drawText(
            tr,
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
            self._text,
        )
        p.end()


# ---------------------------------------------------------------------------
# Facade
# ---------------------------------------------------------------------------
class AirDriveUi(QObject):
    """Convenience facade owning OrbWindow, AskPanel and SettingsDialog."""

    submitted = Signal(str)
    stop_clicked = Signal()
    mute_toggled = Signal(bool)
    voice_mode_changed = Signal(str)
    mode_changed = Signal(str)
    confirm_reply = Signal(bool)
    settings_changed = Signal(dict)
    quit_requested = Signal()
    orb_moved = Signal(int, int)

    def __init__(
        self,
        settings: dict[str, Any] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.orb = OrbWindow()
        self.panel = AskPanel()
        self.subtitles = SubtitleWindow()
        self._dialog: SettingsDialog | None = None
        self._settings: dict[str, Any] = {
            "custom_instructions": "",
            "action_speed": "balanced",
            "voice_mode": "voice",
            "talk_mode": "auto",
            "stt_model": "cohere",
            "planner_model": DEFAULT_PLANNER_MODEL,
            "reasoning_effort": DEFAULT_EFFORT,
        }
        if settings:
            self.set_settings(settings)
        else:
            self.panel.set_settings(self._settings)
        self.panel.reposition_under(self.orb.geometry())

        # orb -> facade
        self.orb.toggle_panel.connect(self.toggle_panel)
        self.orb.open_panel.connect(self.show_panel)
        self.orb.open_settings.connect(self.open_settings)
        self.orb.hide_orb.connect(self._hide_all)
        self.orb.quit_requested.connect(self.quit_requested)
        self.orb.moved.connect(self._on_orb_moved)

        # panel -> facade
        self.panel.submitted.connect(self.submitted)
        self.panel.stop_clicked.connect(self.stop_clicked)
        self.panel.mute_toggled.connect(self.mute_toggled)
        self.panel.voice_mode_changed.connect(self._on_voice_mode_changed)
        self.panel.mode_changed.connect(self.mode_changed)
        self.panel.confirm_reply.connect(self.confirm_reply)
        self.panel.settings_requested.connect(self.open_settings)
        self.panel.quit_requested.connect(self.quit_requested)

    # -- window management ------------------------------------------------
    def show(self) -> None:
        self.panel.reposition_under(self.orb.geometry())
        self.orb.show()
        self.orb.raise_()

    def recall(self) -> None:
        self.subtitles.hide_caption()
        if not self.orb.isVisible():
            self.orb.show()
        self.panel.reposition_under(self.orb.geometry())
        self.panel.recall()

    def show_panel(self) -> None:
        self.subtitles.hide_caption()
        self.panel.reposition_under(self.orb.geometry())
        self.panel.show_panel()

    def hide_panel(self) -> None:
        self.panel.hide_panel()

    def toggle_panel(self) -> None:
        if self.panel.isVisible():
            self.hide_panel()
        else:
            self.recall()

    def hide_orb(self) -> None:
        self._hide_all()

    def _hide_all(self) -> None:
        self.subtitles.hide_caption()
        self.panel.hide_panel()
        self.orb.hide()

    def orb_geometry(self) -> QRect:
        return QRect(self.orb.geometry())

    def move_orb(self, x: int, y: int) -> None:
        self.orb.move(int(x), int(y))
        self.panel.reposition_under(self.orb.geometry())
        self.subtitles.reposition_under(self.orb.geometry())

    def _on_orb_moved(self, x: int, y: int) -> None:
        self.panel.reposition_under(self.orb.geometry())
        self.subtitles.reposition_under(self.orb.geometry())
        self.orb_moved.emit(int(x), int(y))

    # -- settings dialog --------------------------------------------------
    def open_settings(self) -> None:
        dlg = self._dialog
        if dlg is None:
            dlg = SettingsDialog()
            dlg.settings_changed.connect(self._on_dialog_settings)
            dlg.quit_requested.connect(self.quit_requested)
            self._dialog = dlg
        if not dlg.isVisible():
            dlg.set_settings(self._settings)
            dlg._fit()
            screen = QGuiApplication.screenAt(self.orb.geometry().center())
            if screen is None:
                screen = QGuiApplication.primaryScreen()
            if screen is not None:
                g = screen.availableGeometry()
                x = g.center().x() - dlg.width() // 2
                y = g.center().y() - dlg.height() // 2
                x = max(g.left(), min(x, g.right() - dlg.width() + 1))
                y = max(g.top(), min(y, g.bottom() - dlg.height() + 1))
                dlg.move(int(x), int(y))
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _on_dialog_settings(self, data: dict[str, Any]) -> None:
        self._apply_settings(data)
        self.settings_changed.emit(copy.deepcopy(self._settings))

    def _apply_settings(self, data: dict[str, Any]) -> None:
        s = dict(data or {})
        if "custom_instructions" in s:
            self._settings["custom_instructions"] = str(s.get("custom_instructions") or "")
        if "action_speed" in s:
            self._settings["action_speed"] = _norm_speed(s.get("action_speed"))
        if "voice_mode" in s:
            self._settings["voice_mode"] = _norm_voice_mode(s.get("voice_mode"))
        if "talk_mode" in s:
            self._settings["talk_mode"] = _norm_talk_mode(s.get("talk_mode"))
        if "stt_model" in s:
            self._settings["stt_model"] = _norm_stt_model(s.get("stt_model"))
        if "planner_model" in s:
            self._settings["planner_model"] = normalize_planner_model(s.get("planner_model"))
        if "reasoning_effort" in s:
            self._settings["reasoning_effort"] = normalize_effort(
                self._settings.get("planner_model"), s.get("reasoning_effort")
            )
        elif "planner_model" in s:
            self._settings["reasoning_effort"] = normalize_effort(
                self._settings.get("planner_model"), self._settings.get("reasoning_effort")
            )
        self.panel.set_settings(self._settings)
        if self._dialog is not None and self._dialog.isVisible():
            self._dialog.set_settings(self._settings)

    def set_settings(self, settings: dict[str, Any] | None) -> None:
        self._apply_settings(settings or {})
        self.panel.set_settings(self._settings)
        if self._dialog is not None:
            self._dialog.set_settings(self._settings)

    def settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._settings)

    def _on_voice_mode_changed(self, mode: str) -> None:
        self._settings["voice_mode"] = _norm_voice_mode(mode)
        if self._dialog is not None and self._dialog.isVisible():
            self._dialog.set_settings(self._settings)
        self.voice_mode_changed.emit(self._settings["voice_mode"])

    # -- state / content convenience --------------------------------------
    def set_state(self, state: str, detail: str = "") -> None:
        self.panel.set_state(state, detail)
        self.orb.set_state(state)

    def set_task(self, text: str) -> None:
        self.panel.set_task(text)
        active = bool(str(text or "").strip())
        if active:
            # Starting a task: never leave the prompt visible/focused on top
            # of the app the agent is about to click and type into. The orb
            # and panel stay clickable at all times (clicking the orb always
            # opens the panel).
            if self.panel.isVisible() and not self.panel.confirm_active():
                self.panel.hide_panel()

    def set_steps(self, steps: list[dict[str, Any]] | None) -> None:
        # Steps update the orb/overlay; the panel must NOT pop up and steal
        # keyboard focus while the agent is acting (that caused keystrokes to
        # land in AirDrive's own prompt line). Ctrl+Space recalls it manually.
        self.panel.set_steps(steps)

    def set_elapsed(self, seconds: float) -> None:
        self.panel.set_elapsed(seconds)

    def set_transcript(self, kind: str, text: str) -> None:
        self.panel.set_transcript(kind, text)
        k = str(kind or "").strip().lower()
        if k in ("partial", "you"):
            if self.panel.isVisible() or not self.orb.isVisible():
                self.subtitles.hide_caption()
            else:
                self.subtitles.show_caption(text, final=(k == "you"), orb_rect=self.orb.geometry())

    def set_muted(self, muted: bool) -> None:
        self.panel.set_muted(muted)
        if muted:
            self.subtitles.hide_caption()

    def set_voice_mode(self, mode: str) -> None:
        self._settings["voice_mode"] = _norm_voice_mode(mode)
        self.panel.set_voice_mode(self._settings["voice_mode"])
        if self._settings["voice_mode"] == "typing":
            self.subtitles.hide_caption()
        if self._dialog is not None:
            self._dialog.set_settings(self._settings)

    def set_talk_mode(self, mode: str) -> None:
        self._settings["talk_mode"] = _norm_talk_mode(mode)
        self.panel.set_talk_mode(self._settings["talk_mode"])
        if self._dialog is not None:
            self._dialog.set_settings(self._settings)

    def set_mode(self, mode: str) -> None:
        self.panel.set_mode(mode)

    def show_confirm(self, cmd_text: str, reason: str, timeout_s: float) -> None:
        if not self.orb.isVisible():
            self.orb.show()
        self.panel.reposition_under(self.orb.geometry())
        self.panel.show_confirm(cmd_text, reason, timeout_s)

    def close_confirm(self) -> None:
        self.panel.close_confirm()

    def show_error(self, msg: str) -> None:
        self.panel.show_error(msg)


__all__ = [
    "OrbWindow",
    "SubtitleWindow",
    "AskPanel",
    "SettingsDialog",
    "AirDriveUi",
    "draw_icon",
    "PANEL_CARD_W",
]
