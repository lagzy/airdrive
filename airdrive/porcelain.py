"""AirDrive for Windows — Porcelain Light UI.

Implements the real app UI (frameless panel, task card, ask composer, confirm
card, settings dialog, live subtitle pill) to match the Porcelain Light
concept, while preserving the signal/method surface consumed by ``app.py``.

The floating orb remains ``orb.OrbWindow`` (patched to the final concept orb:
no rim outline, quiet Thinking pulse, Working comet).
"""
from __future__ import annotations

import copy
import math
import os
import re
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QEvent,
    QObject,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDesktopServices,
    QFont,
    QFontDatabase,
    QFontMetrics,
    QFontMetricsF,
    QGuiApplication,
    QIcon,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .llm import (
    DEFAULT_EFFORT,
    DEFAULT_PLANNER_MODEL,
    effort_choices,
    normalize_effort,
    normalize_planner_model,
    planner_model_choices,
)
from .orb import OrbWindow, draw_icon

# ---------------------------------------------------------------------------
# Porcelain Light palette + typography
# ---------------------------------------------------------------------------
INK = "#1b1c20"
INK_SOFT = "#4e5058"
# Text tokens are tuned to meet WCAG AA (>= 4.5:1) on PANEL_BG and CARD.
MUTED = "#61636b"
SUBTLE = "#5c5e66"
DIM = "#696b73"
LINE = "rgba(27, 28, 32, 0.10)"
LINE_SOFT = "rgba(27, 28, 32, 0.07)"
CARD = "#f5f3ef"
PANEL_BG = "#fbfaf8"
CORAL = "#ff6a3d"
CORAL_DEEP = "#b8431f"
MIN_FONT_PX = 11.0
CORAL_SOFT = "rgba(255, 106, 61, 0.10)"
MINT = "#2eb187"
GREEN = "#3ddc97"
AMBER = "#d98a1f"
RED = "#c4433a"
CYAN = "#3aa9c9"
VIOLET = "#7b6cd9"

PANEL_CARD_W = 568
PANEL_SHADOW = 18
PANEL_RADIUS = 20
DIALOG_CARD_W = 520
DIALOG_SHADOW = 18
DIALOG_RADIUS = 22

_UI_FAMILY: str | None = None
_DISPLAY_FAMILY: str | None = None
_MONO_FAMILY: str | None = None


def _families() -> set[str]:
    try:
        return set(QFontDatabase.families())
    except Exception:
        return set()


def _ui_family() -> str:
    global _UI_FAMILY
    if _UI_FAMILY is None:
        fams = _families()
        for name in ("Segoe UI Variable Text", "Segoe UI Variable", "Segoe UI",
                     "Inter", "Noto Sans", "Ubuntu", "Cantarell", "DejaVu Sans", "Liberation Sans"):
            if name in fams:
                _UI_FAMILY = name
                break
        else:
            _UI_FAMILY = "Sans Serif"
    return _UI_FAMILY


def _display_family() -> str:
    global _DISPLAY_FAMILY
    if _DISPLAY_FAMILY is None:
        fams = _families()
        for name in ("Segoe UI Variable Display", "Segoe UI Variable Text", "Segoe UI",
                     "Inter", "Noto Sans", "Ubuntu", "Cantarell", "DejaVu Sans", "Liberation Sans"):
            if name in fams:
                _DISPLAY_FAMILY = name
                break
        else:
            _DISPLAY_FAMILY = _ui_family()
    return _DISPLAY_FAMILY


def _mono_family() -> str:
    global _MONO_FAMILY
    if _MONO_FAMILY is None:
        fams = _families()
        for name in ("Cascadia Mono", "Consolas", "JetBrains Mono", "Noto Sans Mono",
                     "DejaVu Sans Mono", "Liberation Mono", "Courier New"):
            if name in fams:
                _MONO_FAMILY = name
                break
        else:
            _MONO_FAMILY = "Monospace"
    return _MONO_FAMILY


def _font(px: float, weight: QFont.Weight = QFont.Weight.Normal,
          *, display: bool = False, spacing: float = 0.0) -> QFont:
    f = QFont(_display_family() if display else _ui_family())
    f.setPixelSize(max(int(round(MIN_FONT_PX)), int(round(px))))
    f.setWeight(weight)
    try:
        f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    except Exception:
        pass
    if spacing:
        try:
            f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(spacing))
        except Exception:
            pass
    return f


def _mono_font(px: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = QFont(_mono_family())
    f.setPixelSize(max(int(round(MIN_FONT_PX)), int(round(px))))
    f.setWeight(weight)
    return f


def _norm_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    v = str(value if value is not None else "").strip().lower()
    if not v:
        return bool(default)
    if v in ("1", "true", "yes", "on", "enabled", "enable"):
        return True
    if v in ("0", "false", "no", "off", "disabled", "disable"):
        return False
    return bool(default)


def _open_in_file_manager(path: Path) -> bool:
    """Reveal ``path`` in the platform file manager without blocking."""
    try:
        return bool(QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))))
    except Exception:
        return False


def _label(text: str, px: float, weight: QFont.Weight, color: str,
           *, wrap: bool = False, display: bool = False, spacing: float = 0.0,
           parent: QWidget | None = None) -> QLabel:
    lab = QLabel(text, parent) if parent is not None else QLabel(text)
    lab.setFont(_font(px, weight, display=display, spacing=spacing))
    lab.setStyleSheet(f"color: {color}; background: transparent; border: none;")
    lab.setWordWrap(bool(wrap))
    if wrap:
        lab.setMinimumWidth(0)
    return lab


def _c(value: Any, alpha: int | None = None) -> QColor:
    col = QColor(value) if not isinstance(value, QColor) else QColor(value)
    if alpha is not None:
        col.setAlpha(max(0, min(255, int(alpha))))
    return col


def _rgba(r: int, g: int, b: int, a: float) -> QColor:
    return QColor(r, g, b, max(0, min(255, int(round(a * 255)))))


def _shadow_card(painter: QPainter, card: QRectF, radius: float, layers: int = 9) -> None:
    """Soft flat card: warm drop shadow + porcelain fill + hairline border."""
    painter.save()
    painter.setPen(Qt.PenStyle.NoPen)
    for i in range(layers, 0, -1):
        r = card.adjusted(-i, -i + 2.4, i, i + 2.4)
        alpha = 2 + int((layers - i) * 1.15)
        path = QPainterPath()
        path.addRoundedRect(r, radius + i * 0.35, radius + i * 0.35)
        painter.fillPath(path, QColor(58, 38, 26, alpha))
    path = QPainterPath()
    path.addRoundedRect(card, radius, radius)
    painter.fillPath(path, QColor(PANEL_BG))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(27, 28, 32, 27), 1.0))
    painter.drawPath(path)
    painter.restore()


def _icon_pixmap(kind: str, color: str, size: float = 16.0, dpr: float = 2.0) -> QPixmap:
    pm = QPixmap(int(round(size * dpr)), int(round(size * dpr)))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    draw_icon(p, kind, QRectF(0.0, 0.0, size, size), QColor(color), max(1.25, size * 0.085))
    p.end()
    return pm


def _icon(kind: str, color: str, size: float = 16.0) -> QIcon:
    return QIcon(_icon_pixmap(kind, color, size))


def _btn_qss(variant: str, height: int = 34, font_px: int = 12) -> str:
    base = (
        f"QPushButton {{ font-size: {font_px}px; font-weight: 600; "
        f"border-radius: {max(8, int(round(height * 0.32)))}px; padding: 0 14px; }}"
    )
    if variant == "accent":
        return base + (
            f"QPushButton {{ background: {CORAL}; color: #ffffff; border: 1px solid {CORAL}; }}"
            "QPushButton:hover { background: #f15f33; border-color: #f15f33; }"
            "QPushButton:pressed { background: #e2552c; border-color: #e2552c; }"
            "QPushButton:focus { border: 1px solid #8f3416; }"
            "QPushButton:disabled { background: #f1efeb; color: #b3b4b9; border-color: #e7e4df; }"
        )
    if variant == "danger":
        return base + (
            "QPushButton { background: #fffdfc; color: #b24a3a; "
            "border: 1px solid rgba(213, 73, 63, 0.26); }"
            "QPushButton:hover { background: #fff3f0; border-color: rgba(213, 73, 63, 0.46); color: #a23729; }"
            "QPushButton:pressed { background: #ffe8e3; }"
            "QPushButton:focus { border: 1px solid rgba(213, 73, 63, 0.6); }"
        )
    if variant == "quiet":
        return (
            f"QPushButton {{ font-size: {font_px}px; font-weight: 600; height: {height}px; "
            "border-radius: 9px; padding: 0 11px 0 7px; background: transparent; "
            "color: #5b5d65; border: 1px solid transparent; }"
            "QPushButton:hover { background: rgba(255, 106, 61, 0.075); "
            "border-color: rgba(255, 106, 61, 0.17); color: #c24720; }"
            "QPushButton:pressed { background: rgba(255, 106, 61, 0.14); }"
            "QPushButton:disabled { color: #b8b9be; }"
        )
    return base + (
        "QPushButton { background: #ffffff; color: #4e5058; "
        f"border: 1px solid {LINE}; }}"
        "QPushButton:hover { background: #f7f5f2; color: #1b1c20; "
        "border-color: rgba(27, 28, 32, 0.17); }"
        "QPushButton:pressed { background: #f1efeb; }"
        "QPushButton:focus { border: 1px solid rgba(255, 106, 61, 0.55); }"
        "QPushButton:disabled { background: #f6f4f1; color: #b3b4b9; border-color: #e9e6e1; }"
    )


def _make_button(text: str, variant: str = "ghost", height: int = 34,
                 font_px: int = 12, parent: QWidget | None = None,
                 min_width: int = 0, icon: str = "", icon_color: str = INK_SOFT) -> QPushButton:
    btn = QPushButton(text, parent) if parent is not None else QPushButton(text)
    btn.setFont(_font(font_px + 0.5, QFont.Weight.DemiBold))
    btn.setFixedHeight(height)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    if str(text or "").strip():
        btn.setAccessibleName(str(text).strip())
    btn.setStyleSheet(_btn_qss(variant, height=height, font_px=font_px))
    if min_width:
        btn.setMinimumWidth(min_width)
    if icon:
        btn.setIcon(_icon(icon, icon_color, 14.0))
        btn.setIconSize(QSize(14, 14))
    return btn


# ---------------------------------------------------------------------------
# Small controls: icons, toggle pill, status dot, logo, modes, transcript/combo
# ---------------------------------------------------------------------------
class IconButton(QAbstractButton):
    """Flat icon button used for top actions, mic and send."""

    def __init__(self, kind: str, width: int = 28, height: int = 28,
                 parent: QWidget | None = None, *, style: str = "ghost",
                 icon_color: str = MUTED, active: bool = False,
                 tooltip: str = "", radius: int | None = None,
                 icon_size: float | None = None) -> None:
        super().__init__(parent)
        self._kind = kind
        self._style = style
        self._active = bool(active)
        self._icon_color = QColor(icon_color)
        self._radius = radius
        self._icon_size = icon_size
        self._accessible_custom = False
        self.setFixedSize(int(width), int(height))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        if tooltip:
            self.setToolTip(tooltip)

    def setAccessibleName(self, name: str) -> None:  # noqa: N802
        text = str(name or "").strip()
        self._accessible_custom = bool(text)
        super().setAccessibleName(text)

    def setToolTip(self, text: str) -> None:  # noqa: N802
        tip = str(text or "").strip()
        super().setToolTip(tip)
        if not getattr(self, "_accessible_custom", False) and tip:
            super().setAccessibleName(tip)

    def set_kind(self, kind: str) -> None:
        self._kind = str(kind or "")
        self.update()

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        self.update()

    def set_icon_color(self, color: Any) -> None:
        self._icon_color = QColor(color)
        self.update()

    def set_filled(self, filled: bool) -> None:
        self._style = "send" if filled else "ghost"
        self.update()

    def enterEvent(self, event) -> None:  # noqa: N802
        super().enterEvent(event)
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        super().leaveEvent(event)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        radius = float(self._radius) if self._radius is not None else (
            10.0 if self._style == "ghost" else rect.height() / 2.0
        )
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        enabled = self.isEnabled()
        hover = self.underMouse() and enabled
        down = self.isDown() and enabled

        fill: QColor
        border: QColor | None = None
        if not enabled:
            if self._style == "send":
                fill = QColor("#ebe9e5")
                icon_color = QColor("#a9abb1")
            else:
                fill = QColor(255, 255, 255, 0)
                icon_color = QColor("#b3b5bb")
        elif self._style == "send":
            fill = QColor("#2c2e35") if (hover or down) else QColor(INK)
            icon_color = QColor("#ffffff")
        elif self._style == "mic":
            if self._active:
                fill = QColor("#f05f34") if (hover or down) else QColor(CORAL)
                border = QColor(0, 0, 0, 0)
                icon_color = QColor("#ffffff")
            else:
                fill = QColor("#ffffff")
                border = QColor(27, 28, 32, 46 if hover else 22)
                icon_color = QColor(self._icon_color)
        else:
            if self._active:
                fill = QColor(255, 106, 61, 34 if (hover or down) else 26)
                icon_color = QColor(CORAL_DEEP)
            else:
                fill = QColor(27, 28, 32, 26 if (hover or down) else 0)
                icon_color = QColor(INK) if hover else QColor(self._icon_color)

        p.fillPath(path, fill)
        if border is not None:
            p.setPen(QPen(border, 1.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
        if self.hasFocus():
            p.setPen(QPen(QColor(255, 106, 61, 90), 1.6))
            p.setBrush(Qt.BrushStyle.NoBrush)
            fp = QPainterPath()
            fp.addRoundedRect(rect.adjusted(0.8, 0.8, -0.8, -0.8), max(1.0, radius - 0.8), max(1.0, radius - 0.8))
            p.drawPath(fp)

        size = self._icon_size or (14.0 if self._style in ("mic", "ghost") else 15.0)
        ir = QRectF((w - size) / 2.0, (h - size) / 2.0, size, size)
        draw_icon(p, self._kind, ir, icon_color, max(1.25, size * 0.09))
        p.end()


class TogglePillButton(QAbstractButton):
    """Compact Voice/Typing pill with vector icon and active state."""

    def __init__(self, text: str = "Voice", icon: str = "wave",
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._text = str(text or "")
        self._kind = str(icon or "")
        self._active = True
        self._height = 32
        self.setFixedHeight(self._height)
        self.setFont(_font(11.5, QFont.Weight.DemiBold))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        if self._text:
            self.setAccessibleName(self._text)
        self._sync_width()

    def _sync_width(self) -> None:
        fm = QFontMetrics(self.font())
        tw = fm.horizontalAdvance(self._text) if self._text else 0
        w = int(math.ceil(tw + (19 if self._kind else 0) + 20))
        self.setFixedWidth(max(52, w))

    def setText(self, text: str) -> None:  # noqa: N802
        self._text = str(text or "")
        self.setAccessibleName(self._text)
        self._sync_width()
        self.update()

    def text(self) -> str:
        return self._text

    def setIcon(self, kind: str) -> None:  # noqa: N802
        self._kind = str(kind or "")
        self._sync_width()
        self.update()

    def setActive(self, active: bool) -> None:  # noqa: N802
        self._active = bool(active)
        try:
            self.setAccessibleDescription("On" if self._active else "Off")
        except Exception:
            pass
        self.update()

    def set_active(self, active: bool) -> None:
        self.setActive(active)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        radius = rect.height() / 2.0
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        hover = self.underMouse() and self.isEnabled()
        if not self.isEnabled():
            p.fillPath(path, QColor(246, 244, 241))
            fg = QColor("#b3b4b9")
            bg_border = QColor(27, 28, 32, 18)
        elif self._active:
            p.fillPath(path, QColor("#fff2ec"))
            bg_border = QColor(255, 106, 61, 72 if hover else 54)
            fg = QColor(CORAL_DEEP)
        else:
            p.fillPath(path, QColor("#ffffff"))
            bg_border = QColor(27, 28, 32, 46 if hover else 24)
            fg = QColor(INK_SOFT)
        p.setPen(QPen(bg_border, 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        if self.hasFocus():
            p.setPen(QPen(QColor(255, 106, 61, 90), 1.5))
            fp = QPainterPath()
            fp.addRoundedRect(rect.adjusted(0.8, 0.8, -0.8, -0.8), max(1.0, radius - 0.8), max(1.0, radius - 0.8))
            p.drawPath(fp)

        fm = QFontMetricsF(self.font())
        tw = fm.horizontalAdvance(self._text) if self._text else 0.0
        iw = 13.0
        gap = 5.0 if (self._kind and self._text) else 0.0
        total = (iw + gap if self._kind else 0.0) + tw
        x = (w - total) / 2.0
        if self._kind:
            draw_icon(p, self._kind, QRectF(x, (h - iw) / 2.0, iw, iw), fg, 1.35)
            x += iw + gap
        if self._text:
            p.setFont(self.font())
            p.setPen(fg)
            p.drawText(QRectF(x, 0.0, tw + 2.0, h),
                       int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                       self._text)
        p.end()


class StatusDot(QWidget):
    """Small flat status dot with a soft pulse ring while active."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(12, 12)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._color = QColor(MUTED)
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
            glow = QRadialGradient(QPointF(cx, cy), 6.0)
            c = QColor(self._color)
            glow.setColorAt(0.0, _c(c, int(46 + 62 * wave)))
            glow.setColorAt(1.0, _c(c, 0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(glow))
            p.drawEllipse(QPointF(cx, cy), 6.0, 6.0)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._color)
        p.drawEllipse(QPointF(cx, cy), 3.1, 3.1)
        p.end()


class SlipstreamLogo(QWidget):
    """Flat folded-wing AirDrive mark from the Porcelain Light concept."""

    def __init__(self, size: int = 24, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._size = int(size)
        self.setFixedSize(self._size, self._size)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        s = self.width() / 24.0
        p.scale(s, s)
        for pts, fill in (
            (((21.3, 12.0), (4.3, 4.4), (9.6, 10.7)), INK),
            (((21.3, 12.0), (4.3, 19.6), (9.6, 13.3)), CORAL),
        ):
            path = QPainterPath()
            path.moveTo(*pts[0])
            path.lineTo(*pts[1])
            path.lineTo(*pts[2])
            path.closeSubpath()
            col = QColor(fill)
            p.setBrush(col)
            p.setPen(QPen(col, 1.2, Qt.PenStyle.SolidLine,
                          Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawPath(path)
        p.end()


# ---------------------------------------------------------------------------
# Segmented mode control (Drive / Dry-run / Guide)
# ---------------------------------------------------------------------------
_MODE_ITEMS = (("drive", "Drive"), ("dry-run", "Dry-run"), ("guide", "Guide"))
_MODE_HINTS = {
    "drive": "<b>Drive</b> acts live on your screen — clicks and types for you.",
    "dry-run": "<b>Dry-run</b> previews every step before anything moves.",
    "guide": "<b>Guide</b> explains each step and points — nothing gets clicked.",
}


class ModeSegmented(QWidget):
    mode_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = "drive"
        self._hover = -1
        self.setFixedHeight(36)
        self.setMinimumWidth(220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName("Interaction mode")
        self.setAccessibleDescription("Drive, Dry-run or Guide")

    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: Any) -> None:
        m = _norm_mode(mode) or "drive"
        if m != self._mode:
            self._mode = m
            self.update()

    def _index(self) -> int:
        for i, (val, _) in enumerate(_MODE_ITEMS):
            if val == self._mode:
                return i
        return 0

    def _index_at(self, x: float) -> int:
        iw = max(1.0, (self.width() - 6.0) / 3.0)
        return max(0, min(2, int((x - 3.0) // iw)))

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        idx = self._index_at(event.position().x())
        if idx != self._hover:
            self._hover = idx
            self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover = -1
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            val = _MODE_ITEMS[self._index_at(event.position().x())][0]
            if val != self._mode:
                self._mode = val
                self.update()
                self.mode_changed.emit(val)
            event.accept()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            idx = self._index()
            delta = -1 if event.key() == Qt.Key.Key_Left else 1
            val = _MODE_ITEMS[(idx + delta) % 3][0]
            if val != self._mode:
                self._mode = val
                self.update()
                self.mode_changed.emit(val)
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        outer = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        path = QPainterPath()
        path.addRoundedRect(outer, 13.0, 13.0)
        p.fillPath(path, QColor("#f2f0ec"))
        p.setPen(QPen(QColor(27, 28, 32, 16), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        seg_w = (w - 6.0) / 3.0
        active_i = self._index()
        thumb = QRectF(3.0 + active_i * seg_w, 3.0, seg_w, h - 6.0)
        tpath = QPainterPath()
        tpath.addRoundedRect(thumb, 10.0, 10.0)
        p.fillPath(tpath, QColor("#ffffff"))
        p.setPen(QPen(QColor(27, 28, 32, 20), 1.0))
        p.drawPath(tpath)

        for i, (_val, label) in enumerate(_MODE_ITEMS):
            active = i == active_i
            hover = i == self._hover
            col = QColor(INK) if active else QColor(INK if hover else "#6a6c74")
            f = _font(12.0, QFont.Weight.DemiBold if active else QFont.Weight.Medium)
            fm = QFontMetricsF(f)
            tw = fm.horizontalAdvance(label)
            iw = 13.0
            gap = 5.0
            total = iw + gap + tw
            x0 = 3.0 + i * seg_w + (seg_w - total) / 2.0
            cy = h / 2.0
            icon_col = QColor(CORAL) if active else col
            if _val == "drive":
                tri = QPainterPath()
                tri.moveTo(x0 + 3.0, cy - 5.0)
                tri.lineTo(x0 + 11.0, cy)
                tri.lineTo(x0 + 3.0, cy + 5.0)
                tri.closeSubpath()
                p.fillPath(tri, icon_col)
            elif _val == "dry-run":
                p.setPen(QPen(icon_col, 1.35))
                p.setBrush(Qt.BrushStyle.NoBrush)
                eye = QPainterPath()
                eye.moveTo(x0, cy)
                eye.cubicTo(x0 + 3.0, cy - 5.5, x0 + 10.0, cy - 5.5, x0 + 13.0, cy)
                eye.cubicTo(x0 + 10.0, cy + 5.5, x0 + 3.0, cy + 5.5, x0, cy)
                p.drawPath(eye)
                p.setBrush(icon_col)
                p.setPen(Qt.PenStyle.NoPen)
                p.drawEllipse(QPointF(x0 + 6.5, cy), 1.7, 1.7)
            else:
                p.setPen(QPen(icon_col, 1.35))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(x0 + 6.5, cy), 6.0, 6.0)
                arrow = QPainterPath()
                arrow.moveTo(x0 + 8.8, cy - 4.2)
                arrow.lineTo(x0 + 6.9, cy + 0.6)
                arrow.lineTo(x0 + 4.3, cy + 1.5)
                arrow.lineTo(x0 + 6.2, cy - 3.3)
                arrow.closeSubpath()
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(icon_col)
                p.drawPath(arrow)
            p.setFont(f)
            p.setPen(col)
            p.drawText(
                QRectF(x0 + iw + gap, 0.0, tw + 2.0, h),
                int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                label,
            )
        if self.hasFocus():
            p.setPen(QPen(QColor(255, 106, 61, 110), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(outer.adjusted(0.8, 0.8, -0.8, -0.8), 12.2, 12.2)
        p.end()


class TranscriptLine(QWidget):
    """One subtle line: You: ... / AirDrive: ..., elided with tooltip."""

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
        self._pf = _font(11.0, QFont.Weight.DemiBold)
        self._bf = _font(11.0, QFont.Weight.Normal)
        self.setFixedHeight(19)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(0)

    def set_content(self, kind: str, text: str) -> None:
        kind = str(kind or "").strip().lower()
        self._prefix = self.PREFIX.get(kind, "You")
        self._text = str(text or "")
        self.setToolTip(f"{self._prefix}: {self._text}" if self._text else "")
        self.setAccessibleName(f"{self._prefix}: {self._text}" if self._text else "Transcript")
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        if not self._text:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        h = float(self.height())
        prefix = f"{self._prefix}: "
        p.setFont(self._pf)
        fm = QFontMetricsF(self._pf)
        pw = fm.horizontalAdvance(prefix)
        p.setPen(QColor("#6c6e76"))
        p.drawText(QRectF(1.0, 0.0, pw + 2.0, h),
                   int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), prefix)
        bf = QFontMetricsF(self._bf)
        avail = max(0.0, self.width() - pw - 3.0)
        body = bf.elidedText(self._text, Qt.TextElideMode.ElideRight, avail)
        p.setFont(self._bf)
        p.setPen(QColor(INK_SOFT))
        p.drawText(QRectF(1.0 + pw, 0.0, avail, h),
                   int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), body)
        p.end()


class PorcelainCombo(QComboBox):
    """Flat light combo: porcelain field with chevron and light popup list."""

    def __init__(self, items: list[tuple[str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(36)
        self.setFont(_font(12.0, QFont.Weight.Medium))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        # Long option labels are painted elided; don't let QComboBox's default
        # longest-item sizeHint widen the Settings dialog or its scroll content.
        self.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.setMinimumContentsLength(8)
        self.setMinimumWidth(0)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        for label, value in items:
            self.addItem(label, value)
        self.setStyleSheet("QComboBox { background: transparent; border: none; color: #1b1c20; }")
        self._style_popup()

    def _style_popup(self) -> None:
        qss = """
        QAbstractItemView {
            background-color: #ffffff;
            color: #1b1c20;
            border: 1px solid rgba(27, 28, 32, 34);
            border-radius: 10px;
            outline: 0;
            padding: 5px;
            selection-background-color: #fff2ec;
            selection-color: #1b1c20;
        }
        QAbstractItemView::item {
            min-height: 28px;
            padding: 3px 9px;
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

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(140, 36)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(80, 36)

    def wheelEvent(self, event) -> None:  # noqa: N802
        # Never let a closed combo box change its selection when the user is
        # wheel-scrolling the Settings page (or resting the pointer on a field).
        # Let the wheel event propagate to the enclosing scroll area instead.
        try:
            popup_open = bool(self.view().isVisible())
        except Exception:
            popup_open = False
        if not popup_open:
            # Explicitly forward to the enclosing settings scroll area so the
            # page scrolls under the pointer instead of changing the value.
            parent = self.parentWidget()
            while parent is not None and not isinstance(parent, QScrollArea):
                parent = parent.parentWidget()
            if parent is not None:
                try:
                    QApplication.sendEvent(parent.viewport(), event)
                    event.accept()
                    return
                except Exception:
                    pass
            event.ignore()
            return
        super().wheelEvent(event)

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
        enabled = self.isEnabled()
        hover = self.underMouse() and enabled
        focused = self.hasFocus()
        p.fillPath(path, QColor("#ffffff"))
        if focused:
            border = QColor(255, 106, 61, 150)
        elif hover:
            border = QColor(27, 28, 32, 46)
        else:
            border = QColor(27, 28, 32, 26)
        p.setPen(QPen(border, 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        p.setFont(self.font())
        fm = QFontMetrics(self.font())
        text = fm.elidedText(self.currentText(), Qt.TextElideMode.ElideRight, int(w - 46))
        p.setPen(QColor(INK) if enabled else QColor(DIM))
        p.drawText(QRectF(12.0, 0.0, w - 44.0, h),
                   int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), text)
        chev = QRectF(w - 27.0, (h - 12.0) / 2.0, 12.0, 12.0)
        draw_icon(p, "chevron_down", chev, QColor(MUTED), 1.4)
        p.end()


# ---------------------------------------------------------------------------
# Task card (painted: eyebrow, wrapped title, status chip, steps, footer)
# ---------------------------------------------------------------------------
_TASK_CHIPS = {
    "idle": ("Ready", "neutral"),
    "listening": ("Listening", "coral"),
    "processing": ("Processing", "amber"),
    "thinking": ("Thinking", "amber"),
    "working": ("Working", "coral"),
    "done": ("Done", "mint"),
    "error": ("Error", "red"),
}
_TONE_STYLE = {
    "neutral": (QColor(27, 28, 32, 14), QColor("#65676f")),
    "coral": (QColor(255, 106, 61, 27), QColor("#b8431f")),
    "amber": (QColor(243, 162, 78, 46), QColor("#915413")),
    "mint": (QColor(46, 177, 135, 33), QColor("#177c5d")),
    "red": (QColor(213, 73, 63, 28), QColor("#b23a32")),
}


def _format_dur(dur: Any) -> str:
    if dur is None:
        return ""
    try:
        d = float(dur)
    except (TypeError, ValueError):
        return ""
    if d >= 60.0:
        return f"{int(d // 60)}m {int(round(d % 60))}s"
    return f"{d:.1f}s"


class TaskCard(QWidget):
    """Porcelain card: Current task, status chip, steps, meta/time."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._title = ""
        self._steps: list[dict[str, Any]] = []
        self._state = "idle"
        self._detail = ""
        self._elapsed = 0.0
        self._content_w = PANEL_CARD_W - 40
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._f_eyebrow = _font(9.5, QFont.Weight.DemiBold, spacing=0.9)
        self._f_chip = _font(10.0, QFont.Weight.DemiBold)
        self._f_title = _font(14.0, QFont.Weight.DemiBold, display=True, spacing=-0.2)
        self._f_step = _font(12.0, QFont.Weight.Normal)
        self._f_step_b = _font(12.0, QFont.Weight.DemiBold)
        self._f_time = _mono_font(10.0, QFont.Weight.Normal)
        self._f_time_b = _mono_font(10.0, QFont.Weight.DemiBold)
        self._f_meta = _font(10.8, QFont.Weight.Normal)
        self._f_foot = _mono_font(10.2, QFont.Weight.Normal)

    def set_title(self, text: str) -> None:
        self._title = " ".join(str(text or "").split())
        self.update()

    def set_steps(self, steps: list[dict[str, Any]]) -> None:
        self._steps = list(steps or [])
        self.update()

    def set_state(self, state: str, detail: str = "") -> None:
        self._state = _PANEL_STATE_ALIASES.get(str(state or "").strip().lower(), "idle")
        self._detail = str(detail or "").strip()
        self.update()

    def set_elapsed(self, seconds: float) -> None:
        try:
            self._elapsed = max(0.0, float(seconds))
        except (TypeError, ValueError):
            self._elapsed = 0.0
        self.update()

    def _chip(self) -> tuple[str, str]:
        return _TASK_CHIPS.get(self._state, ("Ready", "neutral"))

    def _chip_width(self) -> float:
        label, _tone = self._chip()
        return QFontMetricsF(self._f_chip).horizontalAdvance(label) + 30.0

    def _title_width(self, width: float) -> float:
        inner = max(80.0, float(width) - 24.0)
        return max(60.0, inner - self._chip_width() - 10.0)

    def _title_height(self, width: float) -> float:
        if not self._title:
            return 0.0
        tw = self._title_width(width)
        rect = QFontMetricsF(self._f_title).boundingRect(
            QRectF(0.0, 0.0, tw, 1000.0),
            int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft),
            self._title,
        )
        return max(18.0, float(rect.height()))

    def _metrics(self, width: float) -> dict[str, float]:
        w = float(width)
        eyebrow_h = 13.0
        title_h = self._title_height(w)
        y = 11.0 + eyebrow_h + (3.0 + title_h if title_h else 0.0)
        if self._steps:
            y += 6.0
            steps_top = y
            n = len(self._steps)
            steps_h = n * 28.0 + max(0, n - 1) * 2.0
            y += steps_h
        else:
            steps_top = y
            steps_h = 0.0
        footer_y = y + 6.0
        total = footer_y + 16.0 + 10.0
        return {
            "eyebrow_h": eyebrow_h,
            "title_h": title_h,
            "steps_top": steps_top,
            "steps_h": steps_h,
            "footer_y": footer_y,
            "total": total,
        }

    def recalc_height(self, width: float | None = None) -> int:
        if width is not None:
            self._content_w = max(120.0, float(width))
        m = self._metrics(self._content_w)
        h = int(math.ceil(m["total"]))
        self.setFixedHeight(h)
        self.updateGeometry()
        return h

    def _step_state(self, st: dict[str, Any]) -> str:
        icon = str(st.get("icon", "") or "").strip()
        if bool(st.get("done", False)) or icon in ("✓", "✔", "done", "check", "complete", "completed"):
            return "done"
        if icon in ("◉", "●", "current", "active", "in_progress", "running"):
            return "active"
        return "pending"

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        path = QPainterPath()
        path.addRoundedRect(rect, 14.0, 14.0)
        active_idx = -1
        for i, st in enumerate(self._steps):
            if self._step_state(st) == "active":
                active_idx = i
                break
        complete = self._state == "done" or (
            bool(self._steps) and all(self._step_state(s) == "done" for s in self._steps)
        )
        bg = QColor("#f3f7f5") if complete else QColor(CARD)
        p.fillPath(path, bg)
        p.setPen(QPen(QColor(46, 177, 135, 36) if complete else QColor(27, 28, 32, 19), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

        m = self._metrics(w)
        x = 12.0
        # eyebrow
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(CORAL))
        sq = QRectF(x, 11.0 + 4.2, 5.0, 5.0)
        sp = QPainterPath()
        sp.addRoundedRect(sq, 1.4, 1.4)
        p.fillPath(sp, QColor(CORAL))
        p.setFont(self._f_eyebrow)
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(x + 9.0, 11.0, w - 24.0 - 90.0, 13.0),
                   int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                   "TASK COMPLETE" if complete else "CURRENT TASK")

        # status chip
        label, tone = self._chip()
        bgc, fgc = _TONE_STYLE.get(tone, _TONE_STYLE["neutral"])
        cw = self._chip_width()
        chip = QRectF(w - 12.0 - cw, 8.0, cw, 21.0)
        chip_path = QPainterPath()
        chip_path.addRoundedRect(chip, 10.5, 10.5)
        p.fillPath(chip_path, bgc)
        p.setBrush(fgc)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(chip.left() + 10.0, chip.center().y()), 2.5, 2.5)
        p.setFont(self._f_chip)
        p.setPen(fgc)
        p.drawText(QRectF(chip.left() + 17.0, chip.top(), cw - 24.0, chip.height()),
                   int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), label)

        # wrapped title
        if self._title:
            tw = self._title_width(w)
            ty = 11.0 + m["eyebrow_h"] + 2.0
            p.setFont(self._f_title)
            p.setPen(QColor(INK))
            p.drawText(
                QRectF(x, ty, tw, m["title_h"] + 1.0),
                int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft),
                self._title,
            )

        # steps
        if self._steps:
            row_h = 28.0
            row_gap = 2.0
            y = m["steps_top"]
            for i, st in enumerate(self._steps):
                status = self._step_state(st)
                row = QRectF(4.0, y, w - 8.0, row_h)
                if status == "active":
                    rp = QPainterPath()
                    rp.addRoundedRect(row, 9.0, 9.0)
                    p.fillPath(rp, QColor(255, 106, 61, 18))
                cy = y + row_h / 2.0
                mx = 16.0
                if status == "done":
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(CORAL))
                    p.drawEllipse(QPointF(mx + 8.0, cy), 7.5, 7.5)
                    draw_icon(p, "check", QRectF(mx + 1.5, cy - 6.5, 13.0, 13.0),
                              QColor("#ffffff"), 1.7)
                elif status == "active":
                    p.setPen(QPen(QColor(CORAL), 1.6))
                    p.setBrush(QColor("#ffffff"))
                    p.drawEllipse(QPointF(mx + 8.0, cy), 7.2, 7.2)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(CORAL))
                    p.drawEllipse(QPointF(mx + 8.0, cy), 2.8, 2.8)
                else:
                    p.setPen(QPen(QColor(27, 28, 32, 46), 1.4))
                    p.setBrush(QColor("#ffffff"))
                    p.drawEllipse(QPointF(mx + 8.0, cy), 7.4, 7.4)
                dur_text = "now" if status == "active" else (
                    _format_dur(st.get("dur")) if status == "done" else "—"
                )
                if not dur_text and status == "done":
                    dur_text = ""
                tf = self._f_time_b if status == "active" else self._f_time
                p.setFont(tf)
                fm_t = QFontMetricsF(tf)
                dw = fm_t.horizontalAdvance(dur_text) if dur_text else 0.0
                if dur_text:
                    p.setPen(QColor(CORAL_DEEP) if status == "active" else QColor(SUBTLE))
                    p.drawText(QRectF(w - 12.0 - dw, y, dw + 2.0, row_h),
                               int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
                               dur_text)
                lf = self._f_step_b if status == "active" else self._f_step
                lcol = QColor(INK) if status == "active" else (
                    QColor("#4b4d55") if status == "done" else QColor(MUTED)
                )
                p.setFont(lf)
                p.setPen(lcol)
                label_x = mx + 24.0
                avail = max(24.0, w - 12.0 - label_x - (dw + 10.0 if dur_text else 0.0))
                label = str(st.get("label", "") or "")
                txt = QFontMetricsF(lf).elidedText(label, Qt.TextElideMode.ElideRight, avail)
                p.drawText(QRectF(label_x, y, avail, row_h),
                           int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), txt)
                y += row_h + row_gap

        # footer: meta + elapsed
        fy = m["footer_y"]
        elapsed_text = _format_dur(self._elapsed) if self._elapsed > 0 else "0.0s"
        if self._elapsed >= 60.0:
            total = int(round(self._elapsed))
            elapsed_text = f"{total // 60}m {total % 60}s"
        p.setFont(self._f_foot)
        fm_e = QFontMetricsF(self._f_foot)
        ew = fm_e.horizontalAdvance(elapsed_text)
        p.setPen(QColor(SUBTLE))
        p.drawText(QRectF(w - 12.0 - ew, fy, ew + 2.0, 16.0),
                   int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight), elapsed_text)
        meta = self._detail
        if not meta:
            if complete or self._state == "done":
                meta = "Complete"
            elif active_idx >= 0:
                meta = f"Step {active_idx + 1} of {len(self._steps)}"
            elif self._state == "thinking":
                meta = "Planning the next step"
            elif self._state == "listening":
                meta = "Listening for your request…"
            else:
                meta = "Preparing task"
        p.setFont(self._f_meta)
        p.setPen(QColor(MUTED))
        avail = max(20.0, w - 24.0 - ew - 12.0)
        meta = QFontMetricsF(self._f_meta).elidedText(meta, Qt.TextElideMode.ElideRight, avail)
        p.drawText(QRectF(x, fy, avail, 16.0),
                   int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), meta)
        p.end()


# ---------------------------------------------------------------------------
# Ask composer
# ---------------------------------------------------------------------------
class AskBox(QFrame):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("askBox")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(48)
        self.setStyleSheet(
            "QFrame#askBox { background-color: #f5f3ef; border: 1px solid rgba(27, 28, 32, 0.09); "
            "border-radius: 15px; }"
            "QFrame#askBox[focused=\"true\"] { background-color: #ffffff; "
            "border-color: rgba(255, 106, 61, 0.50); }"
        )
        self._focused = False
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 0, 8, 0)
        lay.setSpacing(6)

        self.entry = QLineEdit(self)
        self.entry.setFont(_font(13.6, QFont.Weight.Normal, spacing=-0.05))
        self.entry.setPlaceholderText("Ask AirDrive to do anything…")
        self.entry.setFrame(False)
        self.entry.setStyleSheet(
            "QLineEdit { background: transparent; border: none; padding: 0; "
            f"color: {INK}; selection-background-color: rgba(255, 106, 61, 0.22); "
            "selection-color: #1b1c20; }"
        )
        pal = self.entry.palette()
        pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(MUTED))
        pal.setColor(QPalette.ColorRole.Text, QColor(INK))
        self.entry.setPalette(pal)
        self.entry.setAccessibleName("Ask AirDrive")
        self.entry.setFixedHeight(34)
        self.entry.setMinimumWidth(80)
        self.entry.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.mic_btn = IconButton(
            "mic", 44, 34, self, style="mic", icon_color="#55575f",
            tooltip="Microphone on — click to mute",
        )
        self.mic_btn.set_active(True)
        self.mic_btn.setAccessibleName("Mute microphone")
        self.voice_btn = TogglePillButton("Voice", "wave", self)
        self.voice_btn.set_active(True)
        self.voice_btn.setAccessibleName("Voice mode on — click for typing only")
        self.voice_btn.setToolTip("Voice mode: speak anytime — click for typing only")
        self.send_btn = IconButton(
            "send", 34, 34, self, style="send", icon_color="#ffffff",
            tooltip="Send (Enter)",
        )
        self.send_btn.setEnabled(False)
        self.send_btn.setAccessibleName("Send")

        lay.addWidget(self.entry, 1, Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.mic_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.voice_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.send_btn, 0, Qt.AlignmentFlag.AlignVCenter)

    def set_focused(self, focused: bool) -> None:
        focused = bool(focused)
        if focused != self._focused:
            self._focused = focused
            self.setProperty("focused", "true" if focused else "false")
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()


# ---------------------------------------------------------------------------
# Confirm card
# ---------------------------------------------------------------------------
class WarningBadge(QWidget):
    def __init__(self, size: int = 22, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(243, 162, 78, 46))
        p.drawEllipse(QRectF(0.5, 0.5, w - 1.0, w - 1.0))
        draw_icon(p, "warning", QRectF(w * 0.2, w * 0.2, w * 0.6, w * 0.6),
                  QColor("#b56712"), 1.6)
        p.end()


_STEP_LINE_RE = re.compile(r"^\s*\d+\s*[.)]\s+\S")


def _sequence_step_count(text: str) -> int:
    """Count compact numbered steps in a confirmation body (2+ => sequence)."""
    count = sum(1 for line in str(text or "").splitlines() if _STEP_LINE_RE.match(line))
    return count if count >= 2 else 0


class _ConfirmBody(QScrollArea):
    """Capped-height scrollable body for confirm command / sequence text."""

    MAX_HEIGHT = 220
    MIN_HEIGHT = 34
    # Panel card inner width minus ConfirmCard margins and its 1px border.
    FALLBACK_WIDTH = PANEL_CARD_W - 40 - 28 - 2
    _BODY_MARGIN = 8
    _BORDER = 1

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("confirmBodyScroll")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(
            "QScrollArea#confirmBodyScroll { background: #fffdfa; "
            "border: 1px solid rgba(27, 28, 32, 0.08); border-radius: 9px; }"
            "QScrollArea#confirmBodyScroll > QWidget > QWidget { background: transparent; }"
            "QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }"
            "QScrollBar::handle:vertical { background: rgba(27, 28, 32, 0.20); "
            "border-radius: 4px; min-height: 24px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }"
        )
        self.viewport().setAutoFillBackground(False)
        content = QWidget(self)
        content.setObjectName("confirmBodyContent")
        content.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        content_lay = QVBoxLayout(content)
        content_lay.setContentsMargins(self._BODY_MARGIN, self._BODY_MARGIN,
                                       self._BODY_MARGIN, self._BODY_MARGIN)
        content_lay.setSpacing(0)
        self.cmd = QLabel("", content)
        self.cmd.setFont(_mono_font(10.0, QFont.Weight.Normal))
        self.cmd.setWordWrap(True)
        self.cmd.setMinimumWidth(0)
        self.cmd.setTextFormat(Qt.TextFormat.PlainText)
        self.cmd.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.cmd.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.cmd.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.cmd.setStyleSheet(
            "QLabel { background: transparent; border: none; padding: 0; color: #1b1c20; }"
        )
        content_lay.addWidget(self.cmd)
        self.setWidget(content)
        self._last_width = -1
        self._sync_height()

    def _chrome_width(self) -> int:
        return 2 * (self._BORDER + self._BODY_MARGIN)

    def _desired_height(self, width: int) -> int:
        total_w = int(width) if width > 0 else (
            self.width() if self.width() > 0 else self.FALLBACK_WIDTH
        )
        text_w = max(60, total_w - self._chrome_width())
        if self.cmd.isHidden() or not self.cmd.text():
            text_h = self.cmd.sizeHint().height()
        else:
            text_h = self.cmd.heightForWidth(text_w)
            if text_h < 0:
                text_h = self.cmd.sizeHint().height()
        content_h = int(math.ceil(max(1, text_h))) + 2 * self._BODY_MARGIN + 2 * self._BORDER
        return max(self.MIN_HEIGHT, min(self.MAX_HEIGHT, content_h))

    def _sync_height(self) -> None:
        desired = self._desired_height(self.width() if self.width() > 0 else self.FALLBACK_WIDTH)
        if (self.minimumHeight() != desired or self.maximumHeight() != desired
                or self.height() != desired):
            self.setFixedHeight(desired)

    def set_text(self, text: str) -> None:
        self.cmd.setText(text)
        self.cmd.setVisible(True)
        self._last_width = -1
        self._sync_height()
        self.updateGeometry()
        try:
            self.verticalScrollBar().setValue(0)
        except Exception:
            pass

    def sizeHint(self) -> QSize:  # noqa: N802
        w = self.width() if self.width() > 0 else self.FALLBACK_WIDTH
        return QSize(self.FALLBACK_WIDTH, self._desired_height(w))

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(120, self.MIN_HEIGHT)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._desired_height(int(width))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self.width() > 0 and self.width() != self._last_width:
            self._last_width = self.width()
            self._sync_height()
            self.updateGeometry()


class ConfirmCard(QFrame):
    """Production confirmation card with Cancel / Allow.

    Allow stays unarmed for a short guard window after the prompt appears so
    a stray click or key press from the triggering action cannot approve it.
    Cancel stays available immediately.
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
        delay = self.ARM_DELAY_MS if arm_delay_ms is None else arm_delay_ms
        try:
            self._arm_delay_ms = max(0, int(delay))
        except (TypeError, ValueError):
            self._arm_delay_ms = int(self.ARM_DELAY_MS)
        self._armed = False
        self._arm_deadline = 0.0
        self.high_risk = False
        self._base_allow_name = "Allow action"
        self._base_allow_tip = "Approve and run this action"
        self._arm_timer = QTimer(self)
        self._arm_timer.setInterval(25)
        self._arm_timer.timeout.connect(self._check_armed)
        self.setObjectName("confirmCard")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(
            "QFrame#confirmCard { background-color: #fff5ed; "
            "border: 1px solid rgba(243, 162, 78, 0.42); border-radius: 14px; }"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 11, 14, 12)
        layout.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.badge = WarningBadge(22, self)
        self.badge.setAccessibleName("Warning")
        self.title = _label("Allow this action?", 12.5, QFont.Weight.DemiBold, INK, parent=self)
        self.title.setMinimumWidth(0)
        self.countdown = _label("Auto-decline", 11.0, QFont.Weight.DemiBold, "#915413", parent=self)
        self.countdown.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.countdown.setAccessibleName("Auto-decline countdown")
        self.countdown.setToolTip(
            "Seconds remaining before this request is declined automatically"
        )
        head.addWidget(self.badge, 0, Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(self.title, 0, Qt.AlignmentFlag.AlignVCenter)
        head.addStretch(1)
        head.addWidget(self.countdown, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(head)

        self.cmd_body = _ConfirmBody(self)
        self.cmd = self.cmd_body.cmd
        layout.addWidget(self.cmd_body)

        self.reason = _label("", 11.0, QFont.Weight.Normal, "#6a6c74", wrap=True, parent=self)
        self.reason.setAccessibleName("Reason for confirmation")
        self.reason.setVisible(False)
        layout.addWidget(self.reason)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.cancel_btn = _make_button("Cancel", "ghost", height=32, font_px=11.5,
                                       parent=self, min_width=78)
        self.allow_btn = _make_button("Allow", "accent", height=32, font_px=11.5,
                                      parent=self, min_width=78)
        self.cancel_btn.clicked.connect(lambda: self.cancel_clicked.emit())
        self.allow_btn.clicked.connect(self._on_allow_clicked)
        self.allow_btn.installEventFilter(self)
        btns.addStretch(1)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.allow_btn)
        layout.addLayout(btns)
        self.sequence_count = 0
        self._apply_confirmation_labels(0)
        self._apply_armed_state(False)

    def _apply_confirmation_labels(self, count: int) -> None:
        if count >= 2:
            title = f"Allow these {count} steps?"
            self.setAccessibleName(f"Confirm {count}-step sequence")
            self.setToolTip(f"Review and approve the {count}-step sequence")
            self.cmd_body.setAccessibleName(f"{count} steps to confirm")
            self.cmd_body.setToolTip(
                f"Scroll to review all {count} steps before allowing"
            )
            base_name = f"Allow all {count} steps"
            base_tip = f"Approve and run all {count} steps"
        else:
            title = "Allow this action?"
            self.setAccessibleName("Confirm action")
            self.setToolTip("Review and approve this action")
            self.cmd_body.setAccessibleName("Command to confirm")
            self.cmd_body.setToolTip("Review the command before allowing it")
            base_name = "Allow action"
            base_tip = "Approve and run this action"
        self._base_allow_name = base_name
        self._base_allow_tip = base_tip
        self.title.setText(title)
        self.title.setAccessibleName(title)
        self.title.setToolTip(title)
        self.cancel_btn.setAccessibleName("Cancel")
        self.cancel_btn.setToolTip("Decline this request without running it")
        self.reason.setToolTip("Why AirDrive is asking for approval")
        self._apply_armed_state(self._armed)

    # -- arming guard -----------------------------------------------------
    def set_arm_delay(self, delay_ms: int | None) -> None:
        try:
            self._arm_delay_ms = max(
                0, int(self.ARM_DELAY_MS if delay_ms is None else delay_ms)
            )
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
        self._arm_timer.stop()
        self._arm_deadline = 0.0
        self._apply_armed_state(False)

    def _apply_armed_state(self, armed: bool) -> None:
        self._armed = bool(armed)
        if not hasattr(self, "allow_btn"):
            return
        self.allow_btn.setEnabled(self._armed)
        if self._armed:
            self._arm_timer.stop()
            self.allow_btn.setAccessibleName(self._base_allow_name)
            tip = self._base_allow_tip
            if self.high_risk:
                tip = f"{tip} (high-risk action)"
            self.allow_btn.setToolTip(tip)
        else:
            self.allow_btn.setAccessibleName(f"{self._base_allow_name} (arming)")
            self.allow_btn.setToolTip(
                f"{self._base_allow_tip} — Allow unlocks in a moment"
            )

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
            elif etype in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
                if not self.is_armed():
                    return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.cancel_clicked.emit()
            event.accept()
            return
        mods = event.modifiers()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            shortcut = (
                key in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and bool(mods & Qt.KeyboardModifier.ControlModifier)
                and bool(mods & Qt.KeyboardModifier.ShiftModifier)
            )
            if shortcut:
                # Let AskPanel handle its explicit Ctrl+Shift+Enter shortcut
                # (which itself checks the arming guard).
                super().keyPressEvent(event)
                return
            # Focused child buttons own their activation keys; a bubbling
            # Return from Cancel must never approve the action.
            if self.cancel_btn.hasFocus() or self.allow_btn.hasFocus():
                event.accept()
                return
            if self.is_armed():
                self.allow_clicked.emit()
            event.accept()
            return
        # Other keys (Y shortcut, Escape handling in AskPanel, stray typing)
        # bubble to the panel, whose confirm key router enforces arming.
        super().keyPressEvent(event)

    def set_content(self, cmd_text: str, reason: str, *, high_risk: bool = False) -> None:
        text = str(cmd_text) if cmd_text else "(no command)"
        count = _sequence_step_count(text)
        self.sequence_count = count
        self.high_risk = bool(high_risk)
        self._apply_confirmation_labels(count)
        self.cmd_body.set_text(text)
        self.reason.setText(str(reason or ""))
        self.reason.setVisible(bool(str(reason or "").strip()))
        self.updateGeometry()
        self.begin_arming()

    def set_remaining(self, seconds: int) -> None:
        self.countdown.setText(f"Auto-decline in {max(0, int(seconds))}s")


# ---------------------------------------------------------------------------
# Settings dialog (Porcelain Light)
# ---------------------------------------------------------------------------
class SettingsDialog(QDialog):
    """Porcelain Light settings: flat panel, light inputs and combos."""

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
        outer = QVBoxLayout(self)
        outer.setContentsMargins(m, m, m, m)
        outer.setSpacing(0)
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; }"
            "QScrollArea > QWidget > QWidget { background: transparent; }"
            "QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }"
            "QScrollBar::handle:vertical { background: rgba(27, 28, 32, 0.18); "
            "border-radius: 4px; min-height: 28px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }"
        )
        self._scroll.viewport().setAutoFillBackground(False)
        self._scroll.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        content = QWidget(self._scroll)
        content.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._content = content
        self._scroll.setWidget(content)
        outer.addWidget(self._scroll)
        root = QVBoxLayout(content)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(9)
        header.addWidget(SlipstreamLogo(24, self), 0, Qt.AlignmentFlag.AlignVCenter)
        title = _label("Settings", 17.0, QFont.Weight.DemiBold, INK, display=True, spacing=-0.3, parent=self)
        header.addWidget(title, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addStretch(1)
        self.close_btn = IconButton("close", 32, 32, self, style="ghost", tooltip="Close settings")
        self.close_btn.clicked.connect(lambda: self.reject())
        header.addWidget(self.close_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(header)

        subtitle = _label("Tune how AirDrive listens, plans and acts on this PC.",
                          11.5, QFont.Weight.Normal, MUTED, wrap=True, parent=self)
        root.addWidget(subtitle)

        root.addWidget(self._caption("CUSTOM INSTRUCTIONS"))
        self.instructions = QPlainTextEdit(self)
        self.instructions.setFont(_font(12.0, QFont.Weight.Normal))
        self.instructions.setPlaceholderText(
            "e.g. Prefer Chrome. Ask before sending email or making payments. "
            "Keep answers short and concrete."
        )
        self.instructions.setFixedHeight(96)
        self.instructions.setTabChangesFocus(True)
        self.instructions.setAccessibleName("Custom instructions")
        self.instructions.setToolTip("Preferences AirDrive should follow on this PC")
        pal = self.instructions.palette()
        pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(MUTED))
        pal.setColor(QPalette.ColorRole.Text, QColor(INK))
        self.instructions.setPalette(pal)
        self.instructions.setStyleSheet(
            "QPlainTextEdit { background: #ffffff; border: 1px solid rgba(27, 28, 32, 0.10); "
            "border-radius: 12px; padding: 7px 9px; color: #1b1c20; "
            "selection-background-color: rgba(255, 106, 61, 0.22); selection-color: #1b1c20; }"
            "QPlainTextEdit:focus { border: 1px solid rgba(255, 106, 61, 0.55); }"
        )
        root.addWidget(self.instructions)

        cols = QHBoxLayout()
        cols.setSpacing(12)
        col1 = QVBoxLayout()
        col1.setSpacing(5)
        col1.addWidget(self._caption("ACTION SPEED"))
        self.speed_combo = PorcelainCombo(
            [("Deliberate", "deliberate"), ("Balanced", "balanced"), ("Fast", "fast")], self
        )
        self.speed_combo.setAccessibleName("Action speed")
        col1.addWidget(self.speed_combo)
        col2 = QVBoxLayout()
        col2.setSpacing(5)
        col2.addWidget(self._caption("VOICE MODE"))
        self.voice_combo = PorcelainCombo(
            [("Voice + typing", "voice"), ("Typing only", "typing")], self
        )
        self.voice_combo.setAccessibleName("Voice mode")
        col2.addWidget(self.voice_combo)
        cols.addLayout(col1, 1)
        cols.addLayout(col2, 1)
        root.addLayout(cols)

        root.addWidget(self._caption("TALK MODE"))
        self.talk_combo = PorcelainCombo(
            [
                ("Auto-talk — always listening (hands-free)", "auto"),
                ("Push-to-talk — hold Ctrl + Alt + Space", "ptt"),
            ],
            self,
        )
        self.talk_combo.setAccessibleName("Talk mode")
        root.addWidget(self.talk_combo)

        root.addWidget(self._caption("MICROPHONE"))
        self.mic_combo = PorcelainCombo(_input_device_choices(), self)
        self.mic_combo.setAccessibleName("Microphone")
        root.addWidget(self.mic_combo)

        root.addWidget(self._caption("CONFIRMATIONS"))
        self.confirm_combo = PorcelainCombo(
            [
                ("YOLO — act immediately (quit/close still ask)", "yolo"),
                ("Ask when risky — review before send/delete/pay", "risky"),
            ],
            self,
        )
        self.confirm_combo.setAccessibleName("Confirmation mode")
        root.addWidget(self.confirm_combo)

        root.addWidget(self._caption("SPEECH-TO-TEXT MODEL"))
        self.stt_combo = PorcelainCombo(
            [
                ("NVIDIA Parakeet TDT 0.6B v2 · fastest, lightest (default)", "parakeet"),
                ("Cohere Transcribe 2.0 · full 2B, most accurate", "cohere"),
                ("GigaAM-v4 RNN-T · RU + EN, light int8", "gigaam"),
                ("MiMo v2.6 Pro · cloud via OpenCode Go, auto RU/EN", "mimo"),
            ],
            self,
        )
        self.stt_combo.setAccessibleName("Speech-to-text model")
        root.addWidget(self.stt_combo)

        root.addWidget(self._caption("MOTION"))
        self.reduced_motion_combo = PorcelainCombo(
            [
                ("Full motion — smooth transitions", "false"),
                ("Reduce motion — calmer, minimal animation", "true"),
            ],
            self,
        )
        self.reduced_motion_combo.setAccessibleName("Reduce motion")
        self.reduced_motion_combo.setToolTip(
            "Reduce motion lowers or disables animation while keeping the same controls."
        )
        root.addWidget(self.reduced_motion_combo)

        llm_cols = QHBoxLayout()
        llm_cols.setSpacing(12)
        llm_model_col = QVBoxLayout()
        llm_model_col.setSpacing(5)
        llm_model_col.addWidget(self._caption("LLM MODEL (PLANNER)"))
        self.model_combo = PorcelainCombo(planner_model_choices(), self)
        self.model_combo.setAccessibleName("Planner model")
        llm_model_col.addWidget(self.model_combo)
        llm_effort_col = QVBoxLayout()
        llm_effort_col.setSpacing(5)
        llm_effort_col.addWidget(self._caption("REASONING EFFORT"))
        self.effort_combo = PorcelainCombo(effort_choices(DEFAULT_PLANNER_MODEL), self)
        self.effort_combo.setAccessibleName("Reasoning effort")
        llm_effort_col.addWidget(self.effort_combo)
        llm_cols.addLayout(llm_model_col, 3)
        llm_cols.addLayout(llm_effort_col, 2)
        root.addLayout(llm_cols)
        self.model_combo.currentIndexChanged.connect(self._sync_effort_choices)

        root.addWidget(self._caption("MODEL ROUTING"))
        self.adaptive_routing_combo = PorcelainCombo(
            [
                (
                    "Adaptive model routing — fast model for simple tasks, "
                    "primary for complex (recommended)",
                    "true",
                ),
                ("Off — always use selected planner model", "false"),
            ],
            self,
        )
        self.adaptive_routing_combo.setAccessibleName("Adaptive model routing")
        self.adaptive_routing_combo.setToolTip(
            "Adaptive routing uses a fast model for simple tasks and your primary "
            "planner model for complex ones."
        )
        root.addWidget(self.adaptive_routing_combo)

        info = QFrame(self)
        info.setObjectName("infoCard")
        info.setStyleSheet(
            "QFrame#infoCard { background-color: #f5f3ef; border: 1px solid rgba(27, 28, 32, 0.07); "
            "border-radius: 13px; }"
        )
        grid = QGridLayout(info)
        grid.setContentsMargins(12, 9, 12, 9)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(4)
        rows = [
            ("Hotkey (panel)", "Ctrl + Space"),
            ("Pause / resume", "Ctrl + Alt + P"),
            ("Push-to-talk", "Hold Ctrl + Alt + Space"),
            ("Toggle voice", "Ctrl + D"),
            ("Fast commands", "scroll down · show numbers · point to Save"),
            ("Speech recognition", "On-device — audio stays on this PC"),
            ("Sensitive windows", "Masked by default (config.toml)"),
        ]
        for r, (k, v) in enumerate(rows):
            k_lab = _label(k, 11.0, QFont.Weight.Normal, MUTED, parent=info)
            v_lab = _label(v, 11.0, QFont.Weight.Medium, INK_SOFT, parent=info)
            v_lab.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(k_lab, r, 0)
            grid.addWidget(v_lab, r, 1)
        grid.setColumnStretch(1, 1)
        root.addWidget(info)

        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.quit_btn = _make_button("Quit AirDrive", "danger", height=36, font_px=11.5,
                                     parent=self, min_width=112)
        self.cancel_btn = _make_button("Cancel", "ghost", height=36, font_px=11.5,
                                       parent=self, min_width=84)
        self.save_btn = _make_button("Save", "accent", height=36, font_px=11.5,
                                     parent=self, min_width=92)
        self.quit_btn.clicked.connect(lambda: self.quit_requested.emit())
        self.cancel_btn.clicked.connect(lambda: self.reject())
        self.save_btn.clicked.connect(self._on_save)
        btns.addWidget(self.quit_btn)
        btns.addStretch(1)
        btns.addWidget(self.cancel_btn)
        btns.addWidget(self.save_btn)
        root.addLayout(btns)
        self._fit()

    def _caption(self, text: str) -> QLabel:
        return _label(text, 11.0, QFont.Weight.DemiBold, MUTED, spacing=0.8, parent=self)

    def _sync_effort_choices(self) -> None:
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

    def _fit(self) -> None:
        self.ensurePolished()
        lay = getattr(self, "_content", None)
        content_lay = lay.layout() if lay is not None else None
        if content_lay is None:
            return
        content_lay.invalidate()
        content_lay.activate()
        inner_w = max(200, DIALOG_CARD_W - 2 * 24)
        h = 0
        try:
            if content_lay.hasHeightForWidth():
                h = int(content_lay.totalHeightForWidth(inner_w))
        except Exception:
            h = 0
        if h <= 0:
            h = int(content_lay.sizeHint().height())
        if h <= 0:
            return
        needed = int(math.ceil(h + 2 * DIALOG_SHADOW))
        max_h = 760
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry().height()
            if avail > 200:
                max_h = max(320, avail - 32)
        self.setFixedHeight(max(240, min(needed, max_h)))

    # -- data -------------------------------------------------------------
    def settings(self) -> dict[str, Any]:
        return {
            "custom_instructions": self.instructions.toPlainText().strip(),
            "action_speed": self.speed_combo.value() or "balanced",
            "voice_mode": self.voice_combo.value() or "voice",
            "talk_mode": self.talk_combo.value() or "auto",
            "mic_device": self.mic_combo.value() or "auto",
            "confirm_mode": self.confirm_combo.value() or "yolo",
            "stt_model": self.stt_combo.value() or "parakeet",
            "reduced_motion": self.reduced_motion_combo.value() == "true",
            "planner_model": self.model_combo.value() or DEFAULT_PLANNER_MODEL,
            "reasoning_effort": self.effort_combo.value(),
            "adaptive_routing": _norm_bool(self.adaptive_routing_combo.value(), True),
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
        if "mic_device" in s:
            value = str(s.get("mic_device") or "auto").strip() or "auto"
            if self.mic_combo.findData(value) < 0:
                self.mic_combo.addItem(f"{value} (not connected)", value)
            self.mic_combo.set_value(value)
        if "confirm_mode" in s:
            self.confirm_combo.set_value(_norm_confirm_mode(s.get("confirm_mode")))
        if "stt_model" in s:
            self.stt_combo.set_value(_norm_stt_model(s.get("stt_model")))
        if "reduced_motion" in s:
            self.reduced_motion_combo.set_value(
                "true" if _norm_bool(s.get("reduced_motion")) else "false"
            )
        if "adaptive_routing" in s:
            self.adaptive_routing_combo.set_value(
                "true" if _norm_bool(s.get("adaptive_routing"), True) else "false"
            )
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
        _shadow_card(p, card, DIALOG_RADIUS, layers=10)
        p.end()


# ---------------------------------------------------------------------------
# History dialog (recent tasks, rerun, resume checkpoint)
# ---------------------------------------------------------------------------
class HistoryDialog(QDialog):
    """Porcelain Light task history: scrollable rows with rerun + resume."""

    rerun_requested = Signal(str)
    resume_requested = Signal()

    MAX_ROWS = 50
    _SCROLL_QSS = (
        "QScrollArea { background: transparent; border: none; }"
        "QScrollArea > QWidget > QWidget { background: transparent; }"
        "QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }"
        "QScrollBar::handle:vertical { background: rgba(27, 28, 32, 0.18); "
        "border-radius: 4px; min-height: 28px; }"
        "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"
        "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }"
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AirDrive History")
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
        self._history: list[dict[str, str]] = []
        self.row_widgets: list[QWidget] = []
        self.rerun_buttons: list[QPushButton] = []
        self._capture_hidden = False
        self._capture_timer = QTimer(self)
        self._capture_timer.setInterval(5000)
        self._capture_timer.timeout.connect(self._apply_capture_exclusion)

        m = DIALOG_SHADOW
        outer = QVBoxLayout(self)
        outer.setContentsMargins(m, m, m, m)
        outer.setSpacing(0)

        # Header and footer stay pinned; only the rows area scrolls.
        self._head = QWidget(self)
        self._head.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        head_lay = QVBoxLayout(self._head)
        head_lay.setContentsMargins(24, 20, 24, 0)
        head_lay.setSpacing(8)
        header = QHBoxLayout()
        header.setSpacing(9)
        header.addWidget(SlipstreamLogo(24, self), 0, Qt.AlignmentFlag.AlignVCenter)
        title = _label("History", 17.0, QFont.Weight.DemiBold, INK,
                       display=True, spacing=-0.3, parent=self._head)
        header.addWidget(title, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addStretch(1)
        self.close_btn = IconButton("close", 32, 32, self._head, style="ghost",
                                    tooltip="Close history")
        self.close_btn.setAccessibleName("Close history")
        self.close_btn.clicked.connect(lambda: self.hide())
        header.addWidget(self.close_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        head_lay.addLayout(header)
        subtitle = _label(
            "Recent tasks and checkpoints. Rerun a task, or resume the last saved checkpoint.",
            11.5, QFont.Weight.Normal, MUTED, wrap=True, parent=self._head,
        )
        head_lay.addWidget(subtitle)
        outer.addWidget(self._head)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setStyleSheet(self._SCROLL_QSS)
        self._scroll.viewport().setAutoFillBackground(False)
        self._scroll.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        content = QWidget(self._scroll)
        content.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._content = content
        self._scroll.setWidget(content)
        outer.addWidget(self._scroll, 1)
        root = QVBoxLayout(content)
        root.setContentsMargins(24, 8, 24, 8)
        root.setSpacing(8)

        self.empty_label = _label(
            "No recent tasks yet. Tasks you run will appear here.",
            11.5, QFont.Weight.Normal, MUTED, wrap=True, parent=content,
        )
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setAccessibleName("No recent tasks")
        root.addWidget(self.empty_label)

        self._rows_container = QWidget(content)
        self._rows_container.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._rows_layout = QVBoxLayout(self._rows_container)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(8)
        root.addWidget(self._rows_container)
        root.addStretch(1)

        self._foot = QWidget(self)
        self._foot.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        foot_lay = QHBoxLayout(self._foot)
        foot_lay.setContentsMargins(24, 8, 24, 20)
        foot_lay.setSpacing(8)
        self.resume_btn = _make_button(
            "Resume last checkpoint", "ghost", height=36, font_px=11.5,
            parent=self._foot, min_width=180, icon="history", icon_color=INK_SOFT,
        )
        self.resume_btn.setAccessibleName("Resume last checkpoint")
        self.resume_btn.setToolTip("Resume the most recent task from its saved checkpoint")
        self.resume_btn.clicked.connect(self._on_resume)
        foot_lay.addWidget(self.resume_btn)
        foot_lay.addStretch(1)
        outer.addWidget(self._foot)

        self._fit()
        self.set_history([])

    # -- data -------------------------------------------------------------
    @staticmethod
    def _format_time(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return ""
        if isinstance(value, (int, float)):
            try:
                return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(value)))
            except Exception:
                return ""
        return " ".join(str(value).split())[:48]

    @staticmethod
    def _clip(value: Any, limit: int) -> str:
        """Wrap long unbroken tokens with zero-width breaks and cap length."""
        text = " ".join(str(value if value is not None else "").split())
        parts: list[str] = []
        for token in text.split(" "):
            while len(token) > 48:
                parts.append(token[:48] + "\u200b")
                token = token[48:]
            parts.append(token)
        return " ".join(parts)[:limit]

    @classmethod
    def _normalize(cls, items: Any) -> list[dict[str, str]]:
        if not isinstance(items, (list, tuple)):
            return []
        out: list[dict[str, str]] = []
        for raw in items:
            if len(out) >= cls.MAX_ROWS:
                break
            if not isinstance(raw, dict):
                continue
            row_id = raw.get("id", raw.get("task_id", ""))
            title = raw.get("title") or raw.get("task") or raw.get("prompt") or ""
            status = raw.get("status") or raw.get("state") or ""
            when = raw.get(
                "time",
                raw.get("when", raw.get("created_at", raw.get("timestamp", ""))),
            )
            summary = raw.get("summary") or raw.get("result") or raw.get("detail") or ""
            out.append({
                "id": str(row_id if row_id is not None else "").strip(),
                "title": cls._clip(title, 400) or "(untitled task)",
                "status": " ".join(str(status or "").split()),
                "time": cls._format_time(when),
                "summary": cls._clip(summary, 300),
            })
        return out

    def history(self) -> list[dict[str, str]]:
        return [dict(row) for row in self._history]

    def set_history(self, items: Any) -> None:
        rows = self._normalize(items)
        self._history = rows
        for widget in self.row_widgets:
            try:
                widget.setParent(None)
                widget.deleteLater()
            except Exception:
                pass
        self.row_widgets.clear()
        self.rerun_buttons.clear()
        for row in rows:
            self._add_row(row)
        self.empty_label.setVisible(not rows)
        self._rows_container.setVisible(bool(rows))
        self._fit()

    def _add_row(self, row: dict[str, str]) -> QWidget:
        card = QFrame(self._rows_container)
        card.setObjectName("historyCard")
        card.setStyleSheet(
            "QFrame#historyCard { background-color: #f7f5f2; "
            "border: 1px solid rgba(27, 28, 32, 0.08); border-radius: 12px; }"
            "QFrame#historyCard QLabel { background: transparent; border: none; }"
        )
        card.setAccessibleName(f"History entry: {row['title']}")
        lay = QHBoxLayout(card)
        lay.setContentsMargins(12, 9, 10, 9)
        lay.setSpacing(10)

        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        top = QHBoxLayout()
        top.setSpacing(8)
        title = _label(row["title"], 12.0, QFont.Weight.DemiBold, INK,
                       wrap=True, parent=card)
        title.setAccessibleName(f"Task: {row['title']}")
        title.setMinimumWidth(0)
        top.addWidget(title, 1)
        if row["status"]:
            status = _label(row["status"], 10.5, QFont.Weight.DemiBold, MUTED, parent=card)
            status.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            top.addWidget(status, 0, Qt.AlignmentFlag.AlignTop)
        text_col.addLayout(top)
        meta_parts = [part for part in (row["time"], row["summary"]) if part]
        if meta_parts:
            meta = _label(" · ".join(meta_parts), 10.5, QFont.Weight.Normal, MUTED,
                          wrap=True, parent=card)
            meta.setMinimumWidth(0)
            text_col.addWidget(meta)
        lay.addLayout(text_col, 1)

        task_id = row["id"]
        rerun = _make_button(
            "Rerun", "ghost", height=30, font_px=11.0, parent=card,
            min_width=72, icon="play", icon_color=INK_SOFT,
        )
        rerun.setAccessibleName(f"Rerun {row['title']}")
        rerun.setToolTip("Run this task again")
        rerun.setEnabled(bool(task_id))
        rerun.clicked.connect(lambda _=False, tid=task_id: self._on_rerun(tid))
        lay.addWidget(rerun, 0, Qt.AlignmentFlag.AlignVCenter)
        self.rerun_buttons.append(rerun)
        self.row_widgets.append(card)
        self._rows_layout.addWidget(card)
        card.setVisible(True)
        return card

    def _on_rerun(self, task_id: str) -> None:
        tid = str(task_id or "").strip()
        if not tid:
            return
        self.rerun_requested.emit(tid)
        self.hide()

    def _on_resume(self) -> None:
        self.resume_requested.emit()
        self.hide()

    def _fit(self) -> None:
        self.ensurePolished()
        try:
            head_h = int(self._head.sizeHint().height())
            foot_h = int(self._foot.sizeHint().height())
        except Exception:
            head_h, foot_h = 96, 64
        if self.row_widgets:
            try:
                rows_h = sum(max(48, int(w.sizeHint().height())) for w in self.row_widgets)
                rows_h += max(0, len(self.row_widgets) - 1) * 8
            except Exception:
                rows_h = 0
        else:
            try:
                rows_h = max(40, int(self.empty_label.sizeHint().height()))
            except Exception:
                rows_h = 48
        needed = int(math.ceil(head_h + foot_h + rows_h + 16 + 2 * DIALOG_SHADOW))
        max_h = 760
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry().height()
            if avail > 200:
                max_h = max(320, avail - 32)
        self.setFixedHeight(max(260, min(needed, max_h)))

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
        _shadow_card(p, card, DIALOG_RADIUS, layers=10)
        p.end()


# ---------------------------------------------------------------------------
# State vocabulary
# ---------------------------------------------------------------------------
_PANEL_STATE_ALIASES = {
    "ready": "idle",
    "idle": "idle",
    "listen": "listening",
    "listening": "listening",
    "process": "processing",
    "processing": "processing",
    "transcribing": "processing",
    "stt": "processing",
    "think": "thinking",
    "thinking": "thinking",
    "plan": "thinking",
    "planning": "thinking",
    "work": "working",
    "working": "working",
    "acting": "working",
    "done": "done",
    "success": "done",
    "complete": "done",
    "error": "error",
    "failed": "error",
    "stopped": "idle",
    "stop": "idle",
}
_STATE_UI = {
    "idle": ("Ready", "#6a6c74", False),
    "listening": ("Listening…", "#b8431f", True),
    "processing": ("Processing…", "#915413", True),
    "thinking": ("Thinking…", "#915413", True),
    "working": ("Working…", "#b8431f", True),
    "done": ("Done", "#177c5d", False),
    "error": ("Error", "#b23a32", True),
}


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


def _norm_confirm_mode(value: Any) -> str:
    v = str(value or "").strip().lower().replace("_", "-").replace(" ", "-")
    if v in ("risky", "ask", "ask-when-risky", "confirm", "confirmations"):
        return "risky"
    return "yolo"


def _norm_speed(value: Any) -> str:
    v = str(value or "").strip().lower()
    if v in ("deliberate", "slow"):
        return "deliberate"
    if v in ("fast", "quick"):
        return "fast"
    return "balanced"


def _norm_stt_model(value: Any) -> str:
    v = str(value or "").strip().lower()
    if v in ("cohere", "cohere transcribe", "cohere transcribe 2.0",
             "cohere-transcribe-2.0", "cohere 2.0"):
        return "cohere"
    if v in ("gigaam", "gigaam-v4", "gigaam v4", "gigaam-v4-rnnt-int8",
             "gigaam-transcribe", "gigaam v4 rnnt e2e"):
        return "gigaam"
    if v in ("mimo", "mimo-v2.6-pro", "mimo v2.6 pro", "mimo-v2.6-flash",
             "mimo v2.6 flash", "mimo v2.6"):
        return "mimo"
    # Parakeet is the default fallback: fastest and lightest on-device model.
    return "parakeet"


def _input_device_choices() -> list[tuple[str, str]]:
    """Microphone picker entries; values are "auto" or a device name."""
    choices = [("Auto — skip a silent input device", "auto")]
    try:
        from .core.audio.sources import list_input_devices

        devices = list_input_devices()
    except Exception:
        return choices
    for dev in devices[:12]:
        label = f"{dev.name} · {dev.hostapi}" if dev.hostapi else dev.name
        if len(label) > 58:
            label = label[:55] + "…"
        choices.append((label, dev.name))
    return choices


class _FadeGhost(QWidget):
    """Short-lived snapshot used to fade a hidden panel without blocking it."""

    def __init__(self, pixmap: QPixmap, geometry: QRect, duration_ms: int = 120,
                 *, capture_hidden: bool = False) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._pixmap = pixmap
        self._duration_ms = max(40, int(duration_ms))
        self._started = time.monotonic()
        self._opacity = 1.0
        self._capture_hidden = bool(capture_hidden)
        self.setGeometry(geometry)
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def start(self) -> None:
        try:
            theme.sync_widget_capture_exclusion(self, forced=self._capture_hidden)
        except Exception:
            pass
        self.show()
        self._timer.start()

    def _tick(self) -> None:
        now = time.monotonic()
        t = max(0.0, min(1.0, (now - self._started) * 1000.0 / self._duration_ms))
        ease = 1.0 - (1.0 - t) ** 2
        self._opacity = 1.0 - ease
        if t >= 1.0:
            self._timer.stop()
            self.close()
            self.deleteLater()
            return
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        if self._pixmap.isNull() or self._opacity <= 0.0:
            return
        p = QPainter(self)
        p.setOpacity(self._opacity)
        p.drawPixmap(0, 0, self._pixmap)
        p.end()


# ---------------------------------------------------------------------------
# AskPanel — main porcelain panel
# ---------------------------------------------------------------------------
class AskPanel(QWidget):
    submitted = Signal(str)
    stop_clicked = Signal()
    mute_toggled = Signal(bool)
    voice_mode_changed = Signal(str)
    mode_changed = Signal(str)
    confirm_reply = Signal(bool)
    settings_requested = Signal()
    quit_requested = Signal()
    hidden = Signal()
    pause_clicked = Signal()
    undo_requested = Signal()
    history_requested = Signal()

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
        self._elapsed = 0.0
        self._task = ""
        self._steps: list[dict[str, Any]] = []
        self._transcript_kind = ""
        self._transcript_text = ""
        self._muted = False
        self._voice_mode = "voice"
        self._talk_mode = "auto"
        self._mode = "drive"
        self._paused = False
        self._pause_icon = "pause"
        self._settings: dict[str, Any] = {}
        self._orb_rect: QRect | None = None

        self._confirm_active = False
        self._confirm_end = 0.0
        self._confirm_last_int: int | None = None
        self._return_focus_hwnd = 0
        self._error_notice_active = False
        self._onboarding_active = False
        self._reduced_motion = False

        # Subtle show/hide/height animation state. Every timer stops once
        # settled so an idle panel never wakes the event loop.
        self._panel_height = 0
        self._height_from = 0.0
        self._height_to = 0.0
        self._height_t = 1.0
        self._height_start = 0.0
        self._height_anim = False
        self._reveal_t = 1.0
        self._reveal_start = 0.0
        self._reveal_anim = False
        self._target_panel_pos: QPoint | None = None
        self._fade_ghost: _FadeGhost | None = None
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
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(15)
        self._anim_timer.timeout.connect(self._on_panel_anim_tick)
        self._copy_reset_timer = QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.setInterval(1500)
        self._copy_reset_timer.timeout.connect(self._reset_copy_diagnostics_button)

        self._build_ui()
        self._apply_header()
        self._sync_task_visibility()
        self._update_send_enabled()
        self._relayout()

    # -- construction -----------------------------------------------------
    def _build_ui(self) -> None:
        m = PANEL_SHADOW
        root = QVBoxLayout(self)
        root.setContentsMargins(m + 20, m + 13, m + 20, m + 10)
        root.setSpacing(9)

        # 1. header: brand + actions
        header = QHBoxLayout()
        header.setSpacing(7)
        self.logo = SlipstreamLogo(24, self)
        self.brand_name = _label("AirDrive", 15.0, QFont.Weight.DemiBold, INK,
                                 display=True, spacing=-0.35, parent=self)
        self.brand_name.setStyleSheet(f"color: {INK}; background: transparent; border: none;")
        sub_wrap = QFrame(self)
        sub_wrap.setObjectName("brandSubWrap")
        sub_wrap.setStyleSheet(
            "QFrame#brandSubWrap { border-left: 1px solid rgba(27, 28, 32, 0.12); "
            "background: transparent; }"
        )
        sub_lay = QHBoxLayout(sub_wrap)
        sub_lay.setContentsMargins(9, 0, 0, 0)
        sub_lay.setSpacing(0)
        self.brand_sub = _label("for Windows", 10.5, QFont.Weight.Medium, MUTED, parent=sub_wrap)
        sub_lay.addWidget(self.brand_sub)
        sub_wrap.setMinimumHeight(18)
        sub_wrap.setFixedHeight(18)
        sub_wrap.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.history_btn = IconButton("history", 32, 32, self, style="ghost",
                                      tooltip="Task history")
        self.settings_btn = IconButton("gear", 32, 32, self, style="ghost", tooltip="Settings")
        self.quit_btn = IconButton("power", 32, 32, self, style="ghost", tooltip="Quit AirDrive")
        self.history_btn.setAccessibleName("Task history")
        self.settings_btn.setAccessibleName("Settings")
        self.quit_btn.setAccessibleName("Quit AirDrive")
        header.addWidget(self.logo, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.brand_name, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(sub_wrap, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addStretch(1)
        header.addWidget(self.history_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.settings_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        header.addWidget(self.quit_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(header)

        # 2. ask composer
        self.ask_box = AskBox(self)
        self.entry = self.ask_box.entry
        self.entry.installEventFilter(self)
        self.entry.textChanged.connect(self._update_send_enabled)
        self.entry.returnPressed.connect(self._submit)
        self.ask_box.send_btn.clicked.connect(self._submit)
        self.ask_box.mic_btn.clicked.connect(self._on_mic_clicked)
        self.ask_box.voice_btn.clicked.connect(self._on_voice_clicked)
        root.addWidget(self.ask_box)

        # 3. modes + hint
        self.segmented = ModeSegmented(self)
        root.addWidget(self.segmented)
        self.mode_hint = QLabel("", self)
        self.mode_hint.setTextFormat(Qt.TextFormat.RichText)
        self.mode_hint.setFont(_font(11.0, QFont.Weight.Normal))
        self.mode_hint.setStyleSheet(f"color: {MUTED}; background: transparent;")
        self.mode_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.mode_hint.setWordWrap(True)
        root.addWidget(self.mode_hint)
        self._update_mode_hint()

        # 4. transcript / notice
        self.transcript_line = TranscriptLine(self)
        self.transcript_line.setVisible(False)
        root.addWidget(self.transcript_line)

        # Persistent error notice with recovery actions (never auto-dismisses;
        # cleared by Dismiss or the next state change).
        self.error_frame = QFrame(self)
        self.error_frame.setObjectName("errorNotice")
        self.error_frame.setStyleSheet(
            "QFrame#errorNotice { background-color: #fdf0ee; "
            "border: 1px solid rgba(180, 58, 50, 0.22); border-radius: 10px; }"
        )
        error_lay = QVBoxLayout(self.error_frame)
        error_lay.setContentsMargins(10, 7, 8, 7)
        error_lay.setSpacing(6)
        self.notice = QLabel("", self.error_frame)
        self.notice.setFont(_font(11.5, QFont.Weight.Normal))
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet(
            "QLabel { background: transparent; border: none; color: #a9372e; }"
        )
        self.notice.setAccessibleName("Error message")
        error_lay.addWidget(self.notice)
        error_actions = QHBoxLayout()
        error_actions.setSpacing(6)
        self.copy_diagnostics_btn = _make_button(
            "Copy diagnostics", "ghost", height=30, font_px=11.0,
            parent=self.error_frame, min_width=124,
        )
        self.copy_diagnostics_btn.setAccessibleName("Copy diagnostics to clipboard")
        self.copy_diagnostics_btn.setToolTip("Copy diagnostics to clipboard")
        self.open_logs_btn = _make_button(
            "Open logs", "ghost", height=30, font_px=11.0,
            parent=self.error_frame, min_width=82,
        )
        self.open_logs_btn.setAccessibleName("Open logs folder")
        self.open_logs_btn.setToolTip("Open the AirDrive logs folder")
        self.dismiss_error_btn = _make_button(
            "Dismiss", "quiet", height=30, font_px=11.0,
            parent=self.error_frame, min_width=74,
        )
        self.dismiss_error_btn.setAccessibleName("Dismiss error")
        self.dismiss_error_btn.setToolTip("Dismiss this error")
        self.copy_diagnostics_btn.clicked.connect(self._copy_diagnostics)
        self.open_logs_btn.clicked.connect(self._open_logs)
        self.dismiss_error_btn.clicked.connect(self._dismiss_error)
        error_actions.addWidget(self.copy_diagnostics_btn)
        error_actions.addWidget(self.open_logs_btn)
        error_actions.addStretch(1)
        error_actions.addWidget(self.dismiss_error_btn)
        error_lay.addLayout(error_actions)
        self.error_frame.setVisible(False)
        root.addWidget(self.error_frame)

        # One-time non-blocking welcome hint (driven by app.py onboarding).
        self.onboarding_frame = QFrame(self)
        self.onboarding_frame.setObjectName("onboardingCard")
        self.onboarding_frame.setStyleSheet(
            "QFrame#onboardingCard { background-color: #fff6f1; "
            "border: 1px solid rgba(255, 106, 61, 0.28); border-radius: 12px; }"
            "QLabel { background: transparent; border: none; color: #4e5058; }"
        )
        onboarding_lay = QHBoxLayout(self.onboarding_frame)
        onboarding_lay.setContentsMargins(12, 9, 8, 9)
        onboarding_lay.setSpacing(8)
        self.onboarding_label = QLabel(
            "Welcome to AirDrive. Press Ctrl + Space to open the panel, "
            "hold Ctrl + Alt + Space to talk, or type a request below.",
            self.onboarding_frame,
        )
        self.onboarding_label.setFont(_font(11.5, QFont.Weight.Normal))
        self.onboarding_label.setWordWrap(True)
        self.onboarding_label.setMinimumWidth(0)
        self.onboarding_dismiss_btn = _make_button(
            "Got it", "ghost", height=30, font_px=11.0,
            parent=self.onboarding_frame, min_width=66,
        )
        self.onboarding_dismiss_btn.setAccessibleName("Dismiss welcome hint")
        self.onboarding_dismiss_btn.setToolTip("Dismiss welcome hint")
        self.onboarding_dismiss_btn.clicked.connect(self.hide_onboarding)
        onboarding_lay.addWidget(self.onboarding_label, 1)
        onboarding_lay.addWidget(self.onboarding_dismiss_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        self.onboarding_frame.setVisible(False)
        root.addWidget(self.onboarding_frame)

        # 5. empty hint (when no task)
        self.hint = _label(
            "Speak anytime or type a request. Mid-task speech steers it.",
            10.5, QFont.Weight.Normal, SUBTLE, wrap=True, parent=self,
        )
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.hint)

        # 6. task card
        self.task_card = TaskCard(self)
        self.task_card.setVisible(False)
        root.addWidget(self.task_card)

        # 7. confirm card
        self.confirm_card = ConfirmCard(self)
        self.confirm_card.cancel_clicked.connect(lambda: self._reply_confirm(False))
        self.confirm_card.allow_clicked.connect(lambda: self._reply_confirm(True))
        self.confirm_card.setVisible(False)
        root.addWidget(self.confirm_card)

        # 8. footer
        footer = QHBoxLayout()
        footer.setSpacing(7)
        self.stop_btn = _make_button("Stop", "quiet", height=32, font_px=11.0,
                                     parent=self, icon="stop", icon_color="#5b5d65")
        self.stop_btn.setToolTip("Stop the current task")
        self.stop_btn.setAccessibleName("Stop task")
        self.stop_btn.setEnabled(False)
        self.pause_btn = _make_button("Pause", "quiet", height=32, font_px=11.0,
                                      parent=self, icon="pause", icon_color="#5b5d65")
        self.pause_btn.setToolTip("Pause AirDrive — hold new actions (Ctrl + Alt + P)")
        self.pause_btn.setAccessibleName("Pause AirDrive")
        self.undo_btn = _make_button("Undo", "quiet", height=32, font_px=11.0,
                                     parent=self, icon="undo", icon_color="#5b5d65")
        self.undo_btn.setToolTip(
            "Undo the last reversible action (volume, scroll, window switch or annotations)"
        )
        self.undo_btn.setAccessibleName("Undo last reversible action")
        self.status_dot = StatusDot(self)
        self.status_label = _label("Ready", 10.5, QFont.Weight.DemiBold, "#6a6c74", parent=self)
        self.elapsed_label = QLabel("00:00", self)
        self.elapsed_label.setFont(_mono_font(10.0, QFont.Weight.Normal))
        self.elapsed_label.setStyleSheet(f"color: {SUBTLE}; background: transparent;")
        self.elapsed_label.setAccessibleName("Elapsed time")
        self.footer_note = _label("Esc to stop · Enter to send", 10.3, QFont.Weight.Normal,
                                  SUBTLE, parent=self)
        footer.addWidget(self.stop_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        footer.addWidget(self.pause_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        footer.addWidget(self.undo_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        footer.addSpacing(2)
        footer.addWidget(self.status_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        footer.addWidget(self.status_label, 0, Qt.AlignmentFlag.AlignVCenter)
        footer.addWidget(self.elapsed_label, 0, Qt.AlignmentFlag.AlignVCenter)
        footer.addStretch(1)
        footer.addWidget(self.footer_note, 0, Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(footer)

        self.settings_btn.clicked.connect(lambda: self.settings_requested.emit())
        self.quit_btn.clicked.connect(lambda: self.quit_requested.emit())
        self.history_btn.clicked.connect(lambda: self.history_requested.emit())
        self.stop_btn.clicked.connect(lambda: self.stop_clicked.emit())
        self.pause_btn.clicked.connect(lambda: self.pause_clicked.emit())
        self.undo_btn.clicked.connect(lambda: self.undo_requested.emit())
        self.segmented.mode_changed.connect(self._on_mode_changed)
        self.set_muted(False)
        self.set_voice_mode("voice")

    def _update_mode_hint(self) -> None:
        self.mode_hint.setText(_MODE_HINTS.get(self._mode, _MODE_HINTS["drive"]))

    # -- layout / motion --------------------------------------------------
    @staticmethod
    def _ease_out_cubic(t: float) -> float:
        t = max(0.0, min(1.0, float(t)))
        return 1.0 - (1.0 - t) ** 3

    def _reveal_offset(self) -> int:
        if not self._reveal_anim:
            return 0
        return int(round(6.0 * (1.0 - self._ease_out_cubic(self._reveal_t))))

    def _start_reveal(self) -> None:
        if self._reduced_motion:
            self._reveal_t = 1.0
            self._reveal_anim = False
            self.setWindowOpacity(1.0)
            return
        self._reveal_t = 0.0
        self._reveal_start = time.monotonic()
        self._reveal_anim = True
        self.setWindowOpacity(0.25)
        if not self._anim_timer.isActive():
            self._anim_timer.start()

    def _start_height_animation(self, target_h: int) -> None:
        now = time.monotonic()
        current = float(self.height()) if self.height() > 0 else float(target_h)
        self._height_from = current
        self._height_to = float(target_h)
        self._height_start = now
        self._height_t = 0.0
        self._height_anim = True
        if not self._anim_timer.isActive():
            self._anim_timer.start()

    def _on_panel_anim_tick(self) -> None:
        now = time.monotonic()
        if self._reveal_anim:
            t = max(0.0, min(1.0, (now - self._reveal_start) / 0.20))
            self._reveal_t = t
            self.setWindowOpacity(0.25 + 0.75 * self._ease_out_cubic(t))
            if t >= 1.0:
                self._reveal_anim = False
                self._reveal_t = 1.0
                self.setWindowOpacity(1.0)
        if self._height_anim:
            t = max(0.0, min(1.0, (now - self._height_start) / 0.16))
            self._height_t = t
            ease = self._ease_out_cubic(t)
            h = int(round(self._height_from + (self._height_to - self._height_from) * ease))
            self.setFixedHeight(max(1, h))
            if t >= 1.0:
                self._height_anim = False
                self._height_t = 1.0
                self._panel_height = int(round(self._height_to))
                self.setFixedHeight(self._panel_height)
        if self._orb_rect is not None:
            self.reposition_under(self._orb_rect)
        self.update()
        if not self._reveal_anim and not self._height_anim:
            self._anim_timer.stop()

    def finish_animations(self) -> None:
        """Snap any in-flight show/height animation to its settled state."""
        self._anim_timer.stop()
        self._reveal_anim = False
        self._reveal_t = 1.0
        self._height_anim = False
        self._height_t = 1.0
        try:
            self.setWindowOpacity(1.0)
        except Exception:
            pass
        if self._height_to > 0:
            self._panel_height = int(round(self._height_to))
            self.setFixedHeight(self._panel_height)
        if self._orb_rect is not None:
            self.reposition_under(self._orb_rect)

    def set_reduced_motion(self, enabled: bool) -> None:
        self._reduced_motion = bool(enabled)
        if self._reduced_motion:
            self._close_fade_ghost()
            self.finish_animations()
        self._apply_header()

    def _relayout(self) -> None:
        self.ensurePolished()
        lay = self.layout()
        card_w = self.width() - 2 * PANEL_SHADOW
        if self.task_card.isVisible():
            self.task_card.recalc_height(card_w - 40.0)
        h = 0
        if lay is not None:
            lay.invalidate()
            lay.activate()
            try:
                h_hfw = int(lay.totalHeightForWidth(self.width())) if lay.hasHeightForWidth() else 0
            except Exception:
                h_hfw = 0
            h = max(h_hfw, int(lay.sizeHint().height()))
        if h <= 0:
            h = int(self.sizeHint().height())
        h = max(h, 140)
        if (not self.isVisible()) or self._reduced_motion or self._panel_height <= 0:
            if not self._reveal_anim:
                self._anim_timer.stop()
            self._height_anim = False
            self._height_t = 1.0
            self._panel_height = h
            self._height_to = float(h)
            self.setFixedHeight(h)
        elif h != self._panel_height:
            self._panel_height = h
            if abs(self.height() - h) < 0.5:
                self._height_anim = False
                self._height_to = float(h)
                self.setFixedHeight(h)
            else:
                self._start_height_animation(h)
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
        mods = event.modifiers()
        if key in (Qt.Key.Key_Escape, Qt.Key.Key_N):
            self._reply_confirm(False)
            event.accept()
            return True
        if not self.confirm_card.is_armed():
            # During arming every other key (Return/Space/typing/Y/shortcuts)
            # is swallowed and can neither approve nor submit anything.
            event.accept()
            return True
        if key == Qt.Key.Key_Y or (
            key in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
            and bool(mods & Qt.KeyboardModifier.ControlModifier)
            and bool(mods & Qt.KeyboardModifier.ShiftModifier)
        ):
            self._reply_confirm(True)
        # Focused Cancel/Allow buttons already handled their own activation
        # keys before bubbling here; swallow the rest so stray typing never
        # reaches the ask entry or submits.
        event.accept()
        return True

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
        was_notice = self._error_notice_active or self.error_frame.isVisible()
        if was_notice or self._error_notice_active:
            self._clear_error_notice()
            self.notice.setText("")
        norm = _PANEL_STATE_ALIASES.get(str(state or "").strip().lower(), "idle")
        self._state = norm
        self._detail = str(detail or "")
        if norm in ("thinking", "processing", "working") and self._onboarding_active:
            self.hide_onboarding()
        self._apply_header()
        if was_notice:
            self._relayout()

    def set_task(self, text: str) -> None:
        self._task = " ".join(str(text or "").split())
        self.task_card.set_title(self._task)
        self._sync_task_visibility()
        self._relayout()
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
            clean.append({
                "icon": str(s.get("icon", "") or ""),
                "label": str(s.get("label", "") or ""),
                "done": bool(s.get("done", False)),
                "dur": dur,
            })
            if len(clean) >= 6:
                break
        self._steps = clean
        self.task_card.set_steps(clean)
        self._sync_task_visibility()
        self._relayout()
        QTimer.singleShot(0, self._relayout)

    def set_elapsed(self, seconds: float) -> None:
        try:
            total = max(0.0, float(seconds))
        except (TypeError, ValueError):
            total = 0.0
        self._elapsed = total
        secs = int(total)
        self.elapsed_label.setText(f"{secs // 60:02d}:{secs % 60:02d}")
        self.task_card.set_elapsed(total)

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
            btn.set_icon_color("#8f9198")
            btn.setToolTip("Microphone muted — click to unmute")
            btn.setAccessibleName("Unmute microphone")
        else:
            btn.set_kind("mic")
            btn.set_active(True)
            btn.set_icon_color("#55575f")
            if self._talk_mode == "ptt":
                btn.setToolTip("Microphone ready — hold Ctrl + Alt + Space to talk (click to disable)")
                btn.setAccessibleName("Microphone ready — hold Ctrl + Alt + Space to talk")
            else:
                btn.setToolTip("Microphone on — click to mute")
                btn.setAccessibleName("Mute microphone")

    def muted(self) -> bool:
        return self._muted

    def set_paused(self, paused: bool) -> None:
        """Reflect engine pause state in the footer button and status hint."""
        paused = bool(paused)
        changed = paused != self._paused
        self._paused = paused
        if paused:
            self._pause_icon = "play"
            self.pause_btn.setText("Resume")
            self.pause_btn.setIcon(_icon("play", "#5b5d65", 14.0))
            self.pause_btn.setToolTip("Resume AirDrive (Ctrl + Alt + P)")
            self.pause_btn.setAccessibleName("Resume AirDrive")
            self.footer_note.setText("Paused · Ctrl + Alt + P to resume")
        else:
            self._pause_icon = "pause"
            self.pause_btn.setText("Pause")
            self.pause_btn.setIcon(_icon("pause", "#5b5d65", 14.0))
            self.pause_btn.setToolTip("Pause AirDrive — hold new actions (Ctrl + Alt + P)")
            self.pause_btn.setAccessibleName("Pause AirDrive")
            self.footer_note.setText("Esc to stop · Enter to send")
        self._apply_header()
        if changed and self.isVisible():
            self._relayout()

    def paused(self) -> bool:
        return self._paused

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
                btn.setAccessibleName("Voice mode on, push-to-talk — click for typing only")
            else:
                btn.setToolTip("Voice mode: speak anytime — click for typing only")
                btn.setAccessibleName("Voice mode on — click for typing only")
        else:
            btn.setText("Typing")
            btn.setIcon("keyboard")
            btn.setActive(False)
            btn.setToolTip("Typing only — click to enable voice")
            btn.setAccessibleName("Typing only — click to enable voice")
        if self.isVisible():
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
        self._update_mode_hint()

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
            self.confirm_card.cancel_btn.setFocus(Qt.FocusReason.OtherFocusReason)

    def close_confirm(self) -> None:
        was_visible = self.confirm_card.isVisible()
        self._confirm_timer.stop()
        self._confirm_active = False
        self.confirm_card.disarm()
        self.confirm_card.setVisible(False)
        if was_visible:
            self._relayout()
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
            # Tell the engine the request was declined; otherwise the hidden
            # card leaves the engine blocked until its own timeout.
            self._reply_confirm(False)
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
        self.confirm_card.clearFocus()
        self.confirm_card.cancel_btn.clearFocus()
        self.confirm_card.cmd_body.clearFocus()
        self.hide_panel()
        self.confirm_reply.emit(bool(allow))

    # -- errors -----------------------------------------------------------
    def _set_error_visible(self, visible: bool) -> None:
        self.error_frame.setVisible(bool(visible))
        self.notice.setVisible(bool(visible))

    def show_error(self, msg: str) -> None:
        msg = str(msg or "").strip()
        if not msg:
            return
        if self._onboarding_active:
            self.hide_onboarding()
        self._error_notice_active = True
        self.notice.setText(msg)
        self._set_error_visible(True)
        self._apply_header()
        self._relayout()
        self.show_panel(activate=False)

    def _dismiss_error(self) -> None:
        if not self._error_notice_active and not self.error_frame.isVisible():
            return
        self._clear_error_notice()
        self.notice.setText("")
        self._apply_header()
        self._relayout()

    def _clear_error_notice(self) -> None:
        self._error_notice_active = False
        self._set_error_visible(False)
        try:
            self._copy_reset_timer.stop()
        except Exception:
            pass
        if hasattr(self, "copy_diagnostics_btn"):
            self._reset_copy_diagnostics_button()

    def _copy_diagnostics(self) -> bool:
        ok = False
        try:
            from .doctor import format_report

            report = str(format_report())
            ok = bool(report.strip())
            if not ok:
                report = "AirDrive diagnostics are empty."
        except Exception as exc:
            report = f"AirDrive diagnostics unavailable ({type(exc).__name__})."
        try:
            clipboard = QGuiApplication.clipboard()
            if clipboard is None:
                raise RuntimeError("no clipboard")
            clipboard.setText(report)
            ok = bool(report.strip())
        except Exception:
            ok = False
        self.copy_diagnostics_btn.setText("Copied" if ok else "Copy failed")
        self.copy_diagnostics_btn.setToolTip(
            "Diagnostics copied to clipboard" if ok else "Could not copy diagnostics"
        )
        self._copy_reset_timer.start()
        return bool(ok)

    def _reset_copy_diagnostics_button(self) -> None:
        if not hasattr(self, "copy_diagnostics_btn"):
            return
        self.copy_diagnostics_btn.setText("Copy diagnostics")
        self.copy_diagnostics_btn.setToolTip("Copy diagnostics to clipboard")

    def _open_logs(self) -> None:
        logs_dir = Path.home() / ".airdrive"
        try:
            logs_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        _open_in_file_manager(logs_dir)

    # -- onboarding -------------------------------------------------------
    def show_onboarding(self, text: str = "") -> None:
        clean = " ".join(str(text or "").split())
        if clean:
            self.onboarding_label.setText(clean)
        self._onboarding_active = True
        self.onboarding_frame.setVisible(True)
        self._relayout()
        self.show_panel(activate=False)

    def hide_onboarding(self) -> None:
        if not self._onboarding_active and not self.onboarding_frame.isVisible():
            return
        self._onboarding_active = False
        self.onboarding_frame.setVisible(False)
        self._relayout()

    # -- panel visibility -------------------------------------------------
    def _close_fade_ghost(self) -> None:
        ghost = self._fade_ghost
        self._fade_ghost = None
        if ghost is not None:
            try:
                ghost.close()
                ghost.deleteLater()
            except Exception:
                pass

    def _start_fade_ghost(self) -> None:
        self._close_fade_ghost()
        if self._reduced_motion:
            return
        try:
            pixmap = self.grab()
        except Exception:
            return
        if pixmap.isNull():
            return
        try:
            ghost = _FadeGhost(
                pixmap, QRect(self.geometry()), capture_hidden=self._capture_hidden
            )
            self._fade_ghost = ghost
            ghost.start()
        except Exception:
            self._fade_ghost = None

    def show_panel(self, *, activate: bool = True) -> None:
        was_visible = self.isVisible()
        self._close_fade_ghost()
        self._relayout()
        if not was_visible:
            self._start_reveal()
            if self._orb_rect is not None:
                self.reposition_under(self._orb_rect)
        if activate:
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
        if self._confirm_active:
            # Hiding the panel while a confirmation is pending declines it.
            self._confirm_active = False
            self._confirm_timer.stop()
            self.confirm_card.disarm()
            self.confirm_card.setVisible(False)
            try:
                self.confirm_card.cancel_btn.clearFocus()
                self.confirm_card.cmd_body.clearFocus()
            except Exception:
                pass
            self.confirm_reply.emit(False)
        if was_visible:
            self._start_fade_ghost()
        else:
            self._close_fade_ghost()
        self._anim_timer.stop()
        self._reveal_anim = False
        self._reveal_t = 1.0
        self._height_anim = False
        self._height_t = 1.0
        try:
            self.setWindowOpacity(1.0)
        except Exception:
            pass
        if self._height_to > 0:
            self._panel_height = int(round(self._height_to))
            self.setFixedHeight(self._panel_height)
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
            self.confirm_card.cancel_btn.setFocus(Qt.FocusReason.ShortcutFocusReason)
        else:
            self.entry.setFocus(Qt.FocusReason.ShortcutFocusReason)
            self.entry.selectAll()

    def _focus_initial(self) -> None:
        if not self.isVisible():
            return
        if self._confirm_active:
            self.confirm_card.cancel_btn.setFocus(Qt.FocusReason.OtherFocusReason)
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
        card_top = rect.bottom() + 1 + 10
        y = card_top - PANEL_SHADOW
        screen = QGuiApplication.screenAt(rect.center()) or QGuiApplication.primaryScreen()
        if screen is not None:
            g = screen.availableGeometry()
            x = max(g.left(), min(x, g.right() - w + 1))
            y = max(g.top(), min(y, g.bottom() - h + 1))
        self._target_panel_pos = QPoint(int(x), int(y))
        pos = self._target_panel_pos
        if self._reveal_anim:
            pos = QPoint(pos.x(), pos.y() + self._reveal_offset())
        self.move(pos)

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
        self._anim_timer.stop()
        self._reveal_anim = False
        self._reveal_t = 1.0
        self._height_anim = False
        self._height_t = 1.0
        try:
            self.setWindowOpacity(1.0)
        except Exception:
            pass
        super().hideEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        event.ignore()
        self.hide_panel()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if self._confirm_active:
            self._handle_confirm_key(event)
            return
        if key == Qt.Key.Key_Escape:
            if self._state in ("thinking", "processing", "working"):
                self.stop_clicked.emit()
            else:
                self.hide_panel()
            event.accept()
            return
        super().keyPressEvent(event)

    # -- internal slots ---------------------------------------------------
    def _submit(self) -> None:
        if self._confirm_active:
            return
        text = self.entry.text().strip()
        if not text:
            return
        self.entry.clear()
        self._update_send_enabled()
        self.entry.clearFocus()
        if self._onboarding_active:
            self.hide_onboarding()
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
        self._update_mode_hint()
        self.mode_changed.emit(norm)

    def _on_pulse_tick(self) -> None:
        self.status_dot.advance(0.05)

    def _update_pulse_timer(self) -> None:
        active = (
            not self._reduced_motion
            and not self._paused
            and (
                self._error_notice_active
                or self._state in ("listening", "thinking", "processing", "working")
            )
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
            text, color, pulse = "Error", RED, True
            stop_enabled = False
            tooltip = self.notice.text()
            task_state = "error"
        elif self._paused:
            text, color, pulse = "Paused", "#96600a", False
            stop_enabled = self._state in ("thinking", "working")
            tooltip = "AirDrive is paused — no new actions will run"
            task_state = self._state
        else:
            text, color, pulse = _STATE_UI.get(self._state, _STATE_UI["idle"])
            stop_enabled = self._state in ("thinking", "working")
            tooltip = self._detail
            task_state = self._state
        self.status_label.setText(text)
        self.status_label.setToolTip(tooltip or "")
        self.status_label.setAccessibleName(f"Status: {text}")
        self.status_label.setStyleSheet(f"color: {color}; background: transparent;")
        self.status_dot.set_color(color, pulse=pulse and not self._reduced_motion)
        self.stop_btn.setEnabled(stop_enabled)
        self.task_card.set_state(task_state, self._detail)
        self._update_pulse_timer()

    # -- painting ---------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        m = PANEL_SHADOW
        card = QRectF(self.rect()).adjusted(m, m, -m, -m)
        _shadow_card(p, card, PANEL_RADIUS, layers=9)
        p.end()


# ---------------------------------------------------------------------------
# Control capsule (anchored under the orb)
# ---------------------------------------------------------------------------
def _elide_two_lines(text: str, fm: QFontMetricsF, width: float) -> list[str]:
    """Wrap ``text`` to at most two lines of ``width``, eliding overflow."""
    words = str(text or "").split()
    if not words:
        return [""]
    if width <= 4.0:
        return ["…"]
    lines: list[str] = []
    cur = ""
    overflow = False
    idx = 0
    while idx < len(words):
        word = words[idx]
        cand = word if not cur else cur + " " + word
        if fm.horizontalAdvance(cand) <= width:
            cur = cand
            idx += 1
            continue
        if cur:
            lines.append(cur)
            cur = ""
            if len(lines) >= 2:
                overflow = True
                break
            continue
        # A single word wider than the line: hard-cut it with an ellipsis.
        cut = word
        while len(cut) > 1 and fm.horizontalAdvance(cut + "…") > width:
            cut = cut[:-1]
        if len(cut) >= len(word):
            lines.append(word)
        else:
            lines.append(cut + "…")
            overflow = True
            break
        idx += 1
        if len(lines) >= 2 and idx < len(words):
            overflow = True
            break
    if cur:
        if len(lines) < 2:
            lines.append(cur)
        else:
            overflow = True
    if not lines:
        return [""]
    if overflow:
        last = lines[-1]
        while last and fm.horizontalAdvance(last + "…") > width:
            last = last[:-1]
        lines[-1] = (last.rstrip() + "…") if last else "…"
    return lines


class ControlCapsule(QWidget):
    """Compact porcelain control capsule anchored under the orb.

    Persistent while the orb is visible: a four-bar EQ/state glyph, concise
    status or transient live caption text, and Mic / Stop / Clear / Panel
    buttons. Interactive (no click-through flags), never takes focus.
    """

    mute_toggled = Signal(bool)
    stop_clicked = Signal()
    clear_clicked = Signal()
    expand_clicked = Signal()

    S = 5.0
    PILL_H = 46.0
    BTN = 32
    BTN_GAP = 3
    MIN_TEXT_W = 64.0
    MAX_TEXT_W = 260.0
    TEXT_X_OFF = 42.0
    TEXT_GAP = 6.0
    RIGHT_PAD = 8.0
    CAP_FONT_PX = 12.0
    GEO_ANIM_S = 0.18
    CAPTION_DEBOUNCE_MS = 80
    WIDTH_QUANT = 8.0
    WIDTH_HYST = 24.0
    WAVE_BARS = 5
    WAVE_BAR_W = 2.5
    WAVE_BAR_STEP = 5.0
    WAVE_BASE_H = 4.0
    WAVE_AMP_H = 11.0
    WAVE_WEIGHTS = (0.72, 0.92, 1.0, 0.88, 0.68)
    WAVE_FRESH_S = 0.16

    def __init__(self) -> None:
        super().__init__()
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setWindowTitle("AirDrive controls")

        self._state = "idle"
        self._detail = ""
        self._task = ""
        self._task_active = False
        self._muted = False
        self._voice_mode = "voice"
        self._drawing_count = 0
        self._panel_open = False

        self._caption_text = ""
        self._caption_final = False
        self._caption_shown_at = 0.0
        self._caption_hide_at = 0.0

        # Real microphone envelope for the capsule waveform. Samples come from
        # the voice pipeline at ~20 Hz; heights interpolate in _tick and decay
        # to the resting baseline when no fresh sound arrives.
        self._mic_level = 0.0
        self._wave_hist = [0.0] * self.WAVE_BARS
        self._wave_bars = [0.0] * self.WAVE_BARS
        self._level_at = -1e9

        self._orb_rect: QRect | None = None
        self._pill_w = 230.0
        self._pill_h = self.PILL_H
        self._reduced_motion = False
        self._layout_want_w: float | None = None
        self._pending_pill_w: float | None = None
        self._geo_anim_active = False
        self._geo_from_w = 0.0
        self._geo_to_w = 0.0
        self._geo_from_size = QSize()
        self._geo_to_size = QSize()
        self._geo_from_pos = QPoint(0, 0)
        self._geo_to_pos = QPoint(0, 0)
        self._geo_start = 0.0

        self.mic_btn = self._make_btn("mic", "Microphone on — click to mute")
        self.stop_btn = self._make_btn("stop", "No active task to stop")
        self.clear_btn = self._make_btn("clear", "No drawings to clear")
        self.expand_btn = self._make_btn("chevron_down", "Open panel")

        self.mic_btn.clicked.connect(self._on_mic_clicked)
        self.stop_btn.clicked.connect(lambda *_: self.stop_clicked.emit())
        self.clear_btn.clicked.connect(lambda *_: self.clear_clicked.emit())
        self.expand_btn.clicked.connect(lambda *_: self.expand_clicked.emit())

        self._anim = QTimer(self)
        self._anim.setInterval(33)
        self._anim.timeout.connect(self._tick)
        self._capture_hidden = False
        self._capture_timer = QTimer(self)
        self._capture_timer.setInterval(5000)
        self._capture_timer.timeout.connect(self._apply_capture_exclusion)
        self._geo_timer = QTimer(self)
        self._geo_timer.setInterval(15)
        self._geo_timer.timeout.connect(self._geo_tick)
        self._caption_geo_timer = QTimer(self)
        self._caption_geo_timer.setSingleShot(True)
        self._caption_geo_timer.setInterval(self.CAPTION_DEBOUNCE_MS)
        self._caption_geo_timer.timeout.connect(self._on_caption_geo_timeout)

        self._refresh_controls()
        self._relayout()
        self.hide()

    def _make_btn(self, kind: str, tooltip: str) -> IconButton:
        btn = IconButton(
            kind,
            width=self.BTN,
            height=self.BTN,
            parent=self,
            style="ghost",
            tooltip=tooltip,
            icon_size=15.0,
        )
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        return btn

    def set_reduced_motion(self, enabled: bool) -> None:
        self._reduced_motion = bool(enabled)
        if self._reduced_motion:
            self._caption_geo_timer.stop()
            self._pending_pill_w = None
            self.finish_geometry_animation()
            if self.isVisible():
                self._relayout(animate=False)

    # -- visibility / capture ---------------------------------------------
    def _wave_active(self) -> bool:
        now = time.monotonic()
        fresh = (now - self._level_at) <= self.WAVE_FRESH_S
        if fresh and any(v > 0.01 for v in self._wave_hist):
            return True
        return any(v > 0.01 for v in self._wave_bars)

    def _anim_needed(self) -> bool:
        # The capsule has no synthetic animation: only live captions, the real
        # microphone waveform, or caption expiry need the 33 ms tick.
        return bool(self._caption_text) or self._wave_active()

    def _age_wave(self, now: float) -> None:
        """Drop stale samples so a hidden capsule never reshows frozen peaks."""
        if (now - self._level_at) <= self.WAVE_FRESH_S:
            return
        self._mic_level = 0.0
        self._wave_hist = [0.0] * self.WAVE_BARS
        self._wave_bars = [0.0] * self.WAVE_BARS
        self._level_at = -1e9

    def _ensure_tick(self) -> None:
        """Run the 33 ms animation/expiry timer only while something moves."""
        if self.isVisible() and self._anim_needed():
            if not self._anim.isActive():
                self._anim.start()
        elif self._anim.isActive():
            self._anim.stop()

    def show_capsule(self) -> None:
        self._age_wave(time.monotonic())
        self._relayout()
        self.show()
        self.raise_()
        self.update()
        self._apply_capture_exclusion()
        QTimer.singleShot(0, self._apply_capture_exclusion)
        self._ensure_tick()
        if not self._capture_timer.isActive():
            self._capture_timer.start()

    def hide_capsule(self) -> None:
        self.finish_geometry_animation()
        self._anim.stop()
        self._geo_timer.stop()
        self._caption_geo_timer.stop()
        self._capture_timer.stop()
        self.hide()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._age_wave(time.monotonic())
        self._ensure_tick()
        if not self._capture_timer.isActive():
            self._capture_timer.start()
        self._apply_capture_exclusion()
        QTimer.singleShot(0, self._apply_capture_exclusion)

    def hideEvent(self, event) -> None:  # noqa: N802
        self._anim.stop()
        self._capture_timer.stop()
        self._geo_timer.stop()
        self._caption_geo_timer.stop()
        self._geo_anim_active = False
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

    # -- state / controls -------------------------------------------------
    def _mic_off(self) -> bool:
        return self._muted or self._voice_mode == "typing"

    def _stop_active(self) -> bool:
        return self._task_active or self._state in ("processing", "thinking", "working")

    def set_state(self, state: str, detail: str = "") -> None:
        norm = _PANEL_STATE_ALIASES.get(str(state or "").strip().lower(), "idle")
        self._state = norm
        self._detail = str(detail or "")
        if norm in ("done", "error", "idle", "listening"):
            self._task_active = False
        self._refresh_controls()
        self._relayout()
        self.update()
        self._ensure_tick()

    def set_task(self, text: str) -> None:
        self._task = " ".join(str(text or "").split())
        self._task_active = bool(self._task)
        self._refresh_controls()
        self._relayout()
        self.update()

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        if self._muted:
            self._reset_wave()
        self._refresh_controls()
        self._relayout()
        self.update()

    def set_voice_mode(self, mode: str) -> None:
        self._voice_mode = _norm_voice_mode(mode)
        if self._voice_mode == "typing":
            self._reset_wave()
        self._refresh_controls()
        self._relayout()
        self.update()

    def set_level(self, level: float) -> None:
        """Feed one real microphone level (0..1) into the capsule waveform."""
        try:
            value = float(level)
            if value != value:  # NaN
                value = 0.0
        except (TypeError, ValueError):
            value = 0.0
        value = max(0.0, min(1.0, value))
        if self._mic_off():
            return
        now = time.monotonic()
        if (now - self._level_at) > self.WAVE_FRESH_S:
            # After a gap, old loud samples are stale: start a fresh window.
            self._wave_hist = [0.0] * (self.WAVE_BARS - 1) + [value]
        else:
            self._wave_hist = self._wave_hist[1:] + [value]
        self._mic_level = value
        self._level_at = now
        # Recording is cheap; the 33 ms tick smooths the bars and repaints.
        # Silent samples (level 0) therefore do not repaint an idle capsule.
        self._ensure_tick()

    def _reset_wave(self) -> None:
        self._mic_level = 0.0
        self._wave_hist = [0.0] * self.WAVE_BARS
        self._wave_bars = [0.0] * self.WAVE_BARS
        self._level_at = -1e9
        self._ensure_tick()

    def _step_wave(self, now: float) -> bool:
        """Advance the smoothed bars toward the latest real level samples.

        Targets are the newest WAVE_BARS microphone readings (oldest → newest)
        so the glyph behaves like a tiny history meter, not a synthetic sine.
        Loudness rises quickly; release and stale-input decay are gentle.
        """
        fresh = (now - self._level_at) <= self.WAVE_FRESH_S
        targets = self._wave_hist if fresh else [0.0] * self.WAVE_BARS
        moving = False
        for i, target in enumerate(targets):
            cur = self._wave_bars[i]
            if target >= cur:
                nxt = cur + (target - cur) * 0.62
            else:
                nxt = cur + (target - cur) * 0.22
            if abs(nxt) < 0.004:
                nxt = 0.0
            if abs(target - cur) > 0.003:
                moving = True
            self._wave_bars[i] = nxt
        if not fresh and not any(v > 0.01 for v in self._wave_bars):
            self._wave_hist = [0.0] * self.WAVE_BARS
            self._mic_level = 0.0
        return moving

    def _bar_heights(self) -> list[float]:
        """Pixel heights for the five capsule waveform bars (real level)."""
        if self._mic_off():
            return [3.2] * self.WAVE_BARS
        out: list[float] = []
        for i in range(self.WAVE_BARS):
            v = max(0.0, min(1.0, self._wave_bars[i]))
            out.append(self.WAVE_BASE_H + self.WAVE_AMP_H * self.WAVE_WEIGHTS[i] * v)
        return out

    def set_drawing_count(self, count: int) -> None:
        try:
            n = max(0, int(count))
        except (TypeError, ValueError):
            n = 0
        self._drawing_count = n
        self._refresh_controls()
        self.update()

    def set_panel_open(self, is_open: bool) -> None:
        self._panel_open = bool(is_open)
        self._refresh_controls()
        self.update()

    def drawing_count(self) -> int:
        return self._drawing_count

    def muted(self) -> bool:
        return self._muted

    def state(self) -> str:
        return self._state

    def _refresh_controls(self) -> None:
        mic_off = self._mic_off()
        self.mic_btn.set_kind("mic_off" if mic_off else "mic")
        self.mic_btn.set_active(not mic_off)
        self.mic_btn.set_icon_color("#8f9198" if mic_off else "#55575f")
        if self._voice_mode == "typing":
            mic_tip = "Typing only — microphone off"
            mic_name = "Microphone off (typing only)"
        elif self._muted:
            mic_tip = "Microphone muted — click to unmute"
            mic_name = "Unmute microphone"
        else:
            mic_tip = "Microphone on — click to mute"
            mic_name = "Mute microphone"
        self.mic_btn.setToolTip(mic_tip)
        self.mic_btn.setAccessibleName(mic_name)

        active = self._stop_active()
        self.stop_btn.setEnabled(active)
        self.stop_btn.set_icon_color("#c4433a" if active else MUTED)
        self.stop_btn.setToolTip("Stop task" if active else "No active task to stop")
        self.stop_btn.setAccessibleName("Stop task" if active else "Stop task (no active task)")

        n = self._drawing_count
        self.clear_btn.setEnabled(n > 0)
        self.clear_btn.set_icon_color("#55575f" if n > 0 else MUTED)
        if n > 0:
            clear_tip = f"Clear {n} drawing{'s' if n != 1 else ''}"
        else:
            clear_tip = "No drawings to clear"
        self.clear_btn.setToolTip(clear_tip)
        self.clear_btn.setAccessibleName(clear_tip if n > 0 else "Clear drawings (none)")

        self.expand_btn.set_kind("chevron_up" if self._panel_open else "chevron_down")
        self.expand_btn.setToolTip("Hide panel" if self._panel_open else "Open panel")
        self.expand_btn.setAccessibleName("Hide panel" if self._panel_open else "Open panel")

    def _on_mic_clicked(self) -> None:
        new_muted = not self._muted
        self.set_muted(new_muted)
        self.mute_toggled.emit(new_muted)

    # -- transient captions ----------------------------------------------
    def show_caption(self, text: str, final: bool = False, orb_rect: QRect | None = None) -> None:
        clean = " ".join(str(text or "").split())
        if not clean:
            self.hide_caption()
            return
        if len(clean) > 220:
            clean = clean[:219].rstrip() + "…"
        if orb_rect is not None:
            self._orb_rect = QRect(orb_rect)
        was_caption = bool(self._caption_text)
        now = time.monotonic()
        self._caption_text = clean
        self._caption_final = bool(final)
        self._caption_shown_at = now
        self._caption_hide_at = now + (3.6 if final else 4.0)
        if not self.isVisible():
            self.show_capsule()
        else:
            # Streaming partials debounce width changes, while final captions
            # and status changes snap smoothly to their target.
            self._relayout(debounce=(not self._caption_final and was_caption))
            self.update()
        self.raise_()
        self._apply_capture_exclusion()
        QTimer.singleShot(0, self._apply_capture_exclusion)
        self._ensure_tick()
        if not self._capture_timer.isActive():
            self._capture_timer.start()

    def hide_caption(self) -> None:
        if not self._caption_text and not self._caption_final:
            return
        self._caption_text = ""
        self._caption_final = False
        self._caption_shown_at = 0.0
        self._caption_hide_at = 0.0
        self._relayout()
        self.update()
        self._ensure_tick()

    # -- geometry ---------------------------------------------------------
    def reposition_under(self, orb_rect: QRect | None) -> None:
        if orb_rect is None:
            return
        if isinstance(orb_rect, QRectF):
            orb_rect = orb_rect.toRect()
        self._orb_rect = QRect(orb_rect)
        self._layout_capsule(animate=True)

    def _display_text(self) -> tuple[str, bool]:
        if self._caption_text:
            return self._caption_text, True
        if self._muted:
            return "Mic muted", False
        if self._voice_mode == "typing":
            return "Typing", False
        if self._detail:
            return self._detail, False
        if self._task:
            return self._task, False
        label = _STATE_UI.get(self._state, ("Ready", "#6a6c74", False))[0]
        return label, False

    def _controls_width(self) -> float:
        return 4.0 * self.BTN + 3.0 * self.BTN_GAP

    def _cap_font(self) -> QFont:
        return _font(self.CAP_FONT_PX, QFont.Weight.Medium)

    def _quantize_width(self, width: float) -> float:
        q = max(1.0, float(self.WIDTH_QUANT))
        return float(math.ceil(width / q - 1e-9) * q)

    def _pill_base_width(self, text: str) -> float:
        fm = QFontMetricsF(self._cap_font())
        adv = fm.horizontalAdvance(text)
        text_w = max(self.MIN_TEXT_W, min(self.MAX_TEXT_W, adv + 2.0))
        return self.TEXT_X_OFF + text_w + self.TEXT_GAP + self._controls_width() + self.RIGHT_PAD

    def _hysteresis_width(self, quantized: float) -> float:
        cur = self._layout_want_w
        if cur is None:
            return quantized
        if quantized > cur:
            return quantized
        if (cur - quantized) < self.WIDTH_HYST:
            return cur
        return quantized

    def _window_size_for(self, pill_w: float) -> QSize:
        return QSize(
            int(math.ceil(float(pill_w) + 2.0 * self.S)),
            int(math.ceil(self.PILL_H + 2.0 * self.S)),
        )

    def _target_pos_for(self, size: QSize) -> QPoint:
        if self._orb_rect is None:
            return QPoint(self.pos())
        screen = QGuiApplication.screenAt(self._orb_rect.center())
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        g = screen.availableGeometry() if screen is not None else QRect(0, 0, 1280, 800)
        x = int(round(self._orb_rect.center().x() - size.width() / 2.0))
        # Visual pill top sits a small gap below the orb's bottom edge.
        y = int(round(self._orb_rect.bottom() + 1 + 6 - self.S))
        x = max(g.left() + 4, min(x, g.right() - size.width() - 4 + 1))
        y = max(g.top() + 2, min(y, g.bottom() - size.height() - 4 + 1))
        return QPoint(int(x), int(y))

    def _snap_geometry(self, pill_w: float, size: QSize, pos: QPoint) -> None:
        self._geo_anim_active = False
        if self._geo_timer.isActive():
            self._geo_timer.stop()
        self._pill_w = float(pill_w)
        self._pill_h = float(self.PILL_H)
        if self.width() != size.width() or self.height() != size.height():
            self.setFixedSize(size.width(), size.height())
        self._layout_buttons()
        self.move(int(pos.x()), int(pos.y()))
        self.update()

    def _apply_geometry_target(self, target_w: float, *, animate: bool = True) -> None:
        target_size = self._window_size_for(target_w)
        target_pos = self._target_pos_for(target_size)
        if (
            not animate
            or not self.isVisible()
            or self._reduced_motion
            or self.width() <= 0
            or self.height() <= 0
        ):
            self._snap_geometry(target_w, target_size, target_pos)
            return
        cur_size = QSize(self.width(), self.height())
        cur_pos = QPoint(self.pos())
        if (
            abs(self._pill_w - target_w) < 0.25
            and cur_size == target_size
            and cur_pos == target_pos
        ):
            self._snap_geometry(target_w, target_size, target_pos)
            return
        self._geo_from_w = float(self._pill_w)
        self._geo_to_w = float(target_w)
        self._geo_from_size = cur_size
        self._geo_to_size = target_size
        self._geo_from_pos = cur_pos
        self._geo_to_pos = target_pos
        self._geo_start = time.monotonic()
        self._geo_anim_active = True
        if not self._geo_timer.isActive():
            self._geo_timer.start()

    def _geo_tick(self) -> None:
        if not self._geo_anim_active:
            self._geo_timer.stop()
            return
        now = time.monotonic()
        t = (now - self._geo_start) / max(0.01, float(self.GEO_ANIM_S))
        if t >= 1.0:
            self._snap_geometry(self._geo_to_w, self._geo_to_size, self._geo_to_pos)
            return
        ease = 1.0 - (1.0 - t) ** 3
        w = self._geo_from_w + (self._geo_to_w - self._geo_from_w) * ease
        x = self._geo_from_pos.x() + (self._geo_to_pos.x() - self._geo_from_pos.x()) * ease
        y = self._geo_from_pos.y() + (self._geo_to_pos.y() - self._geo_from_pos.y()) * ease
        size = self._window_size_for(w)
        self._pill_w = w
        if self.width() != size.width() or self.height() != size.height():
            self.setFixedSize(size.width(), size.height())
        self._layout_buttons()
        self.move(int(round(x)), int(round(y)))
        self.update()

    def is_geometry_animating(self) -> bool:
        return bool(self._geo_anim_active or self._geo_timer.isActive())

    def finish_geometry_animation(self) -> None:
        """Snap any in-flight geometry animation / debounce to its target."""
        if self._caption_geo_timer.isActive():
            self._caption_geo_timer.stop()
            pending = self._pending_pill_w
            self._pending_pill_w = None
            if pending is not None and self._caption_text:
                self._layout_want_w = pending
        if self._geo_anim_active:
            self._snap_geometry(self._geo_to_w, self._geo_to_size, self._geo_to_pos)
            return
        if self._layout_want_w is not None and abs(self._pill_w - self._layout_want_w) > 0.25:
            size = self._window_size_for(self._layout_want_w)
            pos = self._target_pos_for(size)
            self._snap_geometry(self._layout_want_w, size, pos)
        elif self._geo_timer.isActive():
            self._geo_timer.stop()

    def _on_caption_geo_timeout(self) -> None:
        pending = self._pending_pill_w
        self._pending_pill_w = None
        if pending is None or not self._caption_text:
            return
        target = self._hysteresis_width(pending)
        if self._layout_want_w is not None and abs(target - self._layout_want_w) < 0.25:
            return
        self._layout_want_w = target
        self._apply_geometry_target(target, animate=True)

    def _commit_pill_width(self, target_w: float, *, animate: bool) -> None:
        self._caption_geo_timer.stop()
        self._pending_pill_w = None
        self._layout_want_w = float(target_w)
        self._pill_h = float(self.PILL_H)
        self._apply_geometry_target(float(target_w), animate=animate)

    def _layout_capsule(self, *, animate: bool = True, debounce: bool = False) -> None:
        text, _ = self._display_text()
        base_w = self._pill_base_width(text)
        quantized = self._quantize_width(base_w)
        if debounce and self._caption_text and not self._caption_final:
            target = self._hysteresis_width(quantized)
            if self._layout_want_w is not None and abs(target - self._layout_want_w) < 0.25:
                return
            self._pending_pill_w = target
            if not self._caption_geo_timer.isActive():
                self._caption_geo_timer.start()
            return
        self._commit_pill_width(quantized, animate=animate)

    def _relayout(self, *, animate: bool = True, debounce: bool = False) -> None:
        self._layout_capsule(animate=animate, debounce=debounce)

    def _layout_buttons(self) -> None:
        x0 = self.S + self._pill_w - self.RIGHT_PAD - self._controls_width()
        y = self.S + (self._pill_h - self.BTN) / 2.0
        for i, btn in enumerate((self.mic_btn, self.stop_btn, self.clear_btn, self.expand_btn)):
            btn.move(int(round(x0 + i * (self.BTN + self.BTN_GAP))), int(round(y)))

    def _tick(self) -> None:
        now = time.monotonic()
        self._step_wave(now)
        if self._caption_text and now >= self._caption_hide_at:
            self._caption_text = ""
            self._caption_final = False
            self._relayout()
        self.update()
        self._ensure_tick()

    # -- painting ---------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        S = self.S
        pill = QRectF(S, S, self._pill_w, self._pill_h)
        radius = min(pill.height() / 2.0, 22.0)
        # soft shadow
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(4, 0, -1):
            p.setBrush(QColor(58, 38, 26, 3 + (4 - i) * 2))
            r = pill.adjusted(-i * 0.55, -i * 0.55 + 2.0, i * 0.55, i * 0.55 + 2.0)
            p.drawRoundedRect(r, radius + i * 0.3, radius + i * 0.3)
        path = QPainterPath()
        path.addRoundedRect(pill, radius, radius)
        p.fillPath(path, QColor("#ffffff"))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor(27, 28, 32, 26), 1.0))
        p.drawPath(path)

        text, is_caption = self._display_text()
        mic_off = self._mic_off()
        wave_on = any(v > 0.03 for v in self._wave_bars)
        if mic_off:
            bar_color = QColor("#b3b5bb")
        elif wave_on or is_caption or self._state == "listening":
            bar_color = QColor(CORAL)
        elif self._state == "done":
            bar_color = QColor(MINT)
        elif self._state == "error":
            bar_color = QColor(RED)
        elif self._state == "idle":
            bar_color = QColor(MUTED)
        else:
            bar_color = QColor(AMBER)

        bx = pill.left() + 14.0
        cy = pill.center().y()
        p.setPen(Qt.PenStyle.NoPen)
        heights = self._bar_heights()
        for i, h in enumerate(heights):
            bar = QRectF(bx + i * self.WAVE_BAR_STEP, cy - h / 2.0, self.WAVE_BAR_W, h)
            bp = QPainterPath()
            bp.addRoundedRect(bar, self.WAVE_BAR_W / 2.0, self.WAVE_BAR_W / 2.0)
            p.fillPath(bp, bar_color)

        font = self._cap_font()
        fm = QFontMetricsF(font)
        controls_w = self._controls_width()
        text_w = max(
            12.0,
            pill.width() - self.TEXT_X_OFF - self.TEXT_GAP - controls_w - self.RIGHT_PAD,
        )
        lines = _elide_two_lines(text, fm, text_w)
        p.setFont(font)
        p.setPen(QColor(INK_SOFT if (mic_off and not is_caption) else INK))
        tx = pill.left() + self.TEXT_X_OFF
        if len(lines) == 1:
            r = QRectF(tx, pill.top() + 4.0, text_w, pill.height() - 8.0)
            p.drawText(
                r,
                int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                lines[0],
            )
        else:
            line_h = fm.lineSpacing()
            y = pill.center().y() - (line_h * len(lines)) / 2.0
            for i, line in enumerate(lines):
                r = QRectF(tx, y + i * line_h, text_w, line_h)
                p.drawText(
                    r,
                    int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                    line,
                )
        p.end()


# Kept for API compatibility with the former caption-only pill.
SubtitleWindow = ControlCapsule


# ---------------------------------------------------------------------------
# Facade (same signal/method surface as the previous AirDriveUi)
# ---------------------------------------------------------------------------
class AirDriveUi(QObject):
    """Facade owning OrbWindow, AskPanel, SubtitleWindow and SettingsDialog."""

    submitted = Signal(str)
    stop_clicked = Signal()
    mute_toggled = Signal(bool)
    voice_mode_changed = Signal(str)
    mode_changed = Signal(str)
    confirm_reply = Signal(bool)
    settings_changed = Signal(dict)
    quit_requested = Signal()
    orb_moved = Signal(int, int)
    clear_clicked = Signal()
    pause_clicked = Signal()
    undo_requested = Signal()
    history_requested = Signal()
    rerun_requested = Signal(str)
    resume_requested = Signal()

    def __init__(self, settings: dict[str, Any] | None = None,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.orb = OrbWindow()
        self.panel = AskPanel()
        self.subtitles = ControlCapsule()
        self.capsule = self.subtitles
        self._dialog: SettingsDialog | None = None
        self._history_dialog: HistoryDialog | None = None
        self._overlay: Any | None = None
        self._capture_hidden = False
        self._history: list[dict[str, Any]] = []
        self._paused = False
        self._onboarding_shown = False
        self._settings: dict[str, Any] = {
            "custom_instructions": "",
            "action_speed": "balanced",
            "voice_mode": "voice",
            "talk_mode": "auto",
            "mic_device": "auto",
            "confirm_mode": "yolo",
            "stt_model": "parakeet",
            "reduced_motion": False,
            "adaptive_routing": True,
            "onboarded_v1": False,
            "planner_model": DEFAULT_PLANNER_MODEL,
            "reasoning_effort": DEFAULT_EFFORT,
        }
        if settings:
            self.set_settings(settings)
        else:
            self.panel.set_settings(self._settings)
        self._apply_reduced_motion()
        self.panel.reposition_under(self.orb.geometry())

        self.orb.toggle_panel.connect(self.toggle_panel)
        self.orb.open_panel.connect(self.show_panel)
        self.orb.open_settings.connect(self.open_settings)
        self.orb.hide_orb.connect(self._hide_all)
        self.orb.quit_requested.connect(self.quit_requested)
        self.orb.moved.connect(self._on_orb_moved)

        self.panel.submitted.connect(self.submitted)
        self.panel.stop_clicked.connect(self.stop_clicked)
        self.panel.mute_toggled.connect(self._on_panel_mute)
        self.panel.voice_mode_changed.connect(self._on_voice_mode_changed)
        self.panel.mode_changed.connect(self.mode_changed)
        self.panel.confirm_reply.connect(self.confirm_reply)
        self.panel.settings_requested.connect(self.open_settings)
        self.panel.quit_requested.connect(self.quit_requested)
        self.panel.pause_clicked.connect(self.pause_clicked)
        self.panel.undo_requested.connect(self.undo_requested)
        self.panel.history_requested.connect(self._on_panel_history)
        self.panel.hidden.connect(lambda: self.subtitles.set_panel_open(False))

        self.subtitles.mute_toggled.connect(self._on_capsule_mute)
        self.subtitles.stop_clicked.connect(self.stop_clicked)
        self.subtitles.clear_clicked.connect(self.clear_clicked)
        self.subtitles.expand_clicked.connect(self.toggle_panel)
        self.subtitles.reposition_under(self.orb.geometry())
        self.orb.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self.orb:
            kind = event.type()
            if kind in (QEvent.Type.Move, QEvent.Type.Resize):
                self.subtitles.reposition_under(self.orb.geometry())
            elif kind == QEvent.Type.Show:
                self.subtitles.reposition_under(self.orb.geometry())
                self.subtitles.show_capsule()
            elif kind == QEvent.Type.Hide:
                self.subtitles.hide_capsule()
        return super().eventFilter(obj, event)

    def _panel_anchor(self) -> QRect:
        """Anchor rect for the panel: orb plus the capsule below it."""
        orb = QRect(self.orb.geometry())
        cap = getattr(self, "subtitles", None)
        if cap is not None and cap.isVisible():
            cg = cap.geometry()
            if (
                cg.isValid()
                and cg.bottom() >= orb.bottom()
                and cg.top() <= orb.bottom() + 48
            ):
                orb.setBottom(cg.bottom())
        return orb

    # -- capture exclusion -------------------------------------------------
    def set_overlay(self, overlay: Any | None) -> None:
        """Register the full-screen overlay so capture hiding includes it."""
        self._overlay = overlay
        if overlay is not None and self._capture_hidden:
            self._apply_overlay_capture_hidden(True)

    def _apply_overlay_capture_hidden(self, hidden: bool) -> None:
        overlay = getattr(self, "_overlay", None)
        if overlay is None:
            return
        fn = getattr(overlay, "set_capture_excluded", None)
        if callable(fn):
            try:
                fn(bool(hidden))
            except Exception:
                pass

    def set_capture_hidden(self, hidden: bool) -> None:
        """Hide all AirDrive UI from capture while controllers share frames.

        Idempotent; queued from the engine thread via
        ``Bridge.capture_hidden_changed``. Restores the normal launch policy
        when ``hidden`` is False. Never hides windows from the local user.
        """
        hidden = bool(hidden)
        self._capture_hidden = hidden
        targets = [self.orb, self.panel, self.subtitles]
        for dlg in (self._dialog, self._history_dialog):
            if dlg is not None:
                targets.append(dlg)
        for target in targets:
            fn = getattr(target, "set_capture_hidden", None)
            if callable(fn):
                try:
                    fn(hidden)
                except Exception:
                    pass
        self._apply_overlay_capture_hidden(hidden)

    # -- window management ------------------------------------------------
    def show(self) -> None:
        self.panel.reposition_under(self._panel_anchor())
        self.orb.show()
        self.orb.raise_()
        self.subtitles.reposition_under(self.orb.geometry())
        self.subtitles.show_capsule()

    def recall(self) -> None:
        self.subtitles.hide_caption()
        if not self.orb.isVisible():
            self.orb.show()
        self.subtitles.reposition_under(self.orb.geometry())
        self.subtitles.show_capsule()
        self.panel.reposition_under(self._panel_anchor())
        self.panel.recall()
        self.subtitles.set_panel_open(True)

    def show_panel(self) -> None:
        self.subtitles.hide_caption()
        self.subtitles.reposition_under(self.orb.geometry())
        self.subtitles.show_capsule()
        self.panel.reposition_under(self._panel_anchor())
        self.panel.show_panel()
        self.subtitles.set_panel_open(True)

    def hide_panel(self) -> None:
        self.panel.hide_panel()
        self.subtitles.set_panel_open(False)

    def toggle_panel(self) -> None:
        if self.panel.isVisible():
            self.hide_panel()
        else:
            self.recall()

    def hide_orb(self) -> None:
        self._hide_all()

    def _hide_all(self) -> None:
        self.subtitles.hide_caption()
        self.subtitles.hide_capsule()
        self.subtitles.set_panel_open(False)
        self.panel.hide_panel()
        self.orb.hide()

    def orb_geometry(self) -> QRect:
        return QRect(self.orb.geometry())

    def say_anchor_rect(self) -> QRect | None:
        """Screen rect the transient AI reply bubble must stay below.

        Starts at the orb; the persistent control capsule sits directly under
        the orb, so extend to its bottom to stack the AI bubble below both.
        """
        try:
            if not self.orb.isVisible():
                return None
            anchor = QRect(self.orb.geometry())
            sub = getattr(self, "subtitles", None)
            if sub is not None and sub.isVisible():
                sg = sub.geometry()
                if (
                    sg.isValid()
                    and sg.bottom() >= anchor.bottom()
                    and sg.top() <= anchor.bottom() + 48
                ):
                    anchor.setBottom(sg.bottom())
            return anchor
        except Exception:
            return None

    def move_orb(self, x: int, y: int) -> None:
        self.orb.move(int(x), int(y))
        self.subtitles.reposition_under(self.orb.geometry())
        self.panel.reposition_under(self._panel_anchor())

    def _on_orb_moved(self, x: int, y: int) -> None:
        self.subtitles.reposition_under(self.orb.geometry())
        self.panel.reposition_under(self._panel_anchor())
        self.orb_moved.emit(int(x), int(y))

    # -- settings dialog --------------------------------------------------
    def _place_dialog(self, dlg: QDialog) -> None:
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
            self._place_dialog(dlg)
        setter = getattr(dlg, "set_capture_hidden", None)
        if callable(setter):
            try:
                setter(self._capture_hidden)
            except Exception:
                pass
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    # -- history dialog / checkpoint --------------------------------------
    def _ensure_history_dialog(self) -> HistoryDialog:
        dlg = self._history_dialog
        if dlg is None:
            dlg = HistoryDialog()
            dlg.rerun_requested.connect(self.rerun_requested)
            dlg.resume_requested.connect(self.resume_requested)
            dlg.set_history(self._history)
            self._history_dialog = dlg
        return dlg

    def set_history(self, items: Any) -> None:
        rows = (
            [dict(item) for item in items if isinstance(item, dict)]
            if isinstance(items, (list, tuple))
            else []
        )
        self._history = rows
        if self._history_dialog is not None:
            self._history_dialog.set_history(self._history)

    def show_history(self) -> None:
        dlg = self._ensure_history_dialog()
        dlg._fit()
        if not dlg.isVisible():
            self._place_dialog(dlg)
        setter = getattr(dlg, "set_capture_hidden", None)
        if callable(setter):
            try:
                setter(self._capture_hidden)
            except Exception:
                pass
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _on_panel_history(self) -> None:
        self.show_history()
        self.history_requested.emit()

    # -- pause / undo / diagnostics ---------------------------------------
    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        fn = getattr(self.panel, "set_paused", None)
        if callable(fn):
            fn(self._paused)

    def paused(self) -> bool:
        return self._paused

    def copy_diagnostics_to_clipboard(self) -> bool:
        fn = getattr(self.panel, "_copy_diagnostics", None)
        if not callable(fn):
            return False
        try:
            return bool(fn())
        except Exception:
            return False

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
        if "mic_device" in s:
            self._settings["mic_device"] = str(s.get("mic_device") or "auto").strip() or "auto"
        if "confirm_mode" in s:
            self._settings["confirm_mode"] = _norm_confirm_mode(s.get("confirm_mode"))
        if "stt_model" in s:
            self._settings["stt_model"] = _norm_stt_model(s.get("stt_model"))
        if "reduced_motion" in s:
            self._settings["reduced_motion"] = _norm_bool(s.get("reduced_motion"))
        if "adaptive_routing" in s:
            self._settings["adaptive_routing"] = _norm_bool(s.get("adaptive_routing"), True)
        if "onboarded_v1" in s:
            self._settings["onboarded_v1"] = _norm_bool(s.get("onboarded_v1"))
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
        self._apply_reduced_motion()
        if self._dialog is not None and self._dialog.isVisible():
            self._dialog.set_settings(self._settings)

    def _apply_reduced_motion(self) -> None:
        enabled = bool(self._settings.get("reduced_motion", False))
        for target in (self.orb, self.panel, self.subtitles):
            fn = getattr(target, "set_reduced_motion", None)
            if callable(fn):
                try:
                    fn(enabled)
                except Exception:
                    pass

    def set_settings(self, settings: dict[str, Any] | None) -> None:
        self._apply_settings(settings or {})
        self.panel.set_settings(self._settings)
        if self._dialog is not None:
            self._dialog.set_settings(self._settings)

    def show_onboarding(self) -> None:
        """Show a one-time, non-blocking welcome hint (never opens a modal)."""
        if self._onboarding_shown or bool(self._settings.get("onboarded_v1")):
            return
        self._onboarding_shown = True
        self._settings["onboarded_v1"] = True
        if not self.orb.isVisible():
            self.orb.show()
        self.orb.raise_()
        self.subtitles.reposition_under(self.orb.geometry())
        self.subtitles.show_capsule()
        self.panel.reposition_under(self._panel_anchor())
        self.panel.show_onboarding()
        self.subtitles.set_panel_open(True)

    def settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._settings)

    def _on_voice_mode_changed(self, mode: str) -> None:
        self.set_voice_mode(mode)
        if self._dialog is not None and self._dialog.isVisible():
            self._dialog.set_settings(self._settings)
        self.voice_mode_changed.emit(self._settings["voice_mode"])

    # -- state / content convenience --------------------------------------
    def set_state(self, state: str, detail: str = "") -> None:
        self.panel.set_state(state, detail)
        self.orb.set_state(state)
        self.subtitles.set_state(state, detail)

    def set_task(self, text: str) -> None:
        self.panel.set_task(text)
        self.subtitles.set_task(text)
        active = bool(str(text or "").strip())
        if active:
            if self.panel.isVisible() and not self.panel.confirm_active():
                self.panel.hide_panel()

    def set_steps(self, steps: list[dict[str, Any]] | None) -> None:
        self.panel.set_steps(steps)

    def set_elapsed(self, seconds: float) -> None:
        self.panel.set_elapsed(seconds)

    def set_drawing_count(self, count: int) -> None:
        self.subtitles.set_drawing_count(count)

    def set_level(self, level: float) -> None:
        if self.subtitles.muted() or self._settings.get("voice_mode") == "typing":
            return
        self.subtitles.set_level(level)
        self.orb.set_level(level)

    def _on_panel_mute(self, muted: bool) -> None:
        self.set_muted(bool(muted))
        self.mute_toggled.emit(bool(muted))

    def _on_capsule_mute(self, muted: bool) -> None:
        self.set_muted(bool(muted))
        self.mute_toggled.emit(bool(muted))

    def set_transcript(self, kind: str, text: str) -> None:
        self.panel.set_transcript(kind, text)
        k = str(kind or "").strip().lower()
        if k in ("partial", "you", "final"):
            if self.panel.isVisible() or not self.orb.isVisible():
                self.subtitles.hide_caption()
            else:
                self.subtitles.show_caption(
                    text, final=(k != "partial"), orb_rect=self.orb.geometry()
                )

    def show_say(self, text: str) -> None:
        """Show an AI reply/message only in the Control Capsule bubble."""
        clean = " ".join(str(text or "").split())
        if not clean or not self.orb.isVisible():
            return
        self.subtitles.show_capsule()
        self.subtitles.show_caption(clean, final=True, orb_rect=self.orb.geometry())

    def set_muted(self, muted: bool) -> None:
        self.panel.set_muted(muted)
        self.subtitles.set_muted(muted)
        if muted:
            self.subtitles.hide_caption()
            self.orb.clear_level()

    def set_voice_mode(self, mode: str) -> None:
        self._settings["voice_mode"] = _norm_voice_mode(mode)
        self.panel.set_voice_mode(self._settings["voice_mode"])
        self.subtitles.set_voice_mode(self._settings["voice_mode"])
        if self._settings["voice_mode"] == "typing":
            self.subtitles.hide_caption()
            self.orb.clear_level()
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
        self.subtitles.show_capsule()
        self.panel.reposition_under(self._panel_anchor())
        self.panel.show_confirm(cmd_text, reason, timeout_s)
        self.subtitles.set_panel_open(True)

    def close_confirm(self) -> None:
        self.panel.close_confirm()

    def show_error(self, msg: str) -> None:
        self.panel.show_error(msg)


__all__ = [
    "OrbWindow",
    "ControlCapsule",
    "SubtitleWindow",
    "AskPanel",
    "SettingsDialog",
    "HistoryDialog",
    "AirDriveUi",
    "draw_icon",
    "PANEL_CARD_W",
]
